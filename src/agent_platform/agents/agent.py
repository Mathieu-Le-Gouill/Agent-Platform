from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable

from pydantic import BaseModel

from agent_platform.agents.errors import AgentRecoveryExhausted, AgentThinkError
from agent_platform.agents.guardrails import (
    Guardrail,
    GuardrailContext,
    TracedGuardrail,
)
from agent_platform.agents.tools.base import ToolStreamChunk
from agent_platform.agents.tools.registry import (
    TOOL_CALL_VALIDATION_ERROR_KEY,
    ToolRegistry,
)
from agent_platform.core.cost import CostEstimator
from agent_platform.core.errors import PlatformError, RecoveryExhausted
from agent_platform.core.interfaces.llm.base import BaseLLMProvider
from agent_platform.core.interfaces.llm.config import GenerationConfig
from agent_platform.core.interfaces.llm.response import (
    ResponseFormat,
    StreamChunk,
    ToolCallDelta,
)
from agent_platform.core.interfaces.llm.structured import (
    StructuredOutputError,
    schema_config,
    schema_correction,
    schema_error,
)
from agent_platform.core.interfaces.llm.tool_calls import assemble_tool_calls
from agent_platform.core.middleware import MiddlewarePipeline
from agent_platform.core.observability import ModelCost, emit
from agent_platform.core.retry import retry_once_on_invalid
from agent_platform.core.schemas.message import (
    AssistantMessage,
    Message,
    Prompt,
    ToolMessage,
    ToolResult,
)
from agent_platform.core.schemas.token import TokenUsage
from agent_platform.core.token_usage import TokenUsageAggregator
from agent_platform.core.usage import UsageLimitExceeded, charge_tool_calls

logger = logging.getLogger(__name__)

_Generate = Callable[[list[Message]], Awaitable[AssistantMessage]]


class Agent:
    def __init__(
        self,
        *,
        name: str,
        llm: BaseLLMProvider,
        tool_registry: ToolRegistry | None = None,
        system_prompt: str | None = None,
        model: str = "",
        generation_config: GenerationConfig | None = None,
        guardrails: list[Guardrail] | None = None,
        response_schema: type[BaseModel] | None = None,
        token_usage_aggregator: TokenUsageAggregator | None = None,
        usage_key: str | None = None,
        cost_estimator: CostEstimator | None = None,
    ) -> None:
        if not name:
            raise ValueError("Agent name must not be empty")
        self._name = name
        self._llm = llm
        self._tool_registry = tool_registry or ToolRegistry()
        self._system_prompt = system_prompt
        self._model = model
        self._generation_config = generation_config
        self._guardrail_pipeline = (
            MiddlewarePipeline([TracedGuardrail(g) for g in guardrails])
            if guardrails
            else None
        )
        self._response_schema = response_schema
        self._usage_aggregator = token_usage_aggregator
        self._usage_key = usage_key or name
        self._cost_estimator = cost_estimator

    @property
    def name(self) -> str:
        return self._name

    @property
    def token_usage(self) -> TokenUsage:
        """Total `TokenUsage` recorded under this agent's `usage_key` so far.

        `TokenUsage.zero()` when no `token_usage_aggregator` was injected, so
        callers can read this unconditionally instead of checking for `None`
        first.
        """
        if self._usage_aggregator is None:
            return TokenUsage.zero()
        return self._usage_aggregator.total_for(self._usage_key)

    @property
    def cost_estimator(self) -> CostEstimator | None:
        return self._cost_estimator

    @property
    def estimated_cost(self) -> float | None:
        """Estimated dollar cost of `token_usage` so far, or `None` when no
        `cost_estimator` was injected or it has no price for `model` (as
        opposed to `0.0`, a priced-but-free result)."""
        if self._cost_estimator is None:
            return None
        return self._cost_estimator.cost_for(self._model, self.token_usage)

    @property
    def tool_registry(self) -> ToolRegistry:
        return self._tool_registry

    @property
    def system_prompt(self) -> str | None:
        return self._system_prompt

    @property
    def response_schema(self) -> type[BaseModel] | None:
        return self._response_schema

    def _build_prompt(self, messages: list[Message]) -> Prompt:
        return Prompt.build(system=self._system_prompt, history=messages)

    def _build_generation_config(self) -> GenerationConfig:
        config = self._generation_config or GenerationConfig()
        # An empty model leaves the choice to the model the provider is bound to.
        if not config.model and self._model:
            config = config.model_copy(update={"model": self._model})
        if (
            self._response_schema is not None
            and config.response_format is ResponseFormat.TEXT
        ):
            config = schema_config(config, self._response_schema)
        return config

    def _build_call_args(
        self, messages: list[Message]
    ) -> tuple[Prompt, GenerationConfig, list | None]:
        tool_list = list(self._tool_registry)
        return (
            self._build_prompt(messages),
            self._build_generation_config(),
            tool_list or None,
        )

    async def _generate(self, messages: list[Message]) -> AssistantMessage:
        prompt, config, tools = self._build_call_args(messages)

        try:
            response = await self._llm.agenerate(
                prompt=prompt, config=config, tools=tools
            )
        except asyncio.CancelledError:
            raise
        except UsageLimitExceeded as exc:
            if exc.last_response is not None:
                self._record_usage(exc.last_response.usage)
            exc.turn_message = exc.last_message
            raise
        except Exception as exc:
            raise self._think_error(exc) from exc

        # Recorded first: an empty response was billed all the same.
        self._record_usage(response.usage)

        if response.message is None:
            raise AgentThinkError("LLM returned empty response")

        return response.message

    def _think_error(self, cause: Exception) -> AgentThinkError:
        """Return the error for a failed LLM call, carrying the cause's contract.

        The message never repeats the cause's text, which may echo the prompt;
        the cause stays reachable through `__cause__`. No traceback is logged:
        the layer that finally handles the error logs it once.
        """
        message = f"LLM call failed in agent '{self._name}'"
        if isinstance(cause, PlatformError):
            return AgentThinkError(
                message,
                code=cause.code,
                retryable=cause.retryable,
                retry_after=cause.retry_after,
            )
        return AgentThinkError(message, code="llm_error")

    def _record_usage(self, usage: TokenUsage) -> None:
        """Aggregate `usage`, and price it onto the enclosing span when possible.

        The cost lands on the span current at this point. After `agenerate`
        the provider's chat span is already closed, so that is the enclosing
        span (`invoke_agent` under an executor), which several model calls can
        share: the attribute then reports the latest one while the cost
        histogram keeps every call. A stream yields its usage chunk while the
        chat span is still open, so a streamed call's cost lands on its own
        chat span.
        """
        if self._usage_aggregator is not None:
            self._usage_aggregator.record(self._usage_key, usage)
        if self._cost_estimator is None:
            return
        cost = self._cost_estimator.cost_for(self._model, usage)
        if cost is None:
            return
        emit(ModelCost(agent_name=self._name, model=self._model, cost=cost))

    async def _generate_from_stream(
        self, messages: list[Message]
    ) -> tuple[AssistantMessage, list[str]]:
        """Consume `think_stream()` into one message and its text deltas."""
        deltas: list[str] = []
        tool_call_deltas: list[ToolCallDelta] = []

        def assembled() -> AssistantMessage:
            return AssistantMessage(
                content="".join(deltas),
                tool_calls=assemble_tool_calls(tool_call_deltas),
            )

        try:
            async for chunk in self.think_stream(messages):
                if chunk.delta:
                    deltas.append(chunk.delta)
                tool_call_deltas.extend(chunk.tool_call_deltas)
        except UsageLimitExceeded as exc:
            # Raised after the whole billed response was streamed: keep it.
            if exc.last_message is None and (deltas or tool_call_deltas):
                exc.last_message = assembled()
            exc.turn_message = exc.last_message
            raise
        return assembled(), deltas

    async def _generate_with_guardrails(
        self, messages: list[Message], generate: _Generate
    ) -> AssistantMessage:
        if self._guardrail_pipeline is None:
            return await generate(messages)

        pipeline = self._guardrail_pipeline
        ctx = GuardrailContext(messages=messages)
        own_limit: UsageLimitExceeded | None = None

        async def operation(c: GuardrailContext) -> AssistantMessage:
            nonlocal own_limit
            try:
                return await generate(c.messages)
            except UsageLimitExceeded as exc:
                own_limit = exc
                raise

        try:
            return await pipeline.run(ctx, operation)
        except UsageLimitExceeded as exc:
            reply, exc.turn_message = exc.turn_message, None
            # A limit a guardrail's own call raised carries no reply of this
            # agent's, even if that call was another Agent's.
            if exc is own_limit and reply is not None:
                exc.turn_message = await self._checked_limited_reply(
                    pipeline, ctx, reply
                )
            raise

    async def _checked_limited_reply(
        self,
        pipeline: MiddlewarePipeline[GuardrailContext, AssistantMessage],
        ctx: GuardrailContext,
        reply: AssistantMessage,
    ) -> AssistantMessage | None:
        """Run the output guardrails on a reply that crossed a usage limit.

        The limit was raised before the pipeline's `after` hooks could see the
        reply, and an unchecked reply must not join the conversation. Any
        failure drops it (fail closed); the limit stays the error the caller
        gets, so a guardrail's error, a second limit included, is only logged.
        """
        try:
            return await pipeline.after(ctx, reply)
        except Exception as exc:  # noqa: BLE001 - fail closed, the limit is re-raised
            logger.info(
                "Agent '%s' dropped the reply that crossed a usage limit: "
                "an output guardrail did not pass it (%s)",
                self._name,
                type(exc).__name__,
            )
            return None

    def _check_response_schema(self, assistant_msg: AssistantMessage) -> str | None:
        if assistant_msg.tool_calls or self._response_schema is None:
            return None
        return schema_error(self._response_schema, assistant_msg.text)

    async def think(self, messages: list[Message]) -> AssistantMessage:
        return await self._think_checked(messages, self._generate)

    async def think_from_stream(
        self, messages: list[Message]
    ) -> tuple[AssistantMessage, list[str]]:
        """Runs the model as a stream and returns the checked message with the
        text deltas a caller may emit.

        Guardrails and the response-schema retry behave as in `think()`. The
        deltas come from the accepted attempt only, so a client never sees the
        text of a rejected attempt. When a guardrail short-circuits or rewrites
        the text, the original deltas no longer match it and the deltas become
        the final text alone.
        """
        deltas: list[str] = []

        async def generate(msgs: list[Message]) -> AssistantMessage:
            nonlocal deltas
            message, deltas = await self._generate_from_stream(msgs)
            return message

        message = await self._think_checked(messages, generate)
        if "".join(deltas) != message.text:
            deltas = [message.text] if message.text else []
        return message, deltas

    async def _think_checked(
        self, messages: list[Message], generate: _Generate
    ) -> AssistantMessage:
        if self._response_schema is None:
            return await self._generate_with_guardrails(messages, generate)

        working_messages = messages
        last_msg: AssistantMessage | None = None

        async def attempt() -> AssistantMessage:
            nonlocal last_msg
            last_msg = await self._generate_with_guardrails(working_messages, generate)
            return last_msg

        async def correct(error: str) -> None:
            nonlocal working_messages
            assert last_msg is not None
            working_messages = [
                *messages,
                last_msg,
                schema_correction(error),
            ]

        try:
            return await retry_once_on_invalid(
                attempt=attempt,
                check=self._check_response_schema,
                correct=correct,
            )
        except StructuredOutputError:
            # Raised by a structured call inside the attempt (a guardrail, say),
            # not by this retry: its last_result is not an AssistantMessage.
            raise
        except RecoveryExhausted as exc:
            raise AgentRecoveryExhausted(
                f"Agent '{self._name}' could not produce a valid response",
                last_message=exc.last_result,
            ) from exc

    async def think_stream(self, messages: list[Message]) -> AsyncIterator[StreamChunk]:
        prompt, config, tools = self._build_call_args(messages)

        try:
            async for chunk in self._llm.stream(
                prompt=prompt, config=config, tools=tools
            ):
                if chunk.usage is not None:
                    self._record_usage(chunk.usage)
                yield chunk
        except (asyncio.CancelledError, UsageLimitExceeded):
            raise
        except Exception as exc:
            raise self._think_error(exc) from exc

    async def act(self, assistant_message: AssistantMessage) -> list[ToolMessage]:
        """Run the message's tool calls concurrently.

        Raises `UsageLimitExceeded`, running none of them, when they would pass
        a `tool_calls_limit`.
        """
        charge_tool_calls(len(assistant_message.tool_calls))
        return list(
            await asyncio.gather(
                *(
                    self._tool_registry.call_and_wrap(tc)
                    for tc in assistant_message.tool_calls
                )
            )
        )

    async def act_stream(
        self, assistant_message: AssistantMessage
    ) -> AsyncIterator[ToolStreamChunk | ToolMessage]:
        charge_tool_calls(len(assistant_message.tool_calls))
        for tc in assistant_message.tool_calls:
            content = ""
            is_error = False
            is_validation_error = False
            async for chunk in self._tool_registry.call_and_stream(tc):
                yield chunk
                if chunk.is_final:
                    is_error = chunk.is_error
                    is_validation_error = chunk.is_validation_error
                    if is_error:
                        # final error chunk carries the whole message, not a fragment
                        content = chunk.delta
                    else:
                        content += chunk.delta
                elif not chunk.is_error:
                    content += chunk.delta

            yield ToolMessage(
                result=ToolResult(
                    tool_call_id=tc.id,
                    name=tc.name,
                    content=content,
                    is_error=is_error,
                ),
                metadata=(
                    {TOOL_CALL_VALIDATION_ERROR_KEY: True}
                    if is_validation_error
                    else {}
                ),
            )

    async def step(
        self, messages: list[Message]
    ) -> tuple[AssistantMessage, list[ToolMessage]]:
        assistant_msg = await self.think(messages)
        if not assistant_msg.tool_calls:
            return assistant_msg, []
        tool_messages = await self.act(assistant_msg)
        return assistant_msg, tool_messages
