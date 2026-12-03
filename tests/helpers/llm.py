"""A fake LLM provider that answers through the real provider base.

Usage limits, tracing observations, retries and error translation live in
`NativeLLMProvider`, so a `MagicMock` LLM never reaches them; `FakeLLMProvider`
answers with scripted responses through the same `agenerate`/`stream` code
every built-in provider runs.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass

from agent_platform.core.credentials import ClientOptions, Credentials
from agent_platform.core.interfaces.llm.config import GenerationConfig
from agent_platform.core.interfaces.llm.response import (
    LLMResponse,
    StreamChunk,
    ToolCallDelta,
)
from agent_platform.core.interfaces.llm.tool_spec import ToolSpec
from agent_platform.core.schemas.enums import FinishReason
from agent_platform.core.schemas.message import AssistantMessage, Prompt, ToolCall
from agent_platform.core.schemas.token import TokenUsage
from agent_platform.integrations.llm._base import NativeLLMProvider


def usage_response(
    content: str = "",
    *,
    input_tokens: int = 10,
    output_tokens: int = 5,
    tool_calls: Sequence[tuple[str, str, dict]] = (),
) -> LLMResponse:
    """A response billed `input_tokens`/`output_tokens`, with `(id, name, args)` calls."""
    return LLMResponse(
        message=AssistantMessage(
            content=content,
            tool_calls=[
                ToolCall(id=id, name=name, arguments=args)
                for id, name, args in tool_calls
            ],
        ),
        usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
        model="fake-model",
        finish_reason=FinishReason.TOOL_CALL if tool_calls else FinishReason.STOP,
    )


@dataclass(frozen=True)
class FakeLLMCall:
    """One request the fake received: the prompt and the resolved config and tools."""

    prompt: Prompt
    config: GenerationConfig
    tools: Sequence[ToolSpec] | None


# An answer queued for one call: a response, an error to raise, or an async
# function of the call that returns the response (to block or inspect it).
Scripted = (
    LLMResponse
    | BaseException
    | Callable[[FakeLLMCall], Awaitable[LLMResponse]]
    | tuple[StreamChunk | BaseException, ...]
)


class FakeLLMProvider(NativeLLMProvider[GenerationConfig, object, object, LLMResponse]):
    """Answers each call with the next scripted item and records every call."""

    _provider_name = "fake"
    _config_cls = GenerationConfig

    def __init__(self, responses: Sequence[Scripted] = ()) -> None:
        self._credentials = Credentials()
        self._client_options = ClientOptions(max_retries=0)
        self._queue: list[Scripted] = list(responses)
        self.calls: list[FakeLLMCall] = []
        self._bind("fake-model", None)

    def script(self, *items: LLMResponse | BaseException | Callable) -> None:
        """Queue one answer per expected call: a response, an error, or an async function of the call."""
        self._queue.extend(items)

    def script_stream(self, *streams: Sequence[StreamChunk | BaseException]) -> None:
        """Queue one stream per expected call.

        A stream is its chunks, optionally followed by an exception to raise
        once they have been yielded.
        """
        self._queue.extend(tuple(stream) for stream in streams)

    def _record(
        self,
        prompt: Prompt,
        config: GenerationConfig,
        tools: Sequence[ToolSpec] | None,
    ) -> FakeLLMCall:
        call = FakeLLMCall(prompt=prompt, config=config, tools=tools)
        self.calls.append(call)
        return call

    def _next(self) -> Scripted:
        if not self._queue:
            raise AssertionError(
                f"FakeLLMProvider: no scripted response left for call {len(self.calls)}"
            )
        item = self._queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def _next_response(self, call: FakeLLMCall) -> LLMResponse | Awaitable[LLMResponse]:
        item = self._next()
        if isinstance(item, tuple):
            raise AssertionError(
                f"FakeLLMProvider: call {len(self.calls)} expected a response "
                "but a stream was scripted"
            )
        if isinstance(item, LLMResponse):
            return item
        return item(call)

    def _translate(self, exc: Exception):
        # A broken script is a test bug, never a vendor failure to translate.
        if isinstance(exc, AssertionError):
            raise exc
        return super()._translate(exc)

    def _async_client(self, config: GenerationConfig) -> object:
        return object()

    def _invoke_sync(self, client, prompt, config, tools) -> LLMResponse:
        result = self._next_response(self._record(prompt, config, tools))
        if inspect.isawaitable(result):
            raise AssertionError(
                "FakeLLMProvider: an async function cannot answer a sync call"
            )
        return result

    async def _invoke_async(self, client, prompt, config, tools) -> LLMResponse:
        result = self._next_response(self._record(prompt, config, tools))
        if inspect.isawaitable(result):
            return await result
        return result

    def _from_native(self, response: LLMResponse, model: str) -> LLMResponse:
        return response

    async def _stream(
        self, prompt, config=None, tools=None
    ) -> AsyncIterator[StreamChunk]:
        resolved = self._resolve(config)
        with self._observe(resolved) as call:
            fake_call = self._record(prompt, resolved, tools)
            item = self._next()
            if isinstance(item, tuple):
                for element in item:
                    if isinstance(element, BaseException):
                        raise element
                    # `finish_reason` defaults to STOP: only a chunk that sets
                    # it ends the stream.
                    if "finish_reason" in element.model_fields_set:
                        assert not (element.delta or element.tool_call_deltas), (
                            "FakeLLMProvider: the chunk that ends a stream carries no content"
                        )
                        yield self._end_stream(
                            call,
                            element.usage,
                            element.finish_reason,
                            element.model or resolved.model,
                        )
                    else:
                        yield element
                return
            response = item if isinstance(item, LLMResponse) else await item(fake_call)
            assert response.message is not None
            if response.message.content:
                yield StreamChunk(delta=response.message.text)
            if response.message.tool_calls:
                yield StreamChunk(
                    delta="",
                    tool_call_deltas=[
                        ToolCallDelta(
                            index=index,
                            id=tc.id,
                            name=tc.name,
                            arguments_delta=json.dumps(tc.arguments),
                        )
                        for index, tc in enumerate(response.message.tool_calls)
                    ],
                )
            yield self._end_stream(
                call,
                response.usage,
                response.finish_reason,
                response.model or resolved.model,
            )
