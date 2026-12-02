"""A scripted LLM that reports usage through the real provider base.

Usage limits are recorded in `NativeLLMProvider`, so a `MagicMock` LLM never
reaches them; `ScriptedLLM` answers with scripted responses through the same
`agenerate`/`stream` code every built-in provider runs.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence

from agent_platform.core.credentials import ClientOptions, Credentials
from agent_platform.core.interfaces.llm.config import GenerationConfig
from agent_platform.core.interfaces.llm.response import (
    LLMResponse,
    StreamChunk,
    ToolCallDelta,
)
from agent_platform.core.schemas.enums import FinishReason
from agent_platform.core.schemas.message import AssistantMessage, ToolCall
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
        model="scripted-model",
        finish_reason=FinishReason.TOOL_CALL if tool_calls else FinishReason.STOP,
    )


class ScriptedLLM(NativeLLMProvider[GenerationConfig, object, object, LLMResponse]):
    """Answers each call with the next scripted response; counts vendor calls."""

    _provider_name = "scripted"
    _config_cls = GenerationConfig

    def __init__(self, responses: Sequence[LLMResponse | Exception]) -> None:
        self._credentials = Credentials()
        self._client_options = ClientOptions(max_retries=0)
        self._responses = list(responses)
        self.vendor_calls = 0
        self.prompts: list = []
        self._bind("scripted-model", None)

    def script(self, *responses: LLMResponse | Exception) -> None:
        """Queue more answers."""
        self._responses.extend(responses)

    def _next(self) -> LLMResponse:
        self.vendor_calls += 1
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def _async_client(self, config: GenerationConfig) -> object:
        return object()

    def _invoke_sync(self, client, prompt, config, tools) -> LLMResponse:
        self.prompts.append(prompt)
        return self._next()

    async def _invoke_async(self, client, prompt, config, tools) -> LLMResponse:
        self.prompts.append(prompt)
        return self._next()

    def _from_native(self, response: LLMResponse, model: str) -> LLMResponse:
        return response

    async def _stream(
        self, prompt, config=None, tools=None
    ) -> AsyncIterator[StreamChunk]:
        resolved = self._resolve(config)
        with self._observe(resolved) as call:
            self.prompts.append(prompt)
            response = self._next()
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
