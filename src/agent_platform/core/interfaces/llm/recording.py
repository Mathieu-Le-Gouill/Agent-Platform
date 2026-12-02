from __future__ import annotations

from collections.abc import AsyncIterator, Sequence

from agent_platform.core.errors import ConfigError
from agent_platform.core.interfaces.llm.base import BaseLLMProvider
from agent_platform.core.interfaces.llm.config import GenerationConfig
from agent_platform.core.interfaces.llm.errors import LLMServedModelMismatchError
from agent_platform.core.interfaces.llm.provenance import (
    CallRecord,
    CallRecorder,
    PinnedModel,
    canonical_request,
    request_hash,
    resolve_pinned_config,
    response_hash,
)
from agent_platform.core.interfaces.llm.response import LLMResponse, StreamChunk
from agent_platform.core.interfaces.llm.tool_spec import ToolSpec
from agent_platform.core.schemas.message import Prompt

__all__ = ["RecordingLLMProvider"]


class RecordingLLMProvider(BaseLLMProvider):
    """Calls only the pinned model and hands a `CallRecord` of every answered
    call to `recorder` before returning it.

    Fails closed: a recorder error propagates and the response is not
    returned. A failed inner call records nothing, and neither does a response
    whose served model differs from the pin (`LLMServedModelMismatchError`). Streaming is refused,
    since a partial stream has no single response to hash.
    """

    def __init__(
        self, inner: BaseLLMProvider, pinned: PinnedModel, recorder: CallRecorder
    ) -> None:
        self._inner = inner
        self._pinned = pinned
        self._recorder = recorder

    def generate(
        self,
        prompt: Prompt,
        config: GenerationConfig | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> LLMResponse:
        resolved = resolve_pinned_config(config, self._pinned)
        response = self._inner.generate(prompt, resolved, tools)
        self._check_served_model(response)
        self._recorder.record(self._record(prompt, resolved, tools, response))
        return response

    async def agenerate(
        self,
        prompt: Prompt,
        config: GenerationConfig | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> LLMResponse:
        resolved = resolve_pinned_config(config, self._pinned)
        response = await self._inner.agenerate(prompt, resolved, tools)
        self._check_served_model(response)
        await self._recorder.arecord(self._record(prompt, resolved, tools, response))
        return response

    def stream(
        self,
        prompt: Prompt,
        config: GenerationConfig | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        raise ConfigError(
            "RecordingLLMProvider: streaming is not recorded; use agenerate"
        )

    def _check_served_model(self, response: LLMResponse) -> None:
        if response.model != self._pinned.version:
            raise LLMServedModelMismatchError(
                f"served model {response.model!r} differs from pinned "
                f"{self._pinned.version!r}"
            )

    def _record(
        self,
        prompt: Prompt,
        config: GenerationConfig,
        tools: Sequence[ToolSpec] | None,
        response: LLMResponse,
    ) -> CallRecord:
        return CallRecord(
            pinned=self._pinned,
            request_hash=request_hash(prompt, config, tools),
            request=canonical_request(prompt, config, tools),
            response_hash=response_hash(response),
            response=response,
        )
