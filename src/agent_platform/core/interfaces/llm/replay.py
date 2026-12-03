from __future__ import annotations

from collections.abc import AsyncIterator, Sequence

from agent_platform.core.errors import ConfigError
from agent_platform.core.interfaces.llm.base import BaseLLMProvider
from agent_platform.core.interfaces.llm.config import GenerationConfig
from agent_platform.core.interfaces.llm.errors import LLMReplayMissError
from agent_platform.core.interfaces.llm.provenance import (
    CallRecordSource,
    PinnedModel,
    request_hash,
    resolve_pinned_config,
)
from agent_platform.core.interfaces.llm.response import LLMResponse, StreamChunk
from agent_platform.core.interfaces.llm.tool_spec import ToolSpec
from agent_platform.core.schemas.message import Prompt

__all__ = ["ReplayLLMProvider"]


class ReplayLLMProvider(BaseLLMProvider):
    """Answers a call from its `CallRecord` and never reaches a network.

    A missing, mismatched or tampered record raises `LLMReplayMissError`
    instead of answering from anything else.
    """

    def __init__(self, source: CallRecordSource, pinned: PinnedModel) -> None:
        self._source = source
        self._pinned = pinned

    def generate(
        self,
        prompt: Prompt,
        config: GenerationConfig | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> LLMResponse:
        resolved = resolve_pinned_config(config, self._pinned)
        key = request_hash(prompt, resolved, tools)
        record = self._source.get(key)
        if record is None:
            raise LLMReplayMissError(f"no call record for request {key}")
        if record.request_hash != key:
            raise LLMReplayMissError(
                f"call record request hash {record.request_hash} does not match {key}"
            )
        if not record.is_intact():
            raise LLMReplayMissError(
                f"call record for request {key} does not match its hashes"
            )
        if record.pinned.version != self._pinned.version:
            raise LLMReplayMissError(
                f"call record pinned version {record.pinned.version!r} differs "
                f"from {self._pinned.version!r}"
            )
        if record.pinned.weights_digest != self._pinned.weights_digest:
            raise LLMReplayMissError(
                f"call record weights digest {record.pinned.weights_digest!r} "
                f"differs from {self._pinned.weights_digest!r}"
            )
        if record.response.model != self._pinned.version:
            raise LLMReplayMissError(
                f"call record served model {record.response.model!r} differs "
                f"from {self._pinned.version!r}"
            )
        return record.response

    async def agenerate(
        self,
        prompt: Prompt,
        config: GenerationConfig | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> LLMResponse:
        return self.generate(prompt, config, tools)

    def stream(
        self,
        prompt: Prompt,
        config: GenerationConfig | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        raise ConfigError("ReplayLLMProvider: streaming is not recorded; use agenerate")
