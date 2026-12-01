from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from datetime import date
from typing import Any, Protocol

from pydantic import BaseModel, field_validator, model_validator
from pydantic_core import to_jsonable_python

from agent_platform.core.errors import ConfigError
from agent_platform.core.interfaces.llm.base import GenerationConfigT
from agent_platform.core.interfaces.llm.config import GenerationConfig
from agent_platform.core.interfaces.llm.response import LLMResponse
from agent_platform.core.interfaces.llm.tool_spec import ToolSpec
from agent_platform.core.schemas.message import BaseMessage, Prompt

__all__ = [
    "PinnedModel",
    "CallRecord",
    "CallRecorder",
    "CallRecordSource",
    "InMemoryCallRecords",
    "canonical_request",
    "request_hash",
    "response_hash",
    "resolve_pinned_config",
]

_GENERATED_MESSAGE_FIELDS = {"id", "created_at", "metadata"}
_CALLER_SIDE_DOCUMENT_FIELDS = ("id", "metadata", "source")
_TRANSPORT_FIELDS = {"timeout", "max_retries"}


class PinnedModel(BaseModel, frozen=True):
    """An exact model version with its training cut-off and release date: what
    a downstream system needs to know which data the model could have seen."""

    version: str
    training_cutoff: date
    release_date: date

    @field_validator("version")
    @classmethod
    def _version_is_pinned(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("version must not be empty")
        if "latest" in value.lower():
            raise ValueError(f"{value!r} is an alias, not a pinned version")
        return value

    @model_validator(mode="after")
    def _cutoff_precedes_release(self) -> PinnedModel:
        if self.training_cutoff > self.release_date:
            raise ValueError("training_cutoff must not be after release_date")
        return self


class CallRecord(BaseModel, frozen=True):
    """One LLM call as hashed content: the canonical request and the response,
    each with its sha256. Carries no timestamp: the caller stamps its events."""

    pinned: PinnedModel
    request_hash: str
    request: dict[str, Any]
    response_hash: str
    response: LLMResponse

    def is_intact(self) -> bool:
        """Whether both stored payloads still hash to their stored hashes."""
        return (
            _sha256(self.request) == self.request_hash
            and response_hash(self.response) == self.response_hash
        )


class CallRecorder(Protocol):
    def record(self, record: CallRecord) -> None: ...

    async def arecord(self, record: CallRecord) -> None: ...


class CallRecordSource(Protocol):
    def get(self, request_hash: str) -> CallRecord | None: ...


class InMemoryCallRecords:
    def __init__(self, records: Iterable[CallRecord] = ()) -> None:
        self._records = {record.request_hash: record for record in records}

    def record(self, record: CallRecord) -> None:
        self._records[record.request_hash] = record

    async def arecord(self, record: CallRecord) -> None:
        self.record(record)

    def get(self, request_hash: str) -> CallRecord | None:
        return self._records.get(request_hash)


def canonical_request(
    prompt: Prompt,
    config: GenerationConfig,
    tools: Sequence[ToolSpec] | None,
) -> dict[str, Any]:
    """The request as the model sees it: no generated ids or timestamps, no
    caller-side metadata, no transport settings, so identical requests built
    twice hash identically."""
    return {
        "messages": [_canonical_message(message) for message in prompt.messages],
        "tools": [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema.model_json_schema(),
            }
            for tool in tools or []
        ],
        "config": _jsonable(config.model_dump(exclude=_TRANSPORT_FIELDS)),
    }


def request_hash(
    prompt: Prompt,
    config: GenerationConfig,
    tools: Sequence[ToolSpec] | None,
) -> str:
    return _sha256(canonical_request(prompt, config, tools))


def response_hash(response: LLMResponse) -> str:
    return _sha256(
        {
            "model": response.model,
            "finish_reason": response.finish_reason,
            "message": (
                None
                if response.message is None
                else _canonical_message(response.message)
            ),
        }
    )


def resolve_pinned_config(
    config: GenerationConfigT | None, pinned: PinnedModel
) -> GenerationConfig:
    """Bind a call to the pinned version. A config naming another model is an
    error, never silently overridden."""
    if config is None:
        return GenerationConfig(model=pinned.version)
    if config.model == "":
        return config.model_copy(update={"model": pinned.version})
    if config.model == pinned.version:
        return config
    raise ConfigError(
        f"config model {config.model!r} differs from pinned model {pinned.version!r}"
    )


def _canonical_message(message: BaseMessage) -> dict[str, Any]:
    dumped = message.model_dump(exclude=_GENERATED_MESSAGE_FIELDS)
    content = dumped.get("content")
    if isinstance(content, list):
        for block in content:
            for key in ("image", "audio"):
                document = block.get(key)
                if isinstance(document, dict):
                    for field in _CALLER_SIDE_DOCUMENT_FIELDS:
                        document.pop(field, None)
    return _jsonable(dumped)


def _jsonable(value: Any) -> Any:
    # `model_dump(mode="json")` decodes bytes as UTF-8 and fails on image or
    # audio content, so bytes are encoded as base64 here instead.
    return to_jsonable_python(value, bytes_mode="base64")


def _sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        _jsonable(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
