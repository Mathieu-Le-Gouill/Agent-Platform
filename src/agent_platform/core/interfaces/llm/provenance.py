from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field, field_validator
from pydantic_core import to_jsonable_python

from agent_platform.core.errors import ConfigError, ValidationError
from agent_platform.core.interfaces.llm.base import GenerationConfigT
from agent_platform.core.interfaces.llm.config import GenerationConfig
from agent_platform.core.interfaces.llm.response import LLMResponse
from agent_platform.core.interfaces.llm.tool_spec import ToolSpec
from agent_platform.core.schemas.document import Document
from agent_platform.core.schemas.message import BaseMessage, Prompt

__all__ = [
    "PinnedModel",
    "WeightsDigestConfig",
    "CallRecord",
    "CallRecorder",
    "CallRecordSource",
    "InMemoryCallRecords",
    "canonical_request",
    "request_hash",
    "response_hash",
    "resolve_pinned_config",
]

_GENERATED_MESSAGE_FIELDS = frozenset({"id", "created_at", "metadata"})
_CALLER_SIDE_DOCUMENT_FIELDS = frozenset({"id", "metadata", "source"})
_TRANSPORT_FIELDS = frozenset({"timeout", "max_retries"})


@runtime_checkable
class WeightsDigestConfig(Protocol):
    expected_digest: str | None


class PinnedModel(BaseModel, frozen=True):
    """An exact model version, optionally bound to a weights digest, that an
    LLM call is restricted to."""

    version: str
    weights_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    """The 64-hex digest of the weights `version` must resolve to. Only a
    provider that checks weights (its config is a `WeightsDigestConfig`) can
    serve a call under this pin; `resolve_pinned_config` refuses any other."""

    @field_validator("version")
    @classmethod
    def _version_is_pinned(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("version must not be empty")
        if "latest" in value.lower():
            raise ValueError(f"{value!r} is an alias, not a pinned version")
        return value


class CallRecord(BaseModel, frozen=True):
    """One LLM call as hashed content: the canonical request and the response,
    each with its sha256. Carries no timestamp: the caller stamps its events.
    A record of another hash scheme fails validation instead of replaying."""

    hash_scheme: Literal["v1"] = "v1"
    pinned: PinnedModel
    request_hash: str
    request: dict[str, Any]
    response_hash: str
    response: LLMResponse

    def is_intact(self) -> bool:
        """Whether both stored payloads still hash to their stored hashes."""
        return (
            _digest(self.request) == self.request_hash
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
    """The request as the model sees it, in hash scheme v1 form: no generated
    ids or timestamps, no caller-side metadata, no transport settings, no
    unset fields, numbers as strings. Identical requests built twice, in any
    process, give the same payload."""
    return _stringify_numbers(
        {
            "messages": [_canonical_model(message) for message in prompt.messages],
            "tools": [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": _jsonable(tool.input_schema.model_json_schema()),
                }
                for tool in tools or []
            ],
            "config": _canonical_model(config, exclude=_TRANSPORT_FIELDS),
        }
    )


def request_hash(
    prompt: Prompt,
    config: GenerationConfig,
    tools: Sequence[ToolSpec] | None,
) -> str:
    return _digest(canonical_request(prompt, config, tools))


def response_hash(response: LLMResponse) -> str:
    return _digest(
        {
            "model": response.model,
            "finish_reason": _jsonable(response.finish_reason),
            "message": (
                None if response.message is None else _canonical_model(response.message)
            ),
        }
    )


def resolve_pinned_config(
    config: GenerationConfigT | None, pinned: PinnedModel
) -> GenerationConfig:
    """Bind a call to the pinned version. A config naming another model is an
    error, never silently overridden. A pinned weights digest must come back
    as the config's own `expected_digest`: a config without one, or with
    another, is an error too, never filled in."""
    resolved = _bind_version(config, pinned)
    if pinned.weights_digest is not None:
        if (
            not isinstance(resolved, WeightsDigestConfig)
            or resolved.expected_digest != pinned.weights_digest
        ):
            raise ConfigError(
                "pinned weights_digest needs a config whose expected_digest equals it"
            )
    return resolved


def _bind_version(
    config: GenerationConfigT | None, pinned: PinnedModel
) -> GenerationConfig:
    if config is None:
        return GenerationConfig(model=pinned.version)
    if config.model == "":
        return config.model_copy(update={"model": pinned.version})
    if config.model == pinned.version:
        return config
    raise ConfigError(
        f"config model {config.model!r} differs from pinned model {pinned.version!r}"
    )


def _canonical_model(
    model: BaseModel, exclude: frozenset[str] = frozenset()
) -> dict[str, Any]:
    # Walks model fields only, so pruning never reaches caller data such as
    # tool arguments or a JSON schema, where an empty value is meaningful.
    excluded = exclude | _excluded_fields(model)
    canonical: dict[str, Any] = {}
    for name in type(model).model_fields:
        value = getattr(model, name)
        if name in excluded or _is_unset(value):
            continue
        canonical[name] = _canonical_value(value)
    return canonical


def _excluded_fields(model: BaseModel) -> frozenset[str]:
    if isinstance(model, BaseMessage):
        return _GENERATED_MESSAGE_FIELDS
    if isinstance(model, Document):
        return _CALLER_SIDE_DOCUMENT_FIELDS
    return frozenset()


def _is_unset(value: Any) -> bool:
    # Dropping unset fields keeps old hashes valid when a release adds an
    # optional field.
    return value is None or (isinstance(value, list | dict) and not value)


def _canonical_value(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _canonical_model(value)
    if isinstance(value, list | tuple):
        return [_canonical_value(item) for item in value]
    return _jsonable(value)


def _jsonable(value: Any) -> Any:
    # `model_dump(mode="json")` decodes bytes as UTF-8 and fails on image or
    # audio content, so bytes are encoded as base64 here instead.
    return to_jsonable_python(value, bytes_mode="base64")


def _stringify_numbers(value: Any) -> Any:
    # Numbers as strings: no float formatting or 2^53 precision differences
    # between the JSON tools that read or rebuild a record.
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationError(f"cannot hash a non-finite number: {value!r}")
        return repr(value)
    if isinstance(value, dict):
        return {key: _stringify_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_stringify_numbers(item) for item in value]
    return value


def _digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        _stringify_numbers(_jsonable(payload)),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()
