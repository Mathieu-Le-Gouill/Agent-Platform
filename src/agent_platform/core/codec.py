"""Versioned JSON encoding of the records a `Checkpointer` backend stores.

A record is stored as `{"format_version": <int>, "payload": <JSON>}`. The
record type owns its current version (`FORMAT_VERSION`, 1 when absent) and
the functions that upgrade an older payload by one version
(`FORMAT_UPGRADES[n]` turns a version-n payload into a version-n+1 one).
"""

from __future__ import annotations

import base64
import binascii
import json
import math
from collections.abc import Callable, Mapping
from typing import Any, Generic, TypeVar

from pydantic import TypeAdapter
from pydantic import ValidationError as PydanticValidationError

from agent_platform.core.errors import RecordFormatError, UnsupportedFormatVersionError

__all__ = ["RecordCodec", "Upgrade"]

RecordT = TypeVar("RecordT")

Upgrade = Callable[[Any], Any]

# Pydantic writes bytes into JSON as UTF-8 text, which fails on image and audio
# content. The codec writes each bytes value as `{_TAG: "bytes", "value": <base64>}`
# instead, so it decodes without knowing the field's type and no public model's
# own JSON serialization changes. A dict of the record that itself holds `_TAG`
# is escaped as `{_TAG: "dict", "value": {...}}`, so no stored data can pass for
# a tag.
_TAG = "__codec__"
# A bytes key turns into its UTF-8 str in JSON, so it is reserved too.
_TAG_BYTES = _TAG.encode()
_BYTES_KIND = "bytes"
_DICT_KIND = "dict"
# Pydantic writes NaN and infinities into JSON as null, which no float field
# accepts back, and standard JSON has no literal for them: they are stored as
# `{_TAG: "float", "value": "nan" | "inf" | "-inf"}`.
_FLOAT_KIND = "float"
_NON_FINITE = frozenset({"nan", "inf", "-inf"})

_JSON_VALUES: TypeAdapter[Any] = TypeAdapter(Any)


class RecordCodec(Generic[RecordT]):
    def __init__(self, record_type: type[RecordT]) -> None:
        self._adapter: TypeAdapter[RecordT] = TypeAdapter(record_type)
        self._version: int = getattr(record_type, "FORMAT_VERSION", 1)
        self._upgrades: Mapping[int, Upgrade] = getattr(
            record_type, "FORMAT_UPGRADES", {}
        )

    @property
    def format_version(self) -> int:
        return self._version

    def encode(self, record: RecordT) -> str:
        envelope = {"format_version": self._version, "payload": self._dump(record)}
        return _to_json(envelope)

    def decode(self, data: str | bytes) -> RecordT:
        envelope = _parse_json(data)
        if not isinstance(envelope, dict) or not {"format_version", "payload"} <= (
            envelope.keys()
        ):
            raise RecordFormatError(
                "Stored record is not a {format_version, payload} envelope",
                code="record_format",
            )
        return self._load(envelope["format_version"], envelope["payload"])

    def encode_payload(self, record: RecordT) -> str:
        """The payload alone, for a store that keeps `format_version` in its own column."""
        return _to_json(self._dump(record))

    def decode_payload(self, format_version: int, payload: str | bytes) -> RecordT:
        return self._load(format_version, _parse_json(payload))

    def _dump(self, record: RecordT) -> Any:
        try:
            plain = self._adapter.dump_python(record, mode="python")
            return _JSON_VALUES.dump_python(_tag(plain), mode="json")
        # PydanticSerializationError subclasses ValueError.
        except (ValueError, RecursionError) as exc:
            raise RecordFormatError(
                "Record cannot be encoded as JSON", code="record_format"
            ) from exc

    def _load(self, format_version: Any, payload: Any) -> RecordT:
        version = self._check_version(format_version)
        while version < self._version:
            payload = self._upgrade(version, payload)
            version += 1
        try:
            return self._adapter.validate_python(_untag(payload))
        except PydanticValidationError as exc:
            # `from None`: the pydantic error quotes the stored input, and a
            # logged traceback would print it with the cause.
            raise RecordFormatError(
                f"Stored payload does not match the record type: {_summary(exc)}",
                code="record_format",
            ) from None
        except RecursionError as exc:
            raise RecordFormatError(
                "Stored payload is nested too deeply", code="record_format"
            ) from exc

    def _check_version(self, format_version: Any) -> int:
        if type(format_version) is not int or format_version < 0:
            raise RecordFormatError(
                "Invalid format_version: a non-negative int is required, got "
                f"{type(format_version).__name__}",
                code="record_format",
            )
        if format_version > self._version:
            raise UnsupportedFormatVersionError(
                f"Stored record has format_version {format_version}, newer than "
                f"the {self._version} this code reads",
                code="unsupported_format_version",
                context={
                    "format_version": format_version,
                    "supported_version": self._version,
                },
            )
        return format_version

    def _upgrade(self, version: int, payload: Any) -> Any:
        upgrade = self._upgrades.get(version)
        if upgrade is None:
            raise RecordFormatError(
                f"No upgrade from format_version {version}", code="record_format"
            )
        try:
            return upgrade(payload)
        except (LookupError, TypeError, ValueError, AttributeError) as exc:
            raise RecordFormatError(
                f"Could not upgrade payload from format_version {version}: "
                f"{type(exc).__name__}",
                code="record_format",
            ) from None  # the upgrade's own error can quote the payload


def _summary(exc: PydanticValidationError) -> str:
    """Count and kinds of the validation errors, without any stored value."""
    kinds = sorted({error["type"] for error in exc.errors(include_input=False)})
    return f"{exc.error_count()} error(s) of type {', '.join(kinds)}"


def _to_json(value: Any) -> str:
    # ASCII output escapes a lone surrogate as `\udXXX`, which then round-trips
    # instead of failing wherever the text is encoded as UTF-8. `value` comes
    # from `_dump`, which already rejected what JSON cannot hold.
    return json.dumps(value)


def _parse_json(data: str | bytes) -> Any:
    try:
        return json.loads(data)
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError) as exc:
        raise RecordFormatError(
            f"Stored record is not valid JSON: {type(exc).__name__}",
            code="record_format",
        ) from None  # a UnicodeDecodeError quotes the stored byte
    except RecursionError as exc:
        raise RecordFormatError(
            "Stored record is nested too deeply", code="record_format"
        ) from exc


def _tag(value: Any) -> Any:
    if isinstance(value, bytes | bytearray):
        return {_TAG: _BYTES_KIND, "value": base64.b64encode(value).decode("ascii")}
    if isinstance(value, float) and not math.isfinite(value):
        name = "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
        return {_TAG: _FLOAT_KIND, "value": name}
    if isinstance(value, dict):
        items = {key: _tag(item) for key, item in value.items()}
        reserved = _TAG in value or _TAG_BYTES in value
        return {_TAG: _DICT_KIND, "value": items} if reserved else items
    if isinstance(value, list | tuple | set | frozenset):
        return [_tag(item) for item in value]
    return value


def _untag(value: Any) -> Any:
    if isinstance(value, dict):
        if _TAG in value:
            return _untag_tagged(value)
        return _untag_items(value)
    if isinstance(value, list):
        return [_untag(item) for item in value]
    return value


def _untag_items(value: dict[Any, Any]) -> dict[Any, Any]:
    return {key: _untag(item) for key, item in value.items()}


def _untag_tagged(value: dict[Any, Any]) -> Any:
    kind = value[_TAG]
    if value.keys() == {_TAG, "value"}:
        if kind == _BYTES_KIND:
            return _decode_base64(value["value"])
        if kind == _DICT_KIND and isinstance(value["value"], dict):
            return _untag_items(value["value"])
        if kind == _FLOAT_KIND and value["value"] in _NON_FINITE:
            return float(value["value"])
    raise RecordFormatError(
        f"Stored tagged value is malformed (kind of type {type(kind).__name__})",
        code="record_format",
    )


def _decode_base64(text: Any) -> bytes:
    if not isinstance(text, str):
        raise RecordFormatError(
            "Stored bytes value is not a string", code="record_format"
        )
    try:
        return base64.b64decode(text, validate=True)
    except binascii.Error as exc:
        raise RecordFormatError(
            f"Stored bytes value is not valid base64: {exc}", code="record_format"
        ) from None  # keep the stored value's decoder state out of tracebacks
