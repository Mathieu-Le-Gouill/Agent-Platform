import json
import math
import traceback
from typing import Any, ClassVar

import pytest
from pydantic import BaseModel

from agent_platform.core.codec import RecordCodec
from agent_platform.core.errors import RecordFormatError, UnsupportedFormatVersionError
from agent_platform.core.schemas.document import AudioDocument, ImageDocument
from agent_platform.core.schemas.enums import AudioFormat, ImageFormat, Language
from agent_platform.core.schemas.message import (
    AssistantMessage,
    AudioBlock,
    ImageBlock,
    Message,
    SystemMessage,
    TextBlock,
    ToolCall,
    ToolMessage,
    ToolResult,
    UserMessage,
)

_NOT_UTF8 = b"\xff\xfe\x00"


def _every_message() -> list[Message]:
    return [
        SystemMessage(content="be brief", language=Language.EN),
        UserMessage(content="plain text", metadata={"source": "test"}),
        UserMessage(
            content=[
                TextBlock(text="look"),
                ImageBlock(
                    image=ImageDocument(content=_NOT_UTF8, format=ImageFormat.PNG)
                ),
                ImageBlock(image="https://example.com/cat.png"),
                AudioBlock(
                    audio=AudioDocument(
                        content=b"\x80\x81", format=AudioFormat.WAV, sample_rate=16000
                    )
                ),
            ]
        ),
        AssistantMessage(
            content="calling",
            tool_calls=[ToolCall(id="c1", name="echo", arguments={"text": ["a", 1]})],
        ),
        AssistantMessage(
            tool_calls=[
                ToolCall(id="c2", name="echo", arguments={}, arguments_error="bad")
            ]
        ),
        ToolMessage(
            result=ToolResult(
                tool_call_id="c1", name="echo", content="a", is_error=True
            )
        ),
    ]


class _Note(BaseModel):
    title: str


class _Versioned(BaseModel):
    FORMAT_VERSION: ClassVar[int] = 3
    FORMAT_UPGRADES: ClassVar[dict[int, Any]] = {
        1: lambda payload: {"name": payload["title"]},
        2: lambda payload: {**payload, "tags": []},
    }

    name: str
    tags: list[str]


def _traceback_text(exc: BaseException) -> str:
    return "".join(traceback.format_exception(exc))


class _Sets(BaseModel):
    floats: frozenset[float]
    blobs: set[bytes]


class _Measured(BaseModel):
    x: float
    extra: dict[str, Any]


def _reject_non_standard(name: str) -> Any:
    raise AssertionError(f"stored JSON uses the non-standard constant {name}")


class _Indexed(BaseModel):
    FORMAT_VERSION: ClassVar[int] = 2
    FORMAT_UPGRADES: ClassVar[dict[int, Any]] = {
        1: lambda payload: {"name": payload[0]}
    }

    name: str


class _Parsing(BaseModel):
    FORMAT_VERSION: ClassVar[int] = 2
    FORMAT_UPGRADES: ClassVar[dict[int, Any]] = {
        1: lambda payload: {"n": int(payload["n"])}
    }

    n: int


class _Gapped(BaseModel):
    FORMAT_VERSION: ClassVar[int] = 2

    name: str


class TestRoundTrip:
    @pytest.mark.parametrize(
        "message", _every_message(), ids=lambda m: type(m).__name__
    )
    def test_each_message_type_round_trips_equal(self, message):
        codec: RecordCodec[list[Message]] = RecordCodec(list[Message])

        decoded = codec.decode(codec.encode([message]))

        assert decoded == [message]
        assert type(decoded[0]) is type(message)

    def test_bytes_that_are_not_utf8_round_trip_exactly(self):
        codec: RecordCodec[list[Message]] = RecordCodec(list[Message])
        message = _every_message()[2]

        (decoded,) = codec.decode(codec.encode([message]))

        image, audio = decoded.content[1].image, decoded.content[3].audio
        assert image.content == _NOT_UTF8
        assert audio.content == b"\x80\x81"

    def test_bytes_are_stored_as_base64(self):
        codec: RecordCodec[list[Message]] = RecordCodec(list[Message])

        text = codec.encode([_every_message()[2]])

        assert '{"__codec__": "bytes", "value": "//4A"}' in text

    @pytest.mark.parametrize(
        "arguments",
        [
            {"__codec__": "bytes", "value": "x"},
            {"__codec__": "dict"},
            {"__codec__": "dict", "value": {"__codec__": "bytes", "value": "x"}},
            {"__bytes_base64__": "x"},
            {"items": [{"__codec__": "bytes", "value": "eA=="}, {"__codec__": 1}]},
            {"outer": {"inner": {"__codec__": "unknown", "other": [b"\x00"]}}},
        ],
    )
    def test_user_dicts_using_the_reserved_key_round_trip_equal(self, arguments):
        codec: RecordCodec[list[Message]] = RecordCodec(list[Message])
        messages: list[Message] = [
            AssistantMessage(
                tool_calls=[ToolCall(id="c1", name="echo", arguments=arguments)]
            ),
            UserMessage(content="hi", metadata={"nested": [arguments]}),
        ]

        assert codec.decode(codec.encode(messages)) == messages

    def test_a_bytes_key_equal_to_the_reserved_key_round_trips_as_str(self):
        # JSON object keys are text: a bytes key comes back as its UTF-8 str.
        codec: RecordCodec[dict[Any, Any]] = RecordCodec(dict[Any, Any])
        record = {b"__codec__": 1, "nested": {b"__codec__": b"\x00"}}

        decoded = codec.decode(codec.encode(record))

        assert decoded == {"__codec__": 1, "nested": {"__codec__": b"\x00"}}

    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
    def test_non_finite_floats_round_trip_in_typed_and_any_fields(self, value):
        codec: RecordCodec[_Measured] = RecordCodec(_Measured)
        record = _Measured(x=value, extra={"a": value, "list": [value, 1.5]})

        text = codec.encode(record)
        decoded = codec.decode(text)

        json.loads(text, parse_constant=_reject_non_standard)
        for got in (decoded.x, decoded.extra["a"], decoded.extra["list"][0]):
            assert type(got) is float
            assert math.isnan(got) if math.isnan(value) else got == value
        assert decoded.extra["list"][1] == 1.5

    def test_nan_and_bytes_inside_sets_round_trip(self):
        codec: RecordCodec[_Sets] = RecordCodec(_Sets)
        record = _Sets(floats=frozenset({math.nan, 2.5}), blobs={b"\xff\x00", b"a"})

        decoded = codec.decode(codec.encode(record))

        finite = {f for f in decoded.floats if not math.isnan(f)}
        assert finite == {2.5}
        assert sum(math.isnan(f) for f in decoded.floats) == 1
        assert decoded.blobs == {b"\xff\x00", b"a"}

    def test_a_lone_surrogate_round_trips(self):
        codec: RecordCodec[list[Message]] = RecordCodec(list[Message])
        messages: list[Message] = [
            UserMessage(content="\ud800"),
            AssistantMessage(
                tool_calls=[ToolCall(id="c1", name="echo", arguments={"t": "\udfff"})]
            ),
        ]

        text = codec.encode(messages)

        text.encode("utf-8")
        assert codec.decode(text) == messages

    def test_a_too_deeply_nested_record_raises_record_format_error(self):
        codec: RecordCodec[Any] = RecordCodec(Any)  # type: ignore[arg-type]
        nested: list[Any] = []
        for _ in range(100_000):
            nested = [nested]

        with pytest.raises(RecordFormatError):
            codec.encode(nested)

    def test_envelope_carries_the_format_version_and_payload(self):
        codec: RecordCodec[_Note] = RecordCodec(_Note)

        envelope = json.loads(codec.encode(_Note(title="t")))

        assert envelope == {"format_version": 1, "payload": {"title": "t"}}

    def test_payload_round_trips_without_the_envelope(self):
        codec: RecordCodec[_Note] = RecordCodec(_Note)

        payload = codec.encode_payload(_Note(title="t"))

        assert json.loads(payload) == {"title": "t"}
        assert codec.decode_payload(1, payload) == _Note(title="t")

    def test_type_without_a_version_defaults_to_one(self):
        assert RecordCodec(_Note).format_version == 1

    def test_record_that_cannot_be_encoded_raises_record_format_error(self):
        codec: RecordCodec[dict[str, Any]] = RecordCodec(dict[str, Any])

        with pytest.raises(RecordFormatError, match="cannot be encoded"):
            codec.encode({"value": object()})


class TestUpgrades:
    def test_an_older_version_loads_through_each_upgrade_in_order(self):
        codec: RecordCodec[_Versioned] = RecordCodec(_Versioned)
        stored = json.dumps({"format_version": 1, "payload": {"title": "old"}})

        assert codec.decode(stored) == _Versioned(name="old", tags=[])

    def test_the_current_version_skips_upgrades(self):
        codec: RecordCodec[_Versioned] = RecordCodec(_Versioned)

        assert codec.decode_payload(3, '{"name": "n", "tags": ["x"]}') == _Versioned(
            name="n", tags=["x"]
        )

    def test_a_missing_upgrade_step_raises_record_format_error(self):
        codec: RecordCodec[_Gapped] = RecordCodec(_Gapped)

        with pytest.raises(RecordFormatError, match="No upgrade from format_version 1"):
            codec.decode_payload(1, '{"name": "n"}')

    def test_an_upgrade_that_fails_on_the_payload_raises_record_format_error(self):
        codec: RecordCodec[_Versioned] = RecordCodec(_Versioned)

        with pytest.raises(RecordFormatError, match="Could not upgrade"):
            codec.decode_payload(1, '{"no_title": true}')

    def test_an_upgrade_error_message_does_not_echo_the_payload(self):
        codec: RecordCodec[_Parsing] = RecordCodec(_Parsing)
        payload = json.dumps({"n": "SECRET-MARKER-upgrade"})

        with pytest.raises(RecordFormatError, match="Could not upgrade") as caught:
            codec.decode_payload(1, payload)

        assert "SECRET-MARKER" not in str(caught.value)
        assert "SECRET-MARKER" not in _traceback_text(caught.value)
        assert caught.value.__cause__ is None

    def test_an_upgrade_that_indexes_past_the_payload_raises_record_format_error(
        self,
    ):
        codec: RecordCodec[_Indexed] = RecordCodec(_Indexed)

        with pytest.raises(RecordFormatError, match="Could not upgrade"):
            codec.decode_payload(1, "[]")


class _SecretMarkerValue:
    pass


class TestRejection:
    @pytest.mark.parametrize(
        "stored",
        [
            '{"format_version": "SECRET-MARKER-version", "payload": {}}',
            '{"format_version": 1, "payload": {"__codec__": "SECRET-MARKER-kind",'
            ' "value": 1}}',
            '{"format_version": 1, "payload": {"__codec__": "SECRET-MARKER-kind"}}',
        ],
    )
    def test_format_error_messages_do_not_quote_stored_values(self, stored):
        codec: RecordCodec[Any] = RecordCodec(Any)  # type: ignore[arg-type]

        with pytest.raises(RecordFormatError) as caught:
            codec.decode(stored)

        assert "SECRET-MARKER" not in str(caught.value)

    def test_an_encode_error_message_does_not_quote_the_serializer_text(self):
        codec: RecordCodec[dict[str, Any]] = RecordCodec(dict[str, Any])

        with pytest.raises(RecordFormatError, match="cannot be encoded") as caught:
            codec.encode({"value": _SecretMarkerValue()})

        assert "SecretMarker" not in str(caught.value)
        assert caught.value.__cause__ is not None

    def test_an_undecodable_payload_message_does_not_quote_the_bytes(self):
        codec: RecordCodec[_Note] = RecordCodec(_Note)

        with pytest.raises(RecordFormatError, match="not valid JSON") as caught:
            codec.decode_payload(1, b'{"title": "\xfe"}')

        assert "0xfe" not in str(caught.value)
        assert "0xfe" not in _traceback_text(caught.value)
        assert caught.value.__cause__ is None

    def test_a_tagged_float_with_an_unknown_value_is_rejected(self):
        codec: RecordCodec[Any] = RecordCodec(Any)  # type: ignore[arg-type]

        with pytest.raises(RecordFormatError, match="tagged value"):
            codec.decode_payload(1, '{"__codec__": "float", "value": "1.5"}')

    def test_a_payload_that_is_not_text_raises_record_format_error(self):
        codec: RecordCodec[_Note] = RecordCodec(_Note)

        with pytest.raises(RecordFormatError, match="not valid JSON"):
            codec.decode_payload(1, 5)  # type: ignore[arg-type]

    def test_a_validation_error_message_does_not_echo_the_payload(self):
        codec: RecordCodec[_Note] = RecordCodec(_Note)

        payload = json.dumps({"title": ["SECRET-MARKER-validation"]})

        with pytest.raises(RecordFormatError, match="does not match") as caught:
            codec.decode_payload(1, payload)

        assert "SECRET-MARKER" not in str(caught.value)
        assert "SECRET-MARKER" not in _traceback_text(caught.value)
        assert caught.value.__cause__ is None

    def test_a_bytes_value_error_traceback_does_not_chain_the_cause(self):
        codec: RecordCodec[ImageDocument] = RecordCodec(ImageDocument)
        payload = json.dumps(
            {"media_type": "image", "content": {"__codec__": "bytes", "value": "=x"}}
        )

        with pytest.raises(RecordFormatError, match="not valid base64") as caught:
            codec.decode_payload(1, payload)

        assert caught.value.__cause__ is None

    def test_a_newer_version_raises_unsupported_format_version(self):
        codec: RecordCodec[_Note] = RecordCodec(_Note)
        stored = json.dumps({"format_version": 2, "payload": {"title": "t"}})

        with pytest.raises(UnsupportedFormatVersionError) as caught:
            codec.decode(stored)

        assert caught.value.context == {"format_version": 2, "supported_version": 1}
        assert caught.value.retryable is False

    @pytest.mark.parametrize(
        "depth",
        [
            100_000,  # json.loads itself hits the recursion limit
            5_000,  # json.loads accepts it, the Python recursion limit does not
        ],
    )
    def test_a_too_deeply_nested_stored_record_raises_record_format_error(self, depth):
        codec: RecordCodec[Any] = RecordCodec(Any)  # type: ignore[arg-type]
        stored = '{"format_version": 1, "payload": ' + "[" * depth + "]" * depth
        stored += "}"

        with pytest.raises(RecordFormatError):
            codec.decode(stored)

    @pytest.mark.parametrize(
        "stored",
        [
            "not json",
            b"\xff",
            "[1, 2]",
            '{"payload": {"title": "t"}}',
            '{"format_version": 1}',
            '{"format_version": "1", "payload": {"title": "t"}}',
            '{"format_version": -1, "payload": {"title": "t"}}',
            '{"format_version": true, "payload": {"title": "t"}}',
            '{"format_version": 1, "payload": {"title": 5}}',
            '{"format_version": 1, "payload": []}',
        ],
    )
    def test_malformed_records_raise_record_format_error(self, stored):
        codec: RecordCodec[_Note] = RecordCodec(_Note)

        with pytest.raises(RecordFormatError) as caught:
            codec.decode(stored)

        assert not isinstance(caught.value, UnsupportedFormatVersionError)

    @pytest.mark.parametrize(
        "tagged",
        [
            {"__codec__": "unknown", "value": "x"},
            {"__codec__": "bytes", "value": "eA==", "extra": 1},
            {"__codec__": "dict", "value": [1]},
            {"__codec__": "dict"},
        ],
    )
    def test_a_malformed_tagged_value_raises_record_format_error(self, tagged):
        codec: RecordCodec[dict[str, Any]] = RecordCodec(dict[str, Any])
        payload = json.dumps({"field": tagged})

        with pytest.raises(RecordFormatError, match="tagged value"):
            codec.decode_payload(1, payload)

    @pytest.mark.parametrize(
        "tagged",
        [
            {"__codec__": "bytes", "value": "not base64!"},
            {"__codec__": "bytes", "value": 3},
        ],
    )
    def test_a_broken_bytes_value_raises_record_format_error(self, tagged):
        codec: RecordCodec[ImageDocument] = RecordCodec(ImageDocument)
        payload = json.dumps({"media_type": "image", "content": tagged})

        with pytest.raises(RecordFormatError, match="bytes value"):
            codec.decode_payload(1, payload)
