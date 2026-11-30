import json

import pytest

from agent_platform.core.codec import RecordCodec
from agent_platform.core.errors import UnsupportedFormatVersionError
from agent_platform.core.schemas.conversation_record import ConversationRecord
from agent_platform.core.schemas.message import AssistantMessage, UserMessage
from agent_platform.core.schemas.token import TokenUsage
from agent_platform.core.schemas.usage import Usage


class TestConversationRecord:
    def test_defaults_to_an_empty_history_and_zero_usage(self):
        record = ConversationRecord()

        assert record.messages == []
        assert record.usage == Usage()

    def test_round_trips_through_the_codec(self):
        codec = RecordCodec(ConversationRecord)
        record = ConversationRecord(
            messages=[UserMessage(content="Hi"), AssistantMessage(content="Hello")],
            usage=Usage(
                tokens=TokenUsage(input_tokens=10, output_tokens=5, reasoning_tokens=2),
                requests=2,
                tool_calls=1,
                embedding_tokens=40,
            ),
        )

        assert codec.decode(codec.encode(record)) == record
        assert codec.format_version == ConversationRecord.FORMAT_VERSION == 2

    def test_a_format_2_record_saved_before_embedding_tokens_loads_zero(self):
        codec = RecordCodec(ConversationRecord)
        stored = json.dumps(
            {
                "format_version": 2,
                "payload": {"messages": [], "usage": {"requests": 3, "tool_calls": 1}},
            }
        )

        assert codec.decode(stored).usage == Usage(requests=3, tool_calls=1)

    def test_a_format_1_record_loads_its_tokens_into_usage(self):
        codec = RecordCodec(ConversationRecord)
        history = [UserMessage(content="Hi")]
        v2_payload = json.loads(codec.encode(ConversationRecord(messages=history)))[
            "payload"
        ]
        stored = json.dumps(
            {
                "format_version": 1,
                "payload": {
                    "messages": v2_payload["messages"],
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 5,
                        "reasoning_tokens": 0,
                    },
                },
            }
        )

        record = codec.decode(stored)

        assert record.usage == Usage(
            tokens=TokenUsage(input_tokens=10, output_tokens=5)
        )
        assert record.messages == history

    def test_a_format_1_record_without_usage_loads_zero(self):
        codec = RecordCodec(ConversationRecord)
        stored = json.dumps({"format_version": 1, "payload": {"messages": []}})

        assert codec.decode(stored).usage == Usage()

    def test_a_newer_record_is_refused(self):
        codec = RecordCodec(ConversationRecord)
        stored = json.dumps({"format_version": 3, "payload": {}})

        with pytest.raises(UnsupportedFormatVersionError):
            codec.decode(stored)
