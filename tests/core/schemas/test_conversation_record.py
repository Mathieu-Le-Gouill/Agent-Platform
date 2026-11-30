from agent_platform.core.codec import RecordCodec
from agent_platform.core.schemas.conversation_record import ConversationRecord
from agent_platform.core.schemas.message import AssistantMessage, UserMessage
from agent_platform.core.schemas.token import TokenUsage


class TestConversationRecord:
    def test_defaults_to_an_empty_history_and_zero_usage(self):
        record = ConversationRecord()

        assert record.messages == []
        assert record.usage == TokenUsage.zero()

    def test_round_trips_through_the_codec(self):
        codec = RecordCodec(ConversationRecord)
        record = ConversationRecord(
            messages=[UserMessage(content="Hi"), AssistantMessage(content="Hello")],
            usage=TokenUsage(input_tokens=10, output_tokens=5, reasoning_tokens=2),
        )

        assert codec.decode(codec.encode(record)) == record
        assert codec.format_version == ConversationRecord.FORMAT_VERSION == 1
