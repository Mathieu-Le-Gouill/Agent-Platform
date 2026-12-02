import pytest

pytest.importorskip("openai")

from openai.types import CompletionUsage
from openai.types.completion_usage import (
    CompletionTokensDetails,
    PromptTokensDetails,
)

from agent_platform.core.schemas.token import TokenUsage
from agent_platform.integrations.llm._chat_completions import (
    ChatCompletionStream,
    usage_from_chat_completion,
)
from tests.helpers import make_chat_completion_chunk


class TestUsageFromChatCompletion:
    def test_reads_reasoning_and_cache_as_breakdowns(self):
        usage = CompletionUsage(
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            prompt_tokens_details=PromptTokensDetails(
                cached_tokens=60, cache_write_tokens=10
            ),
            completion_tokens_details=CompletionTokensDetails(reasoning_tokens=30),
        )

        assert usage_from_chat_completion(usage) == TokenUsage(
            input_tokens=100,
            output_tokens=50,
            reasoning_tokens=30,
            cache_read_tokens=60,
            cache_write_tokens=10,
        )

    def test_usage_without_details_reads_the_totals(self):
        usage = CompletionUsage(prompt_tokens=3, completion_tokens=4, total_tokens=7)

        assert usage_from_chat_completion(usage) == TokenUsage(
            input_tokens=3, output_tokens=4
        )

    def test_missing_usage_reads_as_zero(self):
        assert usage_from_chat_completion(None) == TokenUsage()

    def test_stream_keeps_the_usage_chunk(self):
        stream = ChatCompletionStream()
        chunk = make_chat_completion_chunk()
        chunk.choices = []
        chunk.usage = CompletionUsage(
            prompt_tokens=8,
            completion_tokens=2,
            total_tokens=10,
            completion_tokens_details=CompletionTokensDetails(reasoning_tokens=1),
        )

        assert list(stream.read(chunk)) == []
        assert stream.usage == TokenUsage(
            input_tokens=8, output_tokens=2, reasoning_tokens=1
        )
