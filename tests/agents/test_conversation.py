import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from pydantic import BaseModel

from agent_platform.agents.context import SummarizingStrategy, TurnCountStrategy
from agent_platform.agents.conversation import ConversationAgent
from agent_platform.agents.errors import (
    AgentMaxIterations,
    AgentThinkError,
    ConversationSaveError,
)
from agent_platform.agents.tools.base import Tool
from agent_platform.agents.tools.registry import ToolRegistry
from agent_platform.core.cost import ModelPricing, StaticPricingTable
from agent_platform.core.errors import ConfigError, ProviderError
from agent_platform.core.persistence import InMemoryCheckpointer
from agent_platform.core.schemas.conversation_record import ConversationRecord
from agent_platform.core.schemas.message import (
    UserMessage,
)
from agent_platform.core.schemas.token import TokenUsage
from agent_platform.core.schemas.usage import Usage
from agent_platform.core.token_usage import TokenUsageAggregator
from agent_platform.core.usage import UsageLimitExceeded, UsageLimits
from agent_platform.integrations.persistence import SQLiteCheckpointer
from tests.helpers import make_fake_llm_response
from tests.helpers.usage import ScriptedLLM, usage_response


def _usage(input_tokens: int, output_tokens: int, *, requests: int) -> Usage:
    return Usage(
        tokens=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
        requests=requests,
    )


class _EchoTool(Tool):
    name = "echo"
    description = "Echoes the input"
    input_schema = BaseModel

    async def run(self, **kwargs):
        return kwargs.get("text", "")


@pytest.fixture
def registry():
    r = ToolRegistry()
    r.register(_EchoTool())
    return r


class TestConversationConstruction:
    def test_empty_history(self, mock_llm):
        agent = ConversationAgent(name="conv", llm=mock_llm)
        assert agent.history == []

    def test_default_max_iterations(self, mock_llm):
        agent = ConversationAgent(name="conv", llm=mock_llm)
        assert agent._executor.max_iterations == 10

    def test_custom_max_iterations(self, mock_llm):
        agent = ConversationAgent(name="conv", llm=mock_llm, max_iterations=3)
        assert agent._executor.max_iterations == 3

    def test_max_history_turns_default(self, mock_llm):
        agent = ConversationAgent(name="conv", llm=mock_llm)
        assert agent._context_strategy is None

    def test_max_history_turns_builds_turn_count_strategy(self, mock_llm):
        agent = ConversationAgent(name="conv", llm=mock_llm, max_history_turns=2)
        assert isinstance(agent._context_strategy, TurnCountStrategy)

    def test_context_strategy_and_max_history_turns_conflict_raises(self, mock_llm):
        with pytest.raises(ValueError, match="not both"):
            ConversationAgent(
                name="conv",
                llm=mock_llm,
                max_history_turns=2,
                context_strategy=TurnCountStrategy(2),
            )

    def test_conversation_id_default(self, mock_llm):
        agent = ConversationAgent(name="conv", llm=mock_llm)
        assert agent.conversation_id is not None

    def test_conversation_id_custom(self, mock_llm):
        from uuid import uuid4

        cid = uuid4()
        agent = ConversationAgent(name="conv", llm=mock_llm, conversation_id=cid)
        assert agent.conversation_id == cid


class TestConversationHistory:
    def test_add_user_message(self, mock_llm):
        agent = ConversationAgent(name="conv", llm=mock_llm)
        agent.add_user_message("Hello")
        assert len(agent.history) == 1
        assert agent.history[0].content == "Hello"
        assert agent.history[0].role.value == "user"

    def test_clear_history(self, mock_llm):
        agent = ConversationAgent(name="conv", llm=mock_llm)
        agent.add_user_message("Hello")
        agent.clear_history()
        assert agent.history == []

    def test_history_is_copy(self, mock_llm):
        agent = ConversationAgent(name="conv", llm=mock_llm)
        agent.add_user_message("Hello")
        h = agent.history
        h.append(UserMessage(content="Extra"))
        assert len(agent.history) == 1

    def test_multiple_user_messages(self, mock_llm):
        agent = ConversationAgent(name="conv", llm=mock_llm)
        agent.add_user_message("First")
        agent.add_user_message("Second")
        assert len(agent.history) == 2


class TestConversationChat:
    @pytest.mark.asyncio
    async def test_simple_chat_appends_to_history(self, mock_llm):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="Hello back")
        agent = ConversationAgent(name="conv", llm=mock_llm)
        result = await agent.chat("Hi")
        assert result == "Hello back"
        assert len(agent.history) == 2
        assert agent.history[0].content == "Hi"
        assert agent.history[1].content == "Hello back"

    @pytest.mark.asyncio
    async def test_chat_with_system_prompt(self, mock_llm):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="Sure")
        agent = ConversationAgent(
            name="sys",
            llm=mock_llm,
            system_prompt="You are helpful.",
        )
        await agent.chat("Do something")
        call_kwargs = mock_llm.agenerate.call_args[1]
        prompt = call_kwargs["prompt"]
        assert prompt.system_prompt() == "You are helpful."

    @pytest.mark.asyncio
    async def test_chat_accumulates_history(self, mock_llm):
        mock_llm.agenerate.return_value = make_fake_llm_response(
            content="First response"
        )
        agent = ConversationAgent(name="conv", llm=mock_llm)
        await agent.chat("First message")
        assert len(agent.history) == 2

        mock_llm.agenerate.return_value = make_fake_llm_response(
            content="Second response"
        )
        await agent.chat("Second message")
        assert len(agent.history) == 4
        assert agent.history[2].content == "Second message"
        assert agent.history[3].content == "Second response"

    @pytest.mark.asyncio
    async def test_chat_includes_history_in_prompt(self, mock_llm):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="R1")
        agent = ConversationAgent(name="conv", llm=mock_llm)
        await agent.chat("First")

        mock_llm.agenerate.return_value = make_fake_llm_response(content="R2")
        await agent.chat("Second")

        call_kwargs = mock_llm.agenerate.call_args[1]
        prompt = call_kwargs["prompt"]
        messages = prompt.messages
        assert len(messages) == 3
        assert messages[0].content == "First"
        assert messages[1].content == "R1"
        assert messages[2].content == "Second"

    @pytest.mark.asyncio
    async def test_chat_clear_history(self, mock_llm):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="R1")
        agent = ConversationAgent(name="conv", llm=mock_llm)
        await agent.chat("First")
        agent.clear_history()
        assert len(agent.history) == 0

    @pytest.mark.asyncio
    async def test_chat_with_tool_round(self, mock_llm, registry):
        call_count = 0

        async def gen(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return make_fake_llm_response(
                    content="",
                    tool_calls=[
                        {"id": "c1", "name": "echo", "args": {"text": "hello"}},
                    ],
                )
            return make_fake_llm_response(content="Echoed: hello")

        mock_llm.agenerate.side_effect = gen

        agent = ConversationAgent(
            name="tool-conv",
            llm=mock_llm,
            tool_registry=registry,
        )
        result = await agent.chat("Say hello")
        assert result == "Echoed: hello"
        assert len(agent.history) >= 3


class TestConversationTruncation:
    @pytest.mark.asyncio
    async def test_truncation_drops_oldest_turns(self, mock_llm):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="Response")
        agent = ConversationAgent(
            name="trunc",
            llm=mock_llm,
            max_history_turns=1,
        )

        await agent.chat("Turn 1")
        assert len(agent.history) == 2

        await agent.chat("Turn 2")
        assert len(agent.history) == 2
        assert agent.history[0].content == "Turn 2"
        assert agent.history[1].content == "Response"

    @pytest.mark.asyncio
    async def test_truncation_preserves_system_prompt(self, mock_llm):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="Response")
        agent = ConversationAgent(
            name="trunc-sys",
            llm=mock_llm,
            system_prompt="System msg",
            max_history_turns=1,
        )

        await agent.chat("Turn 1")
        await agent.chat("Turn 2")
        assert len(agent.history) == 2
        assert agent.history[0].content == "Turn 2"
        assert agent.history[1].content == "Response"

    @pytest.mark.asyncio
    async def test_custom_context_strategy_is_used(self, mock_llm):
        class _KeepLastTwo:
            async def trim(self, history):
                return history[-2:]

        mock_llm.agenerate.return_value = make_fake_llm_response(content="Response")
        agent = ConversationAgent(
            name="custom-strategy",
            llm=mock_llm,
            context_strategy=_KeepLastTwo(),
        )
        await agent.chat("Turn 1")
        await agent.chat("Turn 2")
        assert len(agent.history) == 2
        assert agent.history[0].content == "Turn 2"
        assert agent.history[1].content == "Response"

    @pytest.mark.asyncio
    async def test_no_truncation_when_not_set(self, mock_llm):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="R")
        agent = ConversationAgent(name="no-trunc", llm=mock_llm)

        for i in range(5):
            await agent.chat(f"Turn {i}")
        assert len(agent.history) == 10


@pytest.mark.asyncio
async def test_transcribe_search_summarize_integration():
    from agent_platform.agents.tools import SearchTool, TranscribeTool
    from agent_platform.components.ingestion.speech_to_text.component import (
        SpeechToText,
    )
    from agent_platform.components.retrieval.embedder.component import Embedder
    from agent_platform.components.retrieval.vector_search.component import (
        VectorSearch,
    )
    from agent_platform.core.interfaces.embeddings.base import BaseEmbeddingProvider
    from agent_platform.core.interfaces.embeddings.response import EmbeddingResponse
    from agent_platform.core.interfaces.speech.base import BaseSpeechToText
    from agent_platform.core.interfaces.vector_store.base import BaseVectorStore
    from agent_platform.core.schemas.chunk import TextChunk
    from agent_platform.core.schemas.conversation import Transcript, Utterance
    from agent_platform.core.schemas.embedding import Embedding
    from agent_platform.core.schemas.score import Score

    stt = AsyncMock(spec=BaseSpeechToText)
    stt.transcribe = AsyncMock(
        return_value=Transcript(
            utterances=[
                Utterance(text="What is the capital of France?", confidence=0.98)
            ],
        )
    )

    embedder = AsyncMock(spec=BaseEmbeddingProvider)
    embedder.aembed_document = AsyncMock(
        return_value=EmbeddingResponse(
            embeddings=[Embedding.from_list([0.1, 0.2, 0.3])],
            model="test",
        )
    )

    store = AsyncMock(spec=BaseVectorStore)
    store.search_with_scores = AsyncMock(
        return_value=[
            (
                TextChunk(text="Paris is the capital of France.", index=0),
                Score.similarity(0.95),
            ),
            (
                TextChunk(text="France is in Western Europe.", index=1),
                Score.similarity(0.85),
            ),
        ]
    )

    transcribe_tool = TranscribeTool(speech_to_text=SpeechToText(backend=stt))
    search_tool = SearchTool(
        embedder=Embedder(backend=embedder),
        vector_search=VectorSearch(backend=store),
    )

    registry = ToolRegistry()
    registry.register(transcribe_tool)
    registry.register(search_tool)

    llm = MagicMock()
    llm.agenerate = AsyncMock()

    call_count = 0

    async def generate_side_effect(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return make_fake_llm_response(
                content="",
                tool_calls=[
                    {"id": "t1", "name": "transcribe", "args": {"data": b"audio_data"}},
                ],
            )
        if call_count == 2:
            return make_fake_llm_response(
                content="",
                tool_calls=[
                    {
                        "id": "t2",
                        "name": "search",
                        "args": {"query": "capital of France", "k": 3},
                    },
                ],
            )
        return make_fake_llm_response(
            content="Summary: The user asked about the capital of France. "
            "The search results show that Paris is the capital of France."
        )

    llm.agenerate.side_effect = generate_side_effect

    agent = ConversationAgent(
        name="audio-search-summarize",
        llm=llm,
        tool_registry=registry,
        system_prompt="You are a helpful assistant that transcribes audio, "
        "searches for relevant information, and summarizes.",
    )

    result = await agent.chat(
        "Please transcribe and find info about the capital of France"
    )

    assert "Summary" in result
    assert "Paris" in result
    assert llm.agenerate.await_count == 3
    assert stt.transcribe.await_count == 1
    assert embedder.aembed_document.await_count == 1
    assert store.search_with_scores.await_count == 1


class TestConversationCheckpointing:
    @pytest.mark.asyncio
    async def test_chat_saves_history_when_checkpointer_set(self):
        llm = ScriptedLLM([usage_response("Hi back")])
        checkpointer: InMemoryCheckpointer[ConversationRecord] = InMemoryCheckpointer()
        agent = ConversationAgent(name="conv", llm=llm, checkpointer=checkpointer)

        await agent.chat("Hi")

        saved = await checkpointer.load(str(agent.conversation_id))
        assert saved is not None
        assert len(saved.messages) == 2
        assert saved.usage == _usage(10, 5, requests=1)

    @pytest.mark.asyncio
    async def test_saved_record_carries_the_cumulative_usage(self):
        llm = ScriptedLLM([usage_response("Hi back"), usage_response("Again")])
        checkpointer: InMemoryCheckpointer[ConversationRecord] = InMemoryCheckpointer()
        agent = ConversationAgent(
            name="conv",
            llm=llm,
            checkpointer=checkpointer,
            token_usage_aggregator=TokenUsageAggregator(),
        )

        await agent.chat("Hi")
        await agent.chat("Again")

        saved = await checkpointer.load(str(agent.conversation_id))
        assert saved is not None
        assert saved.usage == _usage(20, 10, requests=2)
        assert saved.usage == agent.usage
        assert saved.messages == agent.history

    @pytest.mark.asyncio
    async def test_no_checkpointer_by_default(self, mock_llm):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="Hi back")
        agent = ConversationAgent(name="conv", llm=mock_llm)
        await agent.chat("Hi")
        assert agent._checkpointer is None

    @pytest.mark.asyncio
    async def test_resume_reconstructs_history(self, mock_llm):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="Hi back")
        checkpointer: InMemoryCheckpointer[ConversationRecord] = InMemoryCheckpointer()
        original = ConversationAgent(
            name="conv", llm=mock_llm, checkpointer=checkpointer
        )
        await original.chat("Hi")
        cid = original.conversation_id

        resumed = await ConversationAgent.resume(
            conversation_id=cid,
            checkpointer=checkpointer,
            name="conv",
            llm=mock_llm,
        )

        assert resumed.conversation_id == cid
        assert len(resumed.history) == 2
        assert resumed.history[0].content == "Hi"

    @pytest.mark.asyncio
    async def test_resume_with_no_saved_state_starts_empty(self, mock_llm):
        from uuid import uuid4

        checkpointer: InMemoryCheckpointer[ConversationRecord] = InMemoryCheckpointer()
        resumed = await ConversationAgent.resume(
            conversation_id=uuid4(),
            checkpointer=checkpointer,
            name="conv",
            llm=mock_llm,
        )
        assert resumed.history == []

    @pytest.mark.asyncio
    async def test_resume_restores_the_usage_into_the_aggregator(self):
        cid = uuid4()
        checkpointer: InMemoryCheckpointer[ConversationRecord] = InMemoryCheckpointer()
        saved_usage = _usage(100, 50, requests=4)
        await checkpointer.save(
            str(cid),
            ConversationRecord(messages=[UserMessage(content="Hi")], usage=saved_usage),
        )
        aggregator = TokenUsageAggregator()
        aggregator.record(str(cid), TokenUsage(input_tokens=7))

        resumed = await ConversationAgent.resume(
            conversation_id=cid,
            checkpointer=checkpointer,
            name="conv",
            llm=ScriptedLLM([usage_response("Hello")]),
            token_usage_aggregator=aggregator,
        )

        assert resumed.token_usage == saved_usage.tokens
        assert resumed.usage == saved_usage
        await resumed.chat("Again")
        saved = await checkpointer.load(str(cid))
        assert saved is not None
        assert saved.usage == _usage(110, 55, requests=5)

    @pytest.mark.asyncio
    async def test_resume_without_aggregator_grows_the_saved_usage(self):
        cid = uuid4()
        checkpointer: InMemoryCheckpointer[ConversationRecord] = InMemoryCheckpointer()
        await checkpointer.save(
            str(cid), ConversationRecord(usage=_usage(100, 50, requests=4))
        )
        resumed = await ConversationAgent.resume(
            conversation_id=cid,
            checkpointer=checkpointer,
            name="conv",
            llm=ScriptedLLM([usage_response("Hello")]),
        )

        await resumed.chat("Hi")

        saved = await checkpointer.load(str(cid))
        assert saved is not None
        assert saved.usage == _usage(110, 55, requests=5)
        assert len(saved.messages) == 2

    @pytest.mark.asyncio
    async def test_saved_usage_is_cumulative_without_an_aggregator(self):
        llm = ScriptedLLM([usage_response("Hello"), usage_response("Hello")])
        checkpointer: InMemoryCheckpointer[ConversationRecord] = InMemoryCheckpointer()
        agent = ConversationAgent(name="conv", llm=llm, checkpointer=checkpointer)

        await agent.chat("Hi")
        await agent.chat("Again")

        saved = await checkpointer.load(str(agent.conversation_id))
        assert saved is not None
        assert saved.usage == _usage(20, 10, requests=2)
        assert agent.token_usage == TokenUsage.zero()

    @pytest.mark.asyncio
    async def test_resume_after_a_restart_with_sqlite_matches_history_and_usage(
        self, tmp_path
    ):
        llm = ScriptedLLM([usage_response("Hi back")])
        db = tmp_path / "conversations.db"
        original = ConversationAgent(
            name="conv",
            llm=llm,
            checkpointer=SQLiteCheckpointer(db, ConversationRecord, namespace="c"),
            token_usage_aggregator=TokenUsageAggregator(),
        )
        await original.chat("Hi")

        resumed = await ConversationAgent.resume(
            conversation_id=original.conversation_id,
            checkpointer=SQLiteCheckpointer(db, ConversationRecord, namespace="c"),
            name="conv",
            llm=llm,
            token_usage_aggregator=TokenUsageAggregator(),
        )

        assert resumed.history == original.history
        assert resumed.token_usage == original.token_usage
        assert resumed.token_usage == TokenUsage(input_tokens=10, output_tokens=5)
        assert resumed.usage == original.usage == _usage(10, 5, requests=1)


class _FailingOnceCheckpointer(InMemoryCheckpointer[ConversationRecord]):
    def __init__(self) -> None:
        super().__init__()
        self.fail_next = True

    async def save(self, key: str, state: ConversationRecord) -> None:
        if self.fail_next:
            self.fail_next = False
            raise ProviderError("database is locked", retryable=True)
        await super().save(key, state)


class TestConversationUsageLimits:
    async def test_the_saved_usage_carries_its_cost(self):
        pricing = StaticPricingTable(
            {"scripted-model": ModelPricing(input_per_1k=1.0, output_per_1k=1.0)}
        )
        checkpointer: InMemoryCheckpointer[ConversationRecord] = InMemoryCheckpointer()
        agent = ConversationAgent(
            name="conv",
            llm=ScriptedLLM([usage_response("one")]),
            checkpointer=checkpointer,
            cost_estimator=pricing,
        )

        await agent.chat("Hi")

        saved = await checkpointer.load(str(agent.conversation_id))
        assert saved is not None
        assert saved.usage.cost == pytest.approx(0.015)

    def test_a_conversation_cost_limit_needs_an_estimator(self):
        with pytest.raises(ConfigError, match="needs a cost estimator"):
            ConversationAgent(
                name="conv",
                llm=ScriptedLLM([]),
                conversation_usage_limits=UsageLimits(cost_limit=1.0),
            )

    async def test_the_conversation_limit_spans_turns(self):
        llm = ScriptedLLM([usage_response("one"), usage_response("two")])
        checkpointer: InMemoryCheckpointer[ConversationRecord] = InMemoryCheckpointer()
        agent = ConversationAgent(
            name="conv",
            llm=llm,
            checkpointer=checkpointer,
            conversation_usage_limits=UsageLimits(request_limit=1),
        )

        assert await agent.chat("Hi") == "one"
        with pytest.raises(UsageLimitExceeded) as caught:
            await agent.chat("Again")

        assert caught.value.scope == "conversation"
        assert llm.vendor_calls == 1
        saved = await checkpointer.load(str(agent.conversation_id))
        assert saved is not None
        assert saved.usage.requests == 1

    async def test_the_conversation_limit_counts_the_saved_usage_after_resume(self):
        cid = uuid4()
        checkpointer: InMemoryCheckpointer[ConversationRecord] = InMemoryCheckpointer()
        await checkpointer.save(
            str(cid), ConversationRecord(usage=_usage(5, 5, requests=1))
        )
        llm = ScriptedLLM([usage_response("never")])
        resumed = await ConversationAgent.resume(
            conversation_id=cid,
            checkpointer=checkpointer,
            name="conv",
            llm=llm,
            conversation_usage_limits=UsageLimits(request_limit=1),
        )

        with pytest.raises(UsageLimitExceeded):
            await resumed.chat("Hi")

        assert llm.vendor_calls == 0

    async def test_each_turn_gets_its_own_run_limit(self):
        llm = ScriptedLLM([usage_response("one"), usage_response("two")])
        agent = ConversationAgent(
            name="conv", llm=llm, usage_limits=UsageLimits(request_limit=1)
        )

        assert await agent.chat("Hi") == "one"
        assert await agent.chat("Again") == "two"

    async def test_a_crossing_answer_is_kept_and_a_refused_summary_still_saves(self):
        main = ScriptedLLM(
            [usage_response("paid answer", input_tokens=10, output_tokens=5)]
        )
        summarizer = ScriptedLLM([usage_response("summary")])
        checkpointer: InMemoryCheckpointer[ConversationRecord] = InMemoryCheckpointer()
        agent = ConversationAgent(
            name="conv",
            llm=main,
            checkpointer=checkpointer,
            context_strategy=SummarizingStrategy(summarizer, max_turns=1),
            conversation_usage_limits=UsageLimits(total_tokens_limit=10),
        )
        agent.add_user_message("an earlier turn")

        with pytest.raises(UsageLimitExceeded):
            await agent.chat("Hi")

        assert summarizer.vendor_calls == 0
        assert [m.text for m in agent.history] == [
            "an earlier turn",
            "Hi",
            "paid answer",
        ]
        saved = await checkpointer.load(str(agent.conversation_id))
        assert saved is not None
        assert saved.messages == agent.history
        assert saved.usage == _usage(10, 5, requests=1)

    async def test_a_summary_refused_after_an_answered_turn_keeps_the_answer(self):
        main = ScriptedLLM([usage_response("answer")])
        summarizer = ScriptedLLM([usage_response("summary")])
        checkpointer: InMemoryCheckpointer[ConversationRecord] = InMemoryCheckpointer()
        agent = ConversationAgent(
            name="conv",
            llm=main,
            checkpointer=checkpointer,
            context_strategy=SummarizingStrategy(summarizer, max_turns=1),
            conversation_usage_limits=UsageLimits(request_limit=1),
        )
        agent.add_user_message("an earlier turn")

        assert await agent.chat("Hi") == "answer"

        assert summarizer.vendor_calls == 0
        saved = await checkpointer.load(str(agent.conversation_id))
        assert saved is not None
        assert len(saved.messages) == 3

    async def test_a_summary_counts_toward_the_conversation(self):
        main = ScriptedLLM([usage_response("answer")])
        summarizer = ScriptedLLM([usage_response("summary", input_tokens=30)])
        agent = ConversationAgent(
            name="conv",
            llm=main,
            context_strategy=SummarizingStrategy(summarizer, max_turns=1),
        )
        agent.add_user_message("an earlier turn")

        await agent.chat("Hi")

        assert agent.usage == _usage(40, 10, requests=2)

    @pytest.mark.parametrize("which", ["usage_limits", "conversation_usage_limits"])
    async def test_a_fork_keeps_the_limits(self, which):
        llm = ScriptedLLM([usage_response("never")])
        agent = ConversationAgent(
            name="conv", llm=llm, **{which: UsageLimits(request_limit=0)}
        )

        fork = agent.with_conversation(uuid4())

        assert fork.usage == Usage()
        with pytest.raises(UsageLimitExceeded) as caught:
            await fork.chat("Hi")
        expected_scope = "run" if which == "usage_limits" else "conversation"
        assert caught.value.scope == expected_scope
        assert llm.vendor_calls == 0


class TestConversationSaveFailure:
    @pytest.mark.asyncio
    async def test_a_failed_save_after_a_successful_turn_raises_with_the_answer(
        self, mock_llm
    ):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="Hi back")
        checkpointer = _FailingOnceCheckpointer()
        agent = ConversationAgent(name="conv", llm=mock_llm, checkpointer=checkpointer)

        with pytest.raises(ConversationSaveError) as caught:
            await agent.chat("Hi")

        assert caught.value.answer == "Hi back"
        assert "Hi back" not in str(caught.value.context)
        assert isinstance(caught.value.__cause__, ProviderError)
        assert [m.text for m in agent.history] == ["Hi", "Hi back"]
        assert await checkpointer.load(str(agent.conversation_id)) is None

    @pytest.mark.asyncio
    async def test_the_next_successful_save_persists_the_unsaved_turn(self, mock_llm):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="Hi back")
        checkpointer = _FailingOnceCheckpointer()
        agent = ConversationAgent(name="conv", llm=mock_llm, checkpointer=checkpointer)
        with pytest.raises(ConversationSaveError):
            await agent.chat("Hi")

        await agent.chat("Again")

        saved = await checkpointer.load(str(agent.conversation_id))
        assert saved is not None
        assert [m.text for m in saved.messages] == ["Hi", "Hi back", "Again", "Hi back"]


class TestConversationTurnLock:
    @pytest.mark.asyncio
    async def test_overlapping_chats_both_land_in_history_in_order(self, mock_llm):
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        calls: list[str] = []

        async def gen(**kwargs):
            last = kwargs["prompt"].messages[-1].text
            calls.append(last)
            if last == "first":
                first_started.set()
                await release_first.wait()
            return make_fake_llm_response(content=f"answer to {last}")

        mock_llm.agenerate.side_effect = gen
        checkpointer: InMemoryCheckpointer[ConversationRecord] = InMemoryCheckpointer()
        agent = ConversationAgent(name="conv", llm=mock_llm, checkpointer=checkpointer)

        first = asyncio.create_task(agent.chat("first"))
        await asyncio.wait_for(first_started.wait(), timeout=1)
        second = asyncio.create_task(agent.chat("second"))
        for _ in range(5):
            await asyncio.sleep(0)
        assert calls == ["first"]
        release_first.set()
        answers = await asyncio.gather(first, second)

        assert answers == ["answer to first", "answer to second"]
        expected = ["first", "answer to first", "second", "answer to second"]
        assert [m.text for m in agent.history] == expected
        saved = await checkpointer.load(str(agent.conversation_id))
        assert saved is not None
        assert [m.text for m in saved.messages] == expected


class TestConversationTokenUsage:
    @pytest.mark.asyncio
    async def test_zero_usage_without_aggregator(self, mock_llm):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="Hi back")
        agent = ConversationAgent(name="conv", llm=mock_llm)

        await agent.chat("Hi")

        assert agent.token_usage == TokenUsage.zero()

    @pytest.mark.asyncio
    async def test_records_usage_under_conversation_id(self, mock_llm):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="Hi back")
        aggregator = TokenUsageAggregator()
        agent = ConversationAgent(
            name="conv", llm=mock_llm, token_usage_aggregator=aggregator
        )

        await agent.chat("Hi")

        assert agent.token_usage == TokenUsage(input_tokens=10, output_tokens=5)
        assert aggregator.total_for(str(agent.conversation_id)) == TokenUsage(
            input_tokens=10, output_tokens=5
        )

    @pytest.mark.asyncio
    async def test_accumulates_across_turns(self, mock_llm):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="Hi back")
        agent = ConversationAgent(
            name="conv", llm=mock_llm, token_usage_aggregator=TokenUsageAggregator()
        )

        await agent.chat("Hi")
        await agent.chat("Again")

        assert agent.token_usage == TokenUsage(input_tokens=20, output_tokens=10)

    @pytest.mark.asyncio
    async def test_two_conversations_do_not_share_usage(self, mock_llm):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="Hi back")
        shared = TokenUsageAggregator()
        first = ConversationAgent(
            name="conv", llm=mock_llm, token_usage_aggregator=shared
        )
        second = ConversationAgent(
            name="conv", llm=mock_llm, token_usage_aggregator=shared
        )

        await first.chat("Hi")

        assert first.token_usage == TokenUsage(input_tokens=10, output_tokens=5)
        assert second.token_usage == TokenUsage.zero()


class TestWithConversation:
    def test_fork_shares_configuration_and_starts_empty(self, mock_llm, registry):
        checkpointer = InMemoryCheckpointer()
        strategy = TurnCountStrategy(3)
        generation_config = MagicMock()
        cost_estimator = MagicMock()
        template = ConversationAgent(
            name="conv",
            llm=mock_llm,
            tool_registry=registry,
            system_prompt="be brief",
            model="m",
            generation_config=generation_config,
            max_iterations=4,
            context_strategy=strategy,
            checkpointer=checkpointer,
            cost_estimator=cost_estimator,
        )
        template.add_user_message("old")
        cid = uuid4()

        fork = template.with_conversation(cid)

        assert fork is not template
        assert fork.conversation_id == cid
        assert fork.history == []
        assert fork.name == "conv"
        assert fork._llm is mock_llm
        assert fork.tool_registry is registry
        assert fork.system_prompt == "be brief"
        assert fork._model == "m"
        assert fork._executor.max_iterations == 4
        assert fork._context_strategy is strategy
        assert fork._checkpointer is checkpointer
        assert fork._generation_config is generation_config
        assert fork._cost_estimator is cost_estimator

    @pytest.mark.asyncio
    async def test_fork_has_its_own_usage_aggregator(self, mock_llm):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="Hi back")
        template = ConversationAgent(
            name="conv", llm=mock_llm, token_usage_aggregator=TokenUsageAggregator()
        )
        fork = template.with_conversation(uuid4())

        await fork.chat("Hi")

        assert fork.token_usage == TokenUsage(input_tokens=10, output_tokens=5)
        assert template.token_usage == TokenUsage.zero()

    def test_fork_has_no_aggregator_when_template_has_none(self, mock_llm):
        template = ConversationAgent(name="conv", llm=mock_llm)

        fork = template.with_conversation(uuid4())

        assert fork._usage_aggregator is None
        assert fork.token_usage == TokenUsage.zero()


class TestConversationTracing:
    @pytest.mark.asyncio
    async def test_chat_sets_conversation_id_span_attribute(
        self, mock_llm, recorded_spans
    ):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="Hi back")
        agent = ConversationAgent(name="conv", llm=mock_llm)

        await agent.chat("Hi")

        (span,) = recorded_spans.get_finished_spans()
        assert span.attributes["conversation.id"] == str(agent.conversation_id)


class _HangingTool(Tool):
    name = "hang"
    description = "Never returns"
    input_schema = BaseModel

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def run(self, **kwargs):
        self.started.set()
        await asyncio.Event().wait()


def _tool_call_response(call_id: str = "c1", name: str = "echo"):
    return make_fake_llm_response(
        content="",
        tool_calls=[{"id": call_id, "name": name, "args": {"text": "hello"}}],
    )


def _roles(messages) -> list[str]:
    return [str(m.role) for m in messages]


class TestConversationFailedTurn:
    @pytest.mark.asyncio
    async def test_an_llm_error_keeps_the_completed_tool_round(self, registry):
        llm = ScriptedLLM([_tool_call_response(), RuntimeError("boom")])
        checkpointer = InMemoryCheckpointer()
        agent = ConversationAgent(
            name="conv",
            llm=llm,
            tool_registry=registry,
            checkpointer=checkpointer,
            token_usage_aggregator=TokenUsageAggregator(),
        )

        with pytest.raises(AgentThinkError):
            await agent.chat("Say hello")

        expected = ["user", "assistant", "tool"]
        assert _roles(agent.history) == expected
        saved = await checkpointer.load(str(agent.conversation_id))
        assert _roles(saved.messages) == expected
        assert saved.usage == _usage(10, 5, requests=1).model_copy(
            update={"tool_calls": 1}
        )

        llm.script(usage_response("fine"))
        await agent.chat("Again")

        assert _roles(llm.prompts[-1].messages) == ["user", "assistant", "tool", "user"]

    @pytest.mark.asyncio
    async def test_max_iterations_keeps_the_tool_rounds(self, mock_llm, registry):
        mock_llm.agenerate.side_effect = lambda **kw: _tool_call_response()
        checkpointer = InMemoryCheckpointer()
        agent = ConversationAgent(
            name="conv",
            llm=mock_llm,
            tool_registry=registry,
            max_iterations=1,
            checkpointer=checkpointer,
        )

        with pytest.raises(AgentMaxIterations):
            await agent.chat("Loop")

        expected = ["user", "assistant", "tool"]
        assert _roles(agent.history) == expected
        saved = await checkpointer.load(str(agent.conversation_id))
        assert _roles(saved.messages) == expected

    @pytest.mark.asyncio
    async def test_a_cancelled_act_leaves_no_tool_call_without_results(self, mock_llm):
        hanging = _HangingTool()
        registry = ToolRegistry()
        registry.register(hanging)
        mock_llm.agenerate.side_effect = lambda **kw: _tool_call_response(name="hang")
        checkpointer = InMemoryCheckpointer()
        agent = ConversationAgent(
            name="conv",
            llm=mock_llm,
            tool_registry=registry,
            checkpointer=checkpointer,
        )

        task = asyncio.create_task(agent.chat("Wait"))
        await asyncio.wait_for(hanging.started.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert _roles(agent.history) == ["user"]
        assert await checkpointer.load(str(agent.conversation_id)) is None

    @pytest.mark.asyncio
    async def test_a_failing_save_does_not_replace_the_original_error(
        self, mock_llm, caplog
    ):
        mock_llm.agenerate.side_effect = RuntimeError("boom")
        checkpointer = MagicMock()
        checkpointer.save = AsyncMock(side_effect=OSError("disk full"))
        agent = ConversationAgent(name="conv", llm=mock_llm, checkpointer=checkpointer)

        with caplog.at_level(logging.ERROR), pytest.raises(AgentThinkError):
            await agent.chat("Hi")

        checkpointer.save.assert_awaited_once()
        failures = [
            r for r in caplog.records if "Could not save the history" in r.getMessage()
        ]
        assert len(failures) == 1
        assert failures[0].exc_info is not None
        assert isinstance(failures[0].exc_info[1], OSError)
