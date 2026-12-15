"""Tool approval in a conversation: a paused turn is saved, finished later by
`continue_turn` (in this process or after `resume`), or denied when the user
sends a new message instead."""

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_platform.agents import (
    InvalidApprovalDecisions,
    ToolApprovalRequired,
)
from agent_platform.agents.context import TurnCountStrategy
from agent_platform.agents.conversation import ConversationAgent
from agent_platform.agents.errors import AgentThinkError
from agent_platform.agents.tools import Approve, Deny
from agent_platform.agents.tools.registry import ToolRegistry
from agent_platform.core.errors import ProviderError
from agent_platform.core.persistence import InMemoryCheckpointer
from agent_platform.core.schemas.conversation_record import ConversationRecord
from agent_platform.core.schemas.message import (
    AssistantMessage,
    Message,
    ToolMessage,
    UserMessage,
)
from agent_platform.core.usage import UsageLimitExceeded, UsageLimits
from tests.helpers.agents import RecordingTool
from tests.helpers.llm import FakeLLMProvider, usage_response


def _calls(*calls: tuple[str, str, dict]):
    return usage_response(tool_calls=list(calls))


_PAY = _calls(("p1", "pay", {"amount": 5}))
_LOOKUP_AND_PAY = _calls(("l1", "lookup", {"amount": 1}), ("p1", "pay", {"amount": 5}))


def _registry(pay: RecordingTool, lookup: RecordingTool | None = None) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(pay, requires_approval=True)
    if lookup is not None:
        registry.register(lookup)
    return registry


def _agent(
    llm: FakeLLMProvider,
    registry: ToolRegistry,
    checkpointer=None,
    **kwargs,
) -> ConversationAgent:
    return ConversationAgent(
        name="payer",
        llm=llm,
        tool_registry=registry,
        checkpointer=checkpointer,
        **kwargs,
    )


async def _paused(agent: ConversationAgent, user_input: str = "pay 5") -> None:
    with pytest.raises(ToolApprovalRequired):
        await agent.chat(user_input)


def _kinds(messages: list[Message]) -> list[str]:
    return [type(m).__name__ for m in messages]


def _tool_result(messages: list[Message], call_id: str) -> ToolMessage:
    return next(
        m
        for m in messages
        if isinstance(m, ToolMessage) and m.result.tool_call_id == call_id
    )


class TestPausedTurn:
    async def test_the_saved_record_ends_on_the_unanswered_request(self):
        pay, lookup = RecordingTool(), RecordingTool("lookup")
        checkpointer: InMemoryCheckpointer[ConversationRecord] = InMemoryCheckpointer()
        agent = _agent(
            FakeLLMProvider([_LOOKUP_AND_PAY]), _registry(pay, lookup), checkpointer
        )

        with pytest.raises(ToolApprovalRequired) as caught:
            await agent.chat("go")

        saved = await checkpointer.load(str(agent.conversation_id))
        assert saved is not None
        expected = ["UserMessage", "AssistantMessage", "ToolMessage"]
        assert _kinds(saved.messages) == expected
        assert saved.messages == agent.history == caught.value.messages
        assert len(lookup.runs) == 1
        assert pay.runs == []

    async def test_a_paused_history_is_not_trimmed(self):
        llm = FakeLLMProvider([usage_response("hello"), _PAY])
        agent = _agent(
            llm, _registry(RecordingTool()), context_strategy=TurnCountStrategy(1)
        )
        await agent.chat("hi")

        await _paused(agent)

        assert [m.text for m in agent.history if isinstance(m, UserMessage)] == [
            "hi",
            "pay 5",
        ]

    async def test_a_failed_save_keeps_the_pause_as_the_raised_error(self, caplog):
        checkpointer = MagicMock()
        checkpointer.save = AsyncMock(side_effect=OSError("disk full"))
        agent = _agent(
            FakeLLMProvider([_PAY]), _registry(RecordingTool()), checkpointer
        )

        with caplog.at_level(logging.ERROR):
            await _paused(agent)

        assert any(
            "Could not save the history" in r.getMessage() for r in caplog.records
        )
        assert isinstance(agent.history[-1], AssistantMessage)


class TestContinueTurn:
    async def test_it_completes_the_turn_and_saves_it(self):
        pay = RecordingTool()
        checkpointer: InMemoryCheckpointer[ConversationRecord] = InMemoryCheckpointer()
        llm = FakeLLMProvider([_PAY, usage_response("paid")])
        agent = _agent(llm, _registry(pay), checkpointer)
        await _paused(agent)

        assert await agent.continue_turn({"p1": Approve()}) == "paid"

        assert pay.runs == [({"amount": 5}, "p1")]
        saved = await checkpointer.load(str(agent.conversation_id))
        assert saved is not None
        assert saved.messages == agent.history
        assert agent.history[-1].text == "paid"

    async def test_a_denial_reaches_the_model(self):
        pay = RecordingTool()
        llm = FakeLLMProvider([_PAY, usage_response("not paid")])
        agent = _agent(llm, _registry(pay))
        await _paused(agent)

        assert await agent.continue_turn({"p1": Deny(reason="no")}) == "not paid"

        assert pay.runs == []
        assert "denied: no" in _tool_result(agent.history, "p1").result.content

    async def test_the_completed_turn_is_trimmed(self):
        llm = FakeLLMProvider([usage_response("hello"), _PAY, usage_response("paid")])
        agent = _agent(
            llm, _registry(RecordingTool()), context_strategy=TurnCountStrategy(1)
        )
        await agent.chat("hi")
        await _paused(agent)

        await agent.continue_turn({"p1": Approve()})

        assert agent.history[0].text == "pay 5"

    async def test_it_pauses_again_on_a_new_gated_call(self):
        checkpointer: InMemoryCheckpointer[ConversationRecord] = InMemoryCheckpointer()
        llm = FakeLLMProvider([_PAY, _calls(("p2", "pay", {"amount": 7}))])
        agent = _agent(llm, _registry(RecordingTool()), checkpointer)
        await _paused(agent)

        with pytest.raises(ToolApprovalRequired) as caught:
            await agent.continue_turn({"p1": Approve()})

        assert [c.id for c in caught.value.pending] == ["p2"]
        saved = await checkpointer.load(str(agent.conversation_id))
        assert saved is not None
        assert saved.messages == agent.history == caught.value.messages

    async def test_with_nothing_pending_it_raises(self):
        llm = FakeLLMProvider([usage_response("hello")])
        agent = _agent(llm, _registry(RecordingTool()))
        await agent.chat("hi")
        before = agent.history

        with pytest.raises(InvalidApprovalDecisions):
            await agent.continue_turn({"p1": Approve()})

        assert agent.history == before
        assert len(llm.calls) == 1

    async def test_bad_decisions_leave_the_turn_paused(self):
        llm = FakeLLMProvider([_PAY, usage_response("paid")])
        agent = _agent(llm, _registry(RecordingTool()))
        await _paused(agent)
        paused = agent.history

        with pytest.raises(InvalidApprovalDecisions):
            await agent.continue_turn({"zz": Approve()})

        assert agent.history == paused
        assert await agent.continue_turn({"p1": Approve()}) == "paid"

    async def test_a_failure_before_any_call_runs_leaves_the_turn_paused(self):
        pay = RecordingTool()
        llm = FakeLLMProvider([_PAY])
        agent = _agent(
            llm, _registry(pay), usage_limits=UsageLimits(tool_calls_limit=0)
        )
        await _paused(agent)
        paused = agent.history

        with pytest.raises(UsageLimitExceeded):
            await agent.continue_turn({"p1": Approve()})

        assert agent.history == paused
        assert pay.runs == []

    async def test_a_failure_after_the_calls_ran_keeps_their_results(self):
        pay = RecordingTool()
        llm = FakeLLMProvider([_PAY, ProviderError("boom")])
        agent = _agent(llm, _registry(pay))
        await _paused(agent)

        with pytest.raises(AgentThinkError):
            await agent.continue_turn({"p1": Approve()})

        assert isinstance(agent.history[-1], ToolMessage)
        assert len(pay.runs) == 1


class TestResumePausedConversation:
    async def test_a_fresh_agent_finishes_the_saved_turn(self):
        pay = RecordingTool()
        checkpointer: InMemoryCheckpointer[ConversationRecord] = InMemoryCheckpointer()
        first = _agent(FakeLLMProvider([_PAY]), _registry(pay), checkpointer)
        await _paused(first)

        resumed = await ConversationAgent.resume(
            conversation_id=first.conversation_id,
            checkpointer=checkpointer,
            name="payer",
            llm=FakeLLMProvider([usage_response("paid")]),
            tool_registry=_registry(pay),
        )

        assert resumed.history == first.history
        assert await resumed.continue_turn({"p1": Approve()}) == "paid"
        assert pay.runs == [({"amount": 5}, "p1")]


class TestNewMessageWhilePending:
    async def test_the_pending_calls_are_denied_and_the_message_answered(self):
        pay, lookup = RecordingTool(), RecordingTool("lookup")
        llm = FakeLLMProvider([_LOOKUP_AND_PAY, usage_response("ok, not paying")])
        agent = _agent(llm, _registry(pay, lookup))
        await _paused(agent, "go")

        assert await agent.chat("never mind") == "ok, not paying"

        assert pay.runs == []
        assert _kinds(agent.history) == [
            "UserMessage",
            "AssistantMessage",
            "ToolMessage",
            "ToolMessage",
            "UserMessage",
            "AssistantMessage",
        ]
        refusal = _tool_result(agent.history, "p1").result
        assert refusal.is_error
        assert "new message" in refusal.content
        assert llm.calls[1].prompt.messages[-1].text == "never mind"


class TestTurnLock:
    async def test_a_chat_waits_for_a_running_continue_turn(self):
        model_started = asyncio.Event()
        release = asyncio.Event()

        async def slow_answer(call):
            model_started.set()
            await release.wait()
            return usage_response("paid")

        llm = FakeLLMProvider([_PAY, slow_answer, usage_response("you're welcome")])
        agent = _agent(llm, _registry(RecordingTool()))
        await _paused(agent)

        resumed = asyncio.create_task(agent.continue_turn({"p1": Approve()}))
        await asyncio.wait_for(model_started.wait(), timeout=1)
        chatted = asyncio.create_task(agent.chat("thanks"))
        for _ in range(5):
            await asyncio.sleep(0)
        assert len(llm.calls) == 2
        release.set()

        assert await asyncio.gather(resumed, chatted) == ["paid", "you're welcome"]
        assert not _tool_result(agent.history, "p1").result.is_error
        assert [m.text for m in agent.history[-3:]] == [
            "paid",
            "thanks",
            "you're welcome",
        ]
