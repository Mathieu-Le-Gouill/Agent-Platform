"""Tool approval in the executor: a gated tool call pauses the run before it
runs, raising `ToolApprovalRequired` with the Pending Tool Calls."""

import pytest

from agent_platform.agents import AgentError, ToolApprovalRequired
from agent_platform.agents.agent import Agent
from agent_platform.agents.executor import AgentExecutor
from agent_platform.agents.tools.registry import ToolRegistry
from agent_platform.core.schemas.message import (
    AssistantMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from agent_platform.core.usage import UsageLimits
from tests.helpers.agents import RecordingTool, invoke_agent_span
from tests.helpers.llm import FakeLLMProvider, usage_response


def _large_payment(call: ToolCall) -> bool:
    return call.arguments.get("amount", 0) > 100


def _executor(
    llm: FakeLLMProvider,
    *tools: tuple[RecordingTool, object],
    usage_limits: UsageLimits | None = None,
) -> AgentExecutor:
    registry = ToolRegistry()
    for tool, gate in tools:
        registry.register(tool, requires_approval=gate)
    return AgentExecutor(
        Agent(name="payer", llm=llm, tool_registry=registry),
        usage_limits=usage_limits,
    )


def _calls(*calls: tuple[str, str, dict]):
    return usage_response(tool_calls=list(calls))


async def _drain(ex: AgentExecutor, user_input: str) -> list:
    events = []
    async for event in ex.run_streaming(user_input):
        events.append(event)
    return events


class TestPause:
    async def test_a_gated_call_pauses_before_it_runs(self):
        pay = RecordingTool()
        llm = FakeLLMProvider([_calls(("p1", "pay", {"amount": 5}))])
        ex = _executor(llm, (pay, True))

        with pytest.raises(ToolApprovalRequired) as caught:
            await ex.run_with_messages([UserMessage(content="pay 5")])

        error = caught.value
        assert isinstance(error, AgentError)
        assert error.code == "agent_tool_approval_required"
        assert pay.runs == []
        assert [(c.id, c.name, c.arguments) for c in error.pending] == [
            ("p1", "pay", {"amount": 5})
        ]
        last = error.messages[-1]
        assert isinstance(last, AssistantMessage)
        assert [c.id for c in last.tool_calls] == ["p1"]
        assert len(llm.calls) == 1

    async def test_run_in_place_leaves_the_unanswered_request_last(self):
        llm = FakeLLMProvider([_calls(("p1", "pay", {"amount": 5}))])
        ex = _executor(llm, (RecordingTool(), True))
        messages = [UserMessage(content="pay 5")]

        with pytest.raises(ToolApprovalRequired) as caught:
            await ex.run_in_place(messages)

        assert messages == caught.value.messages
        assert isinstance(messages[-1], AssistantMessage)

    async def test_an_ungated_tool_runs_as_before(self):
        pay = RecordingTool()
        llm = FakeLLMProvider(
            [_calls(("p1", "pay", {"amount": 5})), usage_response("paid")]
        )
        ex = _executor(llm, (pay, False))

        assert await ex.run("pay 5") == "paid"
        assert len(pay.runs) == 1


class TestApprovalRule:
    async def test_a_rule_gates_only_the_calls_it_selects(self):
        pay = RecordingTool()
        llm = FakeLLMProvider(
            [_calls(("small", "pay", {"amount": 50})), usage_response("paid")]
        )
        ex = _executor(llm, (pay, _large_payment))

        assert await ex.run("pay 50") == "paid"
        assert [args for args, _ in pay.runs] == [{"amount": 50}]

    async def test_a_rule_pauses_the_calls_it_selects(self):
        pay = RecordingTool()
        llm = FakeLLMProvider([_calls(("large", "pay", {"amount": 500}))])
        ex = _executor(llm, (pay, _large_payment))

        with pytest.raises(ToolApprovalRequired) as caught:
            await ex.run("pay 500")

        assert [c.id for c in caught.value.pending] == ["large"]
        assert pay.runs == []

    async def test_a_failing_rule_runs_no_call_of_the_reply(self):
        def broken(call: ToolCall) -> bool:
            raise RuntimeError("rule bug")

        lookup, pay = RecordingTool("lookup"), RecordingTool()
        llm = FakeLLMProvider(
            [_calls(("l1", "lookup", {"amount": 1}), ("p1", "pay", {"amount": 5}))]
        )
        ex = _executor(llm, (lookup, False), (pay, broken))

        with pytest.raises(RuntimeError, match="rule bug"):
            await ex.run("go")

        assert lookup.runs == []
        assert pay.runs == []


class TestMixedBatch:
    async def test_ungated_calls_run_in_order_before_the_pause(self):
        lookup, pay = RecordingTool("lookup"), RecordingTool()
        llm = FakeLLMProvider(
            [
                _calls(
                    ("l1", "lookup", {"amount": 1}),
                    ("p1", "pay", {"amount": 5}),
                    ("l2", "lookup", {"amount": 2}),
                )
            ]
        )
        ex = _executor(llm, (lookup, False), (pay, True))

        with pytest.raises(ToolApprovalRequired) as caught:
            await ex.run("go")

        assert [args for args, _ in lookup.runs] == [{"amount": 1}, {"amount": 2}]
        assert pay.runs == []
        assert [c.id for c in caught.value.pending] == ["p1"]
        tail = caught.value.messages[-3:]
        assert isinstance(tail[0], AssistantMessage)
        assert [m.result.tool_call_id for m in tail[1:]] == ["l1", "l2"]
        assert all(isinstance(m, ToolMessage) for m in tail[1:])

    async def test_only_the_calls_that_run_count_against_the_tool_call_limit(self):
        lookup, pay = RecordingTool("lookup"), RecordingTool()
        llm = FakeLLMProvider(
            [_calls(("l1", "lookup", {"amount": 1}), ("p1", "pay", {"amount": 5}))]
        )
        ex = _executor(
            llm,
            (lookup, False),
            (pay, True),
            usage_limits=UsageLimits(tool_calls_limit=1),
        )

        with pytest.raises(ToolApprovalRequired):
            await ex.run("go")

        assert len(lookup.runs) == 1


class TestNeverGated:
    async def test_a_call_to_an_unknown_tool_fails_as_before(self):
        llm = FakeLLMProvider(
            [_calls(("g1", "ghost", {})), usage_response("no such tool")]
        )
        ex = _executor(llm, (RecordingTool(), True))

        result, messages = await ex.run_with_messages([UserMessage(content="go")])

        assert result == "no such tool"
        failed = next(m for m in messages if isinstance(m, ToolMessage))
        assert failed.result.is_error

    async def test_a_call_with_invalid_arguments_goes_to_the_corrective_retry(self):
        pay = RecordingTool()
        llm = FakeLLMProvider(
            [
                _calls(("bad", "pay", {"amount": "lots"})),
                _calls(("good", "pay", {"amount": 5})),
            ]
        )
        ex = _executor(llm, (pay, True))

        with pytest.raises(ToolApprovalRequired) as caught:
            await ex.run("pay")

        assert [c.id for c in caught.value.pending] == ["good"]
        assert pay.runs == []
        assert len(llm.calls) == 2


class TestPauseObservability:
    async def test_the_pause_is_the_runs_exit_reason(self, recorded_spans):
        lookup, pay = RecordingTool("lookup"), RecordingTool()
        llm = FakeLLMProvider(
            [_calls(("l1", "lookup", {"amount": 1}), ("p1", "pay", {"amount": 5}))]
        )
        ex = _executor(llm, (lookup, False), (pay, True))

        with pytest.raises(ToolApprovalRequired):
            await ex.run("go")

        span = invoke_agent_span(recorded_spans)
        assert span.attributes["agent.exit_reason"] == "approval_required"
        assert span.attributes["agent.tool_calls_requested"] == 2
        assert span.attributes["agent.tool_calls_executed"] == 1


class TestStreamingPause:
    async def test_events_of_the_kept_attempt_come_before_the_pause(self):
        lookup, pay = RecordingTool("lookup"), RecordingTool()
        llm = FakeLLMProvider(
            [_calls(("l1", "lookup", {"amount": 1}), ("p1", "pay", {"amount": 5}))]
        )
        ex = _executor(llm, (lookup, False), (pay, True))
        events: list = []

        with pytest.raises(ToolApprovalRequired) as caught:
            async for event in ex.run_streaming("go"):
                events.append(event)

        assert [e.tool_call_id for e in events if not isinstance(e, str)] == ["l1"]
        assert len(lookup.runs) == 1
        assert pay.runs == []
        assert [c.id for c in caught.value.pending] == ["p1"]

    async def test_a_streamed_gated_call_pauses_before_it_runs(self):
        pay = RecordingTool()
        llm = FakeLLMProvider([_calls(("p1", "pay", {"amount": 5}))])
        ex = _executor(llm, (pay, True))

        with pytest.raises(ToolApprovalRequired):
            await _drain(ex, "pay 5")

        assert pay.runs == []
