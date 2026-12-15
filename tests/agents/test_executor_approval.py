"""Tool approval in the executor: a gated tool call pauses the run before it
runs, raising `ToolApprovalRequired` with the Pending Tool Calls, and the
host resumes it with an Approve or Deny decision per call."""

import pytest

from agent_platform.agents import (
    AgentError,
    InvalidApprovalDecisions,
    ToolApprovalRequired,
)
from agent_platform.agents.agent import Agent
from agent_platform.agents.executor import AgentExecutor
from agent_platform.agents.tools import Approve, Deny
from agent_platform.agents.tools.base import ToolStreamChunk
from agent_platform.agents.tools.registry import ToolRegistry, is_tool_validation_error
from agent_platform.core.schemas.message import (
    AssistantMessage,
    Message,
    ToolCall,
    ToolMessage,
    ToolResult,
    UserMessage,
)
from agent_platform.core.usage import UsageLimitExceeded, UsageLimits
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


async def _paused(ex: AgentExecutor, user_input: str) -> list[Message]:
    with pytest.raises(ToolApprovalRequired) as caught:
        await ex.run_with_messages([UserMessage(content=user_input)])
    return caught.value.messages


def _result_for(messages: list[Message], call_id: str) -> ToolMessage:
    return next(
        m
        for m in messages
        if isinstance(m, ToolMessage) and m.result.tool_call_id == call_id
    )


class TestResume:
    async def test_an_approved_call_runs_once_under_its_id(self):
        pay = RecordingTool()
        llm = FakeLLMProvider(
            [_calls(("p1", "pay", {"amount": 5})), usage_response("paid")]
        )
        ex = _executor(llm, (pay, True))
        history = await _paused(ex, "pay 5")

        result, messages = await ex.run_with_messages(
            history, decisions={"p1": Approve()}
        )

        assert result == "paid"
        assert pay.runs == [({"amount": 5}, "p1")]
        assert not _result_for(messages, "p1").result.is_error

    async def test_a_denied_call_reaches_the_model_as_a_refusal(self):
        pay = RecordingTool()
        llm = FakeLLMProvider(
            [_calls(("p1", "pay", {"amount": 5})), usage_response("not paid")]
        )
        ex = _executor(llm, (pay, True))
        history = await _paused(ex, "pay 5")

        result, messages = await ex.run_with_messages(
            history, decisions={"p1": Deny(reason="over budget")}
        )

        assert result == "not paid"
        assert pay.runs == []
        refusal = _result_for(messages, "p1")
        assert refusal.result.is_error
        assert "denied" in refusal.result.content
        assert "over budget" in refusal.result.content
        assert not is_tool_validation_error(refusal)
        assert len(llm.calls) == 2

    async def test_a_denial_without_reason_still_names_the_denial(self):
        llm = FakeLLMProvider(
            [_calls(("p1", "pay", {"amount": 5})), usage_response("ok")]
        )
        ex = _executor(llm, (RecordingTool(), True))
        history = await _paused(ex, "pay 5")

        _, messages = await ex.run_with_messages(history, decisions={"p1": Deny()})

        assert "denied" in _result_for(messages, "p1").result.content

    async def test_mixed_decisions_keep_the_call_order(self):
        pay = RecordingTool()
        llm = FakeLLMProvider(
            [
                _calls(
                    ("l1", "lookup", {"amount": 1}),
                    ("p1", "pay", {"amount": 5}),
                    ("p2", "pay", {"amount": 6}),
                ),
                usage_response("half paid"),
            ]
        )
        ex = _executor(llm, (RecordingTool("lookup"), False), (pay, True))
        history = await _paused(ex, "go")

        _, messages = await ex.run_with_messages(
            history, decisions={"p2": Approve(), "p1": Deny()}
        )

        assert [args for args, _ in pay.runs] == [{"amount": 6}]
        ids = [m.result.tool_call_id for m in messages if isinstance(m, ToolMessage)]
        assert ids == ["l1", "p1", "p2"]

    async def test_run_in_place_appends_the_decided_results(self):
        llm = FakeLLMProvider(
            [_calls(("p1", "pay", {"amount": 5})), usage_response("paid")]
        )
        ex = _executor(llm, (RecordingTool(), True))
        messages = await _paused(ex, "pay 5")

        assert await ex.run_in_place(messages, decisions={"p1": Approve()}) == "paid"
        assert isinstance(messages[-1], AssistantMessage)
        assert _result_for(messages, "p1").result.tool_call_id == "p1"

    async def test_an_approved_call_that_asks_again_pauses_again(self):
        pay = RecordingTool()
        llm = FakeLLMProvider(
            [_calls(("p1", "pay", {"amount": 5})), _calls(("p2", "pay", {"amount": 7}))]
        )
        ex = _executor(llm, (pay, True))
        history = await _paused(ex, "pay twice")

        with pytest.raises(ToolApprovalRequired) as caught:
            await ex.run_with_messages(history, decisions={"p1": Approve()})

        assert [c.id for c in caught.value.pending] == ["p2"]
        assert len(pay.runs) == 1


class TestInvalidDecisions:
    @pytest.mark.parametrize(
        "decisions",
        [
            {"p1": Approve(), "p9": Approve()},
            {},
            {"p9": Deny()},
        ],
        ids=["extra id", "missing id", "wrong id"],
    )
    async def test_decisions_must_match_the_pending_calls(self, decisions):
        pay = RecordingTool()
        llm = FakeLLMProvider([_calls(("p1", "pay", {"amount": 5}))])
        ex = _executor(llm, (pay, True))
        history = await _paused(ex, "pay 5")

        with pytest.raises(InvalidApprovalDecisions) as caught:
            await ex.run_with_messages(history, decisions=decisions)

        assert isinstance(caught.value, AgentError)
        assert caught.value.code == "agent_invalid_approval_decisions"
        assert pay.runs == []
        assert len(llm.calls) == 1

    @pytest.mark.parametrize(
        "history",
        [
            [],
            [UserMessage(content="hi")],
            [
                AssistantMessage(
                    tool_calls=[ToolCall(id="p1", name="pay", arguments={})]
                ),
                ToolMessage(
                    result=ToolResult(tool_call_id="p1", name="pay", content="done")
                ),
            ],
        ],
        ids=["empty", "user message last", "every call answered"],
    )
    async def test_decisions_with_nothing_pending_are_refused(self, history):
        llm = FakeLLMProvider([])
        pay = RecordingTool()
        ex = _executor(llm, (pay, True))

        with pytest.raises(InvalidApprovalDecisions):
            await ex.run_with_messages(history, decisions={"p1": Approve()})

        assert llm.calls == []
        assert pay.runs == []

    async def test_pending_calls_without_decisions_are_refused(self):
        pay = RecordingTool()
        llm = FakeLLMProvider([_calls(("p1", "pay", {"amount": 5}))])
        ex = _executor(llm, (pay, True))
        history = await _paused(ex, "pay 5")

        with pytest.raises(InvalidApprovalDecisions):
            await ex.run_with_messages(history)

        assert pay.runs == []
        assert len(llm.calls) == 1

    async def test_run_in_place_leaves_the_history_untouched(self):
        llm = FakeLLMProvider([_calls(("p1", "pay", {"amount": 5}))])
        ex = _executor(llm, (RecordingTool(), True))
        messages = await _paused(ex, "pay 5")
        before = list(messages)

        with pytest.raises(InvalidApprovalDecisions):
            await ex.run_in_place(messages, decisions={})

        assert messages == before


class TestResumeAccounting:
    async def test_a_resumed_run_is_a_new_agent_run(self, recorded_spans):
        llm = FakeLLMProvider(
            [_calls(("p1", "pay", {"amount": 5})), usage_response("paid")]
        )
        ex = _executor(llm, (RecordingTool(), True))
        history = await _paused(ex, "pay 5")

        await ex.run_with_messages(history, decisions={"p1": Approve()})

        runs = [
            s for s in recorded_spans.get_finished_spans() if s.name == "invoke_agent"
        ]
        assert [s.attributes["agent.exit_reason"] for s in runs] == [
            "approval_required",
            "stop",
        ]
        assert runs[1].attributes["agent.tool_calls_executed"] == 1

    async def test_a_denied_call_is_traced_as_a_failed_tool_call(self, recorded_spans):
        llm = FakeLLMProvider(
            [_calls(("p1", "pay", {"amount": 5})), usage_response("ok")]
        )
        ex = _executor(llm, (RecordingTool(), True))
        history = await _paused(ex, "pay 5")

        await ex.run_with_messages(history, decisions={"p1": Deny()})

        (span,) = [
            s for s in recorded_spans.get_finished_spans() if s.name == "execute_tool"
        ]
        assert span.attributes["tool.call.id"] == "p1"
        assert span.attributes["tool.result.is_error"] is True

    async def test_an_approved_call_counts_against_the_resumed_runs_limit(self):
        pay = RecordingTool()
        llm = FakeLLMProvider([_calls(("p1", "pay", {"amount": 5}))])
        ex = _executor(llm, (pay, True), usage_limits=UsageLimits(tool_calls_limit=0))
        history = await _paused(ex, "pay 5")

        with pytest.raises(UsageLimitExceeded):
            await ex.run_with_messages(history, decisions={"p1": Approve()})

        assert pay.runs == []

    async def test_max_iterations_restart_on_each_resume(self):
        # Accepted cost: the run-scope budget starts again after a pause.
        pay = RecordingTool()
        llm = FakeLLMProvider(
            [_calls(("p1", "pay", {"amount": 5})), _calls(("p2", "pay", {"amount": 6}))]
        )
        registry = ToolRegistry()
        registry.register(pay, requires_approval=True)
        ex = AgentExecutor(
            Agent(name="payer", llm=llm, tool_registry=registry), max_iterations=1
        )
        history = await _paused(ex, "pay")

        with pytest.raises(ToolApprovalRequired):
            await ex.run_with_messages(history, decisions={"p1": Approve()})

        assert len(llm.calls) == 2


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


async def _resumed(ex: AgentExecutor, messages: list[Message], decisions: dict) -> list:
    events = []
    async for event in ex.resume_streaming(messages, decisions=decisions):
        events.append(event)
    return events


def _tool_chunks(events: list) -> list[ToolStreamChunk]:
    return [e for e in events if isinstance(e, ToolStreamChunk)]


class TestStreamingResume:
    async def test_an_approved_call_streams_its_result_then_the_answer(self):
        pay = RecordingTool()
        llm = FakeLLMProvider(
            [_calls(("p1", "pay", {"amount": 5})), usage_response("paid")]
        )
        ex = _executor(llm, (pay, True))
        messages = await _paused(ex, "pay 5")

        events = await _resumed(ex, messages, {"p1": Approve()})

        (chunk,) = _tool_chunks(events)
        assert (chunk.tool_call_id, chunk.is_final, chunk.is_error) == (
            "p1",
            True,
            False,
        )
        assert "".join(e for e in events if isinstance(e, str)) == "paid"
        assert events.index(chunk) == 0
        assert pay.runs == [({"amount": 5}, "p1")]

    async def test_the_history_is_completed_in_place(self):
        llm = FakeLLMProvider(
            [_calls(("p1", "pay", {"amount": 5})), usage_response("paid")]
        )
        ex = _executor(llm, (RecordingTool(), True))
        messages = await _paused(ex, "pay 5")

        await _resumed(ex, messages, {"p1": Approve()})

        assert _result_for(messages, "p1").result.content == "done"
        assert isinstance(messages[-1], AssistantMessage)
        assert messages[-1].text == "paid"

    async def test_a_denied_call_streams_its_refusal(self):
        pay = RecordingTool()
        llm = FakeLLMProvider(
            [_calls(("p1", "pay", {"amount": 5})), usage_response("not paid")]
        )
        ex = _executor(llm, (pay, True))
        messages = await _paused(ex, "pay 5")

        events = await _resumed(ex, messages, {"p1": Deny(reason="over budget")})

        (chunk,) = _tool_chunks(events)
        assert chunk.is_final and chunk.is_error
        assert "denied: over budget" in chunk.delta
        assert pay.runs == []
        assert _result_for(messages, "p1").result.is_error

    async def test_mixed_decisions_stream_in_the_call_order(self):
        pay = RecordingTool()
        llm = FakeLLMProvider(
            [
                _calls(("p1", "pay", {"amount": 5}), ("p2", "pay", {"amount": 6})),
                usage_response("half paid"),
            ]
        )
        ex = _executor(llm, (pay, True))
        messages = await _paused(ex, "go")

        events = await _resumed(ex, messages, {"p2": Approve(), "p1": Deny()})

        assert [c.tool_call_id for c in _tool_chunks(events)] == ["p1", "p2"]
        assert [args for args, _ in pay.runs] == [{"amount": 6}]
        ids = [m.result.tool_call_id for m in messages if isinstance(m, ToolMessage)]
        assert ids == ["p1", "p2"]

    async def test_an_approved_call_that_asks_again_pauses_again(self):
        pay = RecordingTool()
        llm = FakeLLMProvider(
            [_calls(("p1", "pay", {"amount": 5})), _calls(("p2", "pay", {"amount": 7}))]
        )
        ex = _executor(llm, (pay, True))
        messages = await _paused(ex, "pay twice")

        with pytest.raises(ToolApprovalRequired) as caught:
            await _resumed(ex, messages, {"p1": Approve()})

        assert [c.id for c in caught.value.pending] == ["p2"]
        assert len(pay.runs) == 1

    @pytest.mark.parametrize(
        "decisions", [{}, {"p1": Approve(), "zz": Deny()}], ids=["missing", "extra"]
    )
    async def test_bad_decisions_raise_before_the_first_event(self, decisions):
        pay = RecordingTool()
        llm = FakeLLMProvider([_calls(("p1", "pay", {"amount": 5}))])
        ex = _executor(llm, (pay, True))
        messages = await _paused(ex, "pay 5")
        before = list(messages)
        stream = ex.resume_streaming(messages, decisions=decisions)

        with pytest.raises(InvalidApprovalDecisions):
            await anext(stream)

        assert messages == before
        assert pay.runs == []
        assert len(llm.calls) == 1

    async def test_an_approved_call_counts_against_the_resumed_runs_limit(self):
        pay = RecordingTool()
        llm = FakeLLMProvider([_calls(("p1", "pay", {"amount": 5}))])
        ex = _executor(llm, (pay, True), usage_limits=UsageLimits(tool_calls_limit=0))
        messages = await _paused(ex, "pay 5")

        with pytest.raises(UsageLimitExceeded):
            await _resumed(ex, messages, {"p1": Approve()})

        assert pay.runs == []

    async def test_a_streamed_resume_is_a_new_agent_run(self, recorded_spans):
        llm = FakeLLMProvider(
            [
                _calls(("p1", "pay", {"amount": 5}), ("p2", "pay", {"amount": 6})),
                usage_response("half paid"),
            ]
        )
        ex = _executor(llm, (RecordingTool(), True))
        messages = await _paused(ex, "go")

        await _resumed(ex, messages, {"p1": Approve(), "p2": Deny()})

        spans = recorded_spans.get_finished_spans()
        runs = [s for s in spans if s.name == "invoke_agent"]
        assert [s.attributes["agent.exit_reason"] for s in runs] == [
            "approval_required",
            "stop",
        ]
        assert runs[1].attributes["agent.tool_calls_executed"] == 1
        tools = [s for s in spans if s.name == "execute_tool"]
        assert {
            s.attributes["tool.call.id"]: s.attributes["tool.result.is_error"]
            for s in tools
        } == {"p1": False, "p2": True}
