import pytest
from pydantic import BaseModel

from agent_platform.agents.agent import Agent
from agent_platform.agents.errors import (
    AgentMaxIterations,
    AgentRecoveryExhausted,
    AgentThinkError,
)
from agent_platform.agents.executor import AgentExecutor
from agent_platform.agents.tools.base import Tool
from agent_platform.agents.tools.registry import ToolRegistry
from agent_platform.core.cost import ModelPricing, StaticPricingTable
from agent_platform.core.errors import ConfigError
from agent_platform.core.interfaces.llm.structured import StructuredOutputError
from agent_platform.core.schemas.message import Prompt, UserMessage
from agent_platform.core.schemas.token import TokenUsage
from agent_platform.core.usage import (
    Usage,
    UsageLimitExceeded,
    UsageLimits,
    usage_budget,
)
from tests.helpers import (
    make_fake_llm_response,
    make_fake_stream,
    make_text_stream_chunks,
)
from tests.helpers.agents import (
    BlockingOutputGuardrail,
    RewritingGuardrail,
    StrictWeatherTool,
    WeatherTool,
    invoke_agent_span,
)
from tests.helpers.usage import ScriptedLLM, usage_response


class _StructuredFailureGuardrail:
    """Output guardrail whose own structured call failed."""

    def __init__(self) -> None:
        self.error = StructuredOutputError(
            "nested",
            last_result=make_fake_llm_response(""),
            usage=TokenUsage.zero(),
        )

    async def before(self, ctx):
        return None

    async def after(self, ctx, result):
        raise self.error


def _weather_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(WeatherTool())
    return registry


class TestExecutorNestedStructuredFailure:
    @pytest.mark.asyncio
    async def test_run_propagates_it(self, mock_llm):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="Hello")
        guardrail = _StructuredFailureGuardrail()
        ex = AgentExecutor(Agent(name="test", llm=mock_llm, guardrails=[guardrail]))

        with pytest.raises(StructuredOutputError) as raised:
            await ex.run("Hi")

        assert raised.value is guardrail.error

    @pytest.mark.asyncio
    async def test_run_streaming_propagates_it(self, mock_llm):
        mock_llm.stream.side_effect = lambda **kw: make_fake_stream(
            make_text_stream_chunks(["Hello"])
        )
        guardrail = _StructuredFailureGuardrail()
        ex = AgentExecutor(Agent(name="test", llm=mock_llm, guardrails=[guardrail]))

        with pytest.raises(StructuredOutputError) as raised:
            async for _ in ex.run_streaming("Hi"):
                pass

        assert raised.value is guardrail.error


class TestExecutorConstruction:
    def test_default_max_iterations(self, mock_llm):
        agent = Agent(name="test", llm=mock_llm)
        ex = AgentExecutor(agent)
        assert ex.max_iterations == 10

    def test_custom_max_iterations(self, mock_llm):
        agent = Agent(name="test", llm=mock_llm)
        ex = AgentExecutor(agent, max_iterations=5)
        assert ex.max_iterations == 5

    def test_invalid_max_iterations_raises(self, mock_llm):
        agent = Agent(name="test", llm=mock_llm)
        with pytest.raises(ValueError, match="max_iterations"):
            AgentExecutor(agent, max_iterations=0)

    def test_agent_property(self, mock_llm):
        agent = Agent(name="test", llm=mock_llm)
        ex = AgentExecutor(agent)
        assert ex.agent is agent


class TestExecutorRun:
    @pytest.mark.asyncio
    async def test_simple_response(self, mock_llm):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="Hello world")
        agent = Agent(name="test", llm=mock_llm)
        ex = AgentExecutor(agent)
        result = await ex.run("Hi")
        assert result == "Hello world"
        assert mock_llm.agenerate.await_count == 1

    @pytest.mark.asyncio
    async def test_single_tool_round(self, mock_llm):
        call_count = 0

        async def generate_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return make_fake_llm_response(
                    content="",
                    tool_calls=[
                        {
                            "id": "c1",
                            "name": "get_weather",
                            "args": {"location": "Paris"},
                        },
                    ],
                )
            return make_fake_llm_response(content="It's 22°C and sunny in Paris!")

        mock_llm.agenerate.side_effect = generate_side_effect
        agent = Agent(
            name="weather-agent", llm=mock_llm, tool_registry=_weather_registry()
        )
        ex = AgentExecutor(agent)
        result = await ex.run("What's the weather in Paris?")
        assert "22°C" in result
        assert mock_llm.agenerate.await_count == 2

    @pytest.mark.asyncio
    async def test_max_iterations_reached(self, mock_llm):
        mock_llm.agenerate.return_value = make_fake_llm_response(
            content="",
            tool_calls=[
                {"id": "c1", "name": "get_weather", "args": {"location": "Paris"}},
            ],
        )
        agent = Agent(name="loopy", llm=mock_llm, tool_registry=_weather_registry())
        ex = AgentExecutor(agent, max_iterations=3)

        with pytest.raises(
            AgentMaxIterations, match="exceeded max iterations"
        ) as caught:
            await ex.run("Weather?")

        assert caught.value.code == "agent_max_iterations"
        assert mock_llm.agenerate.await_count == 3

    @pytest.mark.asyncio
    async def test_think_error_propagates(self, mock_llm):
        mock_llm.agenerate.side_effect = RuntimeError("crash")
        agent = Agent(name="test", llm=mock_llm)
        ex = AgentExecutor(agent)

        with pytest.raises(AgentThinkError) as caught:
            await ex.run("Hi")
        assert caught.value.code == "llm_error"

    @pytest.mark.asyncio
    async def test_multiple_tool_calls_in_one_round(self, mock_llm):
        call_count = 0

        async def generate_side_effect(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return make_fake_llm_response(
                    content="",
                    tool_calls=[
                        {
                            "id": "c1",
                            "name": "get_weather",
                            "args": {"location": "Paris"},
                        },
                        {
                            "id": "c2",
                            "name": "get_weather",
                            "args": {"location": "London"},
                        },
                    ],
                )
            return make_fake_llm_response(content="Here are both forecasts.")

        mock_llm.agenerate.side_effect = generate_side_effect
        agent = Agent(name="multi", llm=mock_llm, tool_registry=_weather_registry())
        ex = AgentExecutor(agent)
        result = await ex.run("Weather in two cities?")
        assert "Here are both forecasts" in result
        assert mock_llm.agenerate.await_count == 2

    @pytest.mark.asyncio
    async def test_empty_content_result(self, mock_llm):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="")
        agent = Agent(name="empty", llm=mock_llm)
        ex = AgentExecutor(agent)
        result = await ex.run("Say nothing")
        assert result == ""


class TestExecutorRunWithMessages:
    @pytest.mark.asyncio
    async def test_returns_accumulated_messages(self, mock_llm):
        mock_llm.agenerate.return_value = make_fake_llm_response(
            content="Prebuilt answer"
        )
        agent = Agent(name="test", llm=mock_llm)
        ex = AgentExecutor(agent)
        messages = [UserMessage(content="Prebuilt")]
        result, accumulated = await ex.run_with_messages(messages)
        assert result == "Prebuilt answer"
        assert len(accumulated) == 2
        assert accumulated[0] is messages[0]


class TestExecutorTracing:
    @pytest.mark.asyncio
    async def test_run_sets_conversation_id_when_given(self, mock_llm, recorded_spans):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="Hi")
        agent = Agent(name="test", llm=mock_llm)
        ex = AgentExecutor(agent)

        await ex.run("Hi", conversation_id="conv-123")

        (span,) = recorded_spans.get_finished_spans()
        assert span.attributes["conversation.id"] == "conv-123"

    @pytest.mark.asyncio
    async def test_run_omits_conversation_id_when_not_given(
        self, mock_llm, recorded_spans
    ):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="Hi")
        agent = Agent(name="test", llm=mock_llm)
        ex = AgentExecutor(agent)

        await ex.run("Hi")

        (span,) = recorded_spans.get_finished_spans()
        assert "conversation.id" not in span.attributes

    @pytest.mark.asyncio
    async def test_run_streaming_sets_conversation_id_when_given(
        self, mock_llm, recorded_spans
    ):
        mock_llm.stream.side_effect = lambda **kw: make_fake_stream(
            make_text_stream_chunks(["Hi"])
        )
        agent = Agent(name="test", llm=mock_llm)
        ex = AgentExecutor(agent)

        async for _ in ex.run_streaming("Hi", conversation_id="conv-456"):
            pass

        (span,) = recorded_spans.get_finished_spans()
        assert span.attributes["conversation.id"] == "conv-456"


class TestExecutorLoopObservability:
    @pytest.mark.asyncio
    async def test_a_direct_answer_exits_after_one_iteration(
        self, mock_llm, recorded_spans
    ):
        mock_llm.agenerate.return_value = make_fake_llm_response(content="Hi")
        ex = AgentExecutor(Agent(name="test", llm=mock_llm), max_iterations=4)

        await ex.run("Hi")

        span = invoke_agent_span(recorded_spans)
        assert span.attributes["agent.iterations"] == 1
        assert span.attributes["agent.max_iterations"] == 4
        assert span.attributes["agent.exit_reason"] == "stop"
        assert span.attributes["agent.recovery_attempted"] is False
        assert span.attributes["agent.tool_calls_requested"] == 0
        assert span.attributes["agent.tool_calls_executed"] == 0

    @pytest.mark.asyncio
    async def test_counts_the_tool_calls_a_turn_asked_for_and_ran(
        self, mock_llm, recorded_spans
    ):
        call_count = 0

        async def gen(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return make_fake_llm_response(
                    content="",
                    tool_calls=[{"id": "c1", "name": "get_weather", "args": {}}],
                )
            return make_fake_llm_response(content="Sunny")

        mock_llm.agenerate.side_effect = gen
        ex = AgentExecutor(
            Agent(name="test", llm=mock_llm, tool_registry=_weather_registry())
        )

        await ex.run("Weather?")

        span = invoke_agent_span(recorded_spans)
        assert span.attributes["agent.iterations"] == 2
        assert span.attributes["agent.tool_calls_requested"] == 1
        assert span.attributes["agent.tool_calls_executed"] == 1

    @pytest.mark.asyncio
    async def test_running_out_of_iterations_is_recorded(
        self, mock_llm, recorded_spans
    ):
        mock_llm.agenerate.return_value = make_fake_llm_response(
            content="", tool_calls=[{"id": "c1", "name": "get_weather", "args": {}}]
        )
        ex = AgentExecutor(
            Agent(name="test", llm=mock_llm, tool_registry=_weather_registry()),
            max_iterations=2,
        )

        with pytest.raises(AgentMaxIterations):
            await ex.run("Weather?")

        span = invoke_agent_span(recorded_spans)
        assert span.attributes["agent.exit_reason"] == "max_iterations"
        assert span.attributes["agent.iterations"] == 2
        assert span.attributes["agent.name"] == "test"

    @pytest.mark.asyncio
    async def test_failed_recovery_is_recorded(self, mock_llm, recorded_spans):
        mock_llm.agenerate.return_value = make_fake_llm_response(
            content="", tool_calls=[{"id": "c1", "name": "strict_weather", "args": {}}]
        )
        registry = ToolRegistry()
        registry.register(StrictWeatherTool())
        ex = AgentExecutor(Agent(name="test", llm=mock_llm, tool_registry=registry))

        with pytest.raises(AgentRecoveryExhausted):
            await ex.run("Weather?")

        span = invoke_agent_span(recorded_spans)
        assert span.attributes["agent.exit_reason"] == "recovery_exhausted"
        assert span.attributes["agent.recovery_attempted"] is True
        assert span.attributes["agent.tool_calls_requested"] == 1

    @pytest.mark.asyncio
    async def test_an_unexpected_failure_exits_under_its_error_type(
        self, mock_llm, recorded_spans
    ):
        mock_llm.agenerate.side_effect = RuntimeError("boom")
        ex = AgentExecutor(Agent(name="test", llm=mock_llm))

        with pytest.raises(AgentThinkError):
            await ex.run("Hi")

        span = invoke_agent_span(recorded_spans)
        assert span.attributes["agent.exit_reason"] == "AgentThinkError"

    @pytest.mark.asyncio
    async def test_streaming_records_the_same_loop_facts(
        self, mock_llm, recorded_spans
    ):
        mock_llm.stream.side_effect = lambda **kw: make_fake_stream(
            make_text_stream_chunks(["Hi"])
        )
        ex = AgentExecutor(Agent(name="test", llm=mock_llm))

        async for _event in ex.run_streaming("Hi"):
            pass

        span = invoke_agent_span(recorded_spans)
        assert span.attributes["agent.exit_reason"] == "stop"
        assert span.attributes["agent.iterations"] == 1


class _CountingTool(Tool):
    """Counts its runs; optionally calls `inner_llm` like a component would."""

    name = "count"
    description = "Counts its runs"
    input_schema = BaseModel

    def __init__(self, inner_llm: ScriptedLLM | None = None) -> None:
        self.runs = 0
        self._inner_llm = inner_llm

    async def run(self, **kwargs):
        self.runs += 1
        if self._inner_llm is not None:
            await self._inner_llm.agenerate(Prompt.build(user="summarize"))
        return "ok"


def _counting_agent(
    llm: ScriptedLLM,
    tool: _CountingTool,
    cost_estimator: StaticPricingTable | None = None,
) -> Agent:
    registry = ToolRegistry()
    registry.register(tool)
    return Agent(
        name="limited",
        llm=llm,
        tool_registry=registry,
        cost_estimator=cost_estimator,
    )


async def _run(ex: AgentExecutor, messages: list, streaming: bool) -> None:
    """Run `ex` on `messages`; the streaming path keeps its own message list."""
    if streaming:
        async for _ in ex.run_streaming(messages[-1].text):
            pass
    else:
        await ex.run_in_place(messages)


def _tool_turn(*call_ids: str):
    return usage_response(tool_calls=[(call_id, "count", {}) for call_id in call_ids])


class TestExecutorUsageLimits:
    async def test_the_request_past_the_limit_is_never_sent(self):
        llm = ScriptedLLM([_tool_turn("a"), _tool_turn("b"), usage_response("done")])
        tool = _CountingTool()
        ex = AgentExecutor(
            _counting_agent(llm, tool), usage_limits=UsageLimits(request_limit=2)
        )

        with pytest.raises(UsageLimitExceeded) as caught:
            await ex.run("go")

        assert (caught.value.scope, caught.value.limit_name) == ("run", "request_limit")
        assert llm.vendor_calls == 2
        assert tool.runs == 2

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_parallel_calls_past_the_tool_call_limit_run_none(self, streaming):
        llm = ScriptedLLM([_tool_turn("a", "b", "c")])
        tool = _CountingTool()
        ex = AgentExecutor(
            _counting_agent(llm, tool), usage_limits=UsageLimits(tool_calls_limit=2)
        )

        with pytest.raises(UsageLimitExceeded) as caught:
            if streaming:
                async for _ in ex.run_streaming("go"):
                    pass
            else:
                await ex.run("go")

        assert caught.value.limit_name == "tool_calls_limit"
        assert tool.runs == 0

    async def test_the_answer_that_crosses_a_token_limit_is_kept(self):
        llm = ScriptedLLM(
            [usage_response("paid answer", input_tokens=10, output_tokens=5)]
        )
        ex = AgentExecutor(
            Agent(name="limited", llm=llm),
            usage_limits=UsageLimits(total_tokens_limit=10),
        )
        messages = [UserMessage(content="go")]

        with pytest.raises(UsageLimitExceeded) as caught:
            await ex.run_in_place(messages)

        assert caught.value.last_message.text == "paid answer"
        assert messages[-1] is caught.value.last_message

    async def test_a_streamed_answer_that_crosses_a_limit_is_kept(self):
        llm = ScriptedLLM(
            [usage_response("paid answer", input_tokens=10, output_tokens=5)]
        )
        ex = AgentExecutor(
            Agent(name="limited", llm=llm),
            usage_limits=UsageLimits(total_tokens_limit=10),
        )

        with pytest.raises(UsageLimitExceeded) as caught:
            async for _ in ex.run_streaming("go"):
                pass

        assert caught.value.last_message.text == "paid answer"

    async def test_a_model_call_inside_a_tool_counts_and_stops_the_run(self):
        inner = ScriptedLLM([usage_response("summary", input_tokens=100)])
        llm = ScriptedLLM([_tool_turn("a"), usage_response("done")])
        tool = _CountingTool(inner_llm=inner)
        ex = AgentExecutor(
            _counting_agent(llm, tool), usage_limits=UsageLimits(input_tokens_limit=50)
        )

        with pytest.raises(UsageLimitExceeded) as caught:
            await ex.run("go")

        assert caught.value.limit_name == "input_tokens_limit"
        assert caught.value.usage.tokens.input_tokens == 110
        assert llm.vendor_calls == 1

    async def test_a_guardrails_reply_that_crosses_a_limit_is_not_kept(self):
        guard_llm = ScriptedLLM([usage_response("guardrail verdict")])

        class _ModelGuardrail:
            async def before(self, ctx):
                return None

            async def after(self, ctx, result):
                await guard_llm.agenerate(Prompt.build(user="check"))
                return result

        agent = Agent(
            name="guarded",
            llm=ScriptedLLM([usage_response("answer")]),
            guardrails=[_ModelGuardrail()],
        )
        ex = AgentExecutor(agent, usage_limits=UsageLimits(total_tokens_limit=20))
        messages = [UserMessage(content="go")]

        with pytest.raises(UsageLimitExceeded) as caught:
            await ex.run_in_place(messages)

        assert caught.value.last_message.text == "guardrail verdict"
        assert caught.value.turn_message is None
        assert [m.text for m in messages] == ["go"]

    async def test_a_guardrail_agents_reply_that_crosses_a_limit_is_not_kept(self):
        judge = Agent(name="judge", llm=ScriptedLLM([usage_response("verdict")]))

        class _AgentGuardrail:
            async def before(self, ctx):
                return None

            async def after(self, ctx, result):
                await judge.think([UserMessage(content="check")])
                return result

        agent = Agent(
            name="guarded",
            llm=ScriptedLLM([usage_response("answer")]),
            guardrails=[_AgentGuardrail()],
        )
        ex = AgentExecutor(agent, usage_limits=UsageLimits(total_tokens_limit=20))
        messages = [UserMessage(content="go")]

        with pytest.raises(UsageLimitExceeded) as caught:
            await ex.run_in_place(messages)

        assert caught.value.turn_message is None
        assert [m.text for m in messages] == ["go"]

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_a_crossing_answer_is_kept_as_the_output_guardrails_return_it(
        self, streaming
    ):
        agent = Agent(
            name="guarded",
            llm=ScriptedLLM([usage_response("secret", output_tokens=5)]),
            guardrails=[RewritingGuardrail()],
        )
        ex = AgentExecutor(agent, usage_limits=UsageLimits(total_tokens_limit=10))
        messages = [UserMessage(content="go")]

        with pytest.raises(UsageLimitExceeded) as caught:
            await _run(ex, messages, streaming)

        assert caught.value.turn_message.text == "[redacted]"
        if not streaming:
            assert messages[-1].text == "[redacted]"

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_a_crossing_answer_an_output_guardrail_blocks_is_dropped(
        self, streaming
    ):
        agent = Agent(
            name="guarded",
            llm=ScriptedLLM([usage_response("flagged", output_tokens=5)]),
            guardrails=[BlockingOutputGuardrail()],
        )
        ex = AgentExecutor(agent, usage_limits=UsageLimits(total_tokens_limit=10))
        messages = [UserMessage(content="go")]

        with pytest.raises(UsageLimitExceeded) as caught:
            await _run(ex, messages, streaming)

        assert caught.value.turn_message is None
        assert caught.value.last_message.text == "flagged"
        if not streaming:
            assert [m.text for m in messages] == ["go"]

    @pytest.mark.parametrize("streaming", [False, True])
    async def test_every_tool_call_that_runs_is_charged(self, streaming):
        llm = ScriptedLLM([_tool_turn("a", "b"), usage_response("done")])
        ex = AgentExecutor(_counting_agent(llm, _CountingTool()))

        with usage_budget() as budget:
            if streaming:
                async for _ in ex.run_streaming("go"):
                    pass
            else:
                await ex.run("go")

        assert budget.usage.tool_calls == 2

    async def test_a_call_reused_after_a_corrective_retry_is_not_charged_again(self):
        llm = ScriptedLLM(
            [
                usage_response(
                    tool_calls=[("a", "count", {}), ("b", "strict_weather", {})]
                ),
                usage_response(
                    tool_calls=[
                        ("c", "count", {}),
                        ("d", "strict_weather", {"location": "Paris"}),
                    ]
                ),
                usage_response("done"),
            ]
        )
        tool = _CountingTool()
        registry = ToolRegistry()
        registry.register(tool)
        registry.register(StrictWeatherTool())
        ex = AgentExecutor(Agent(name="retrying", llm=llm, tool_registry=registry))

        with usage_budget() as budget:
            assert await ex.run("go") == "done"

        assert tool.runs == 1
        # Two calls in the first attempt, then only the retried strict_weather.
        assert budget.usage.tool_calls == 3

    def test_a_cost_limit_needs_the_agents_estimator(self):
        with pytest.raises(ConfigError, match="needs a cost estimator"):
            AgentExecutor(
                Agent(name="limited", llm=ScriptedLLM([])),
                usage_limits=UsageLimits(cost_limit=1.0),
            )

    async def test_the_run_is_priced_with_the_agents_estimator(self):
        # $1 per 1k tokens: the first answer (15 tokens) leaves 0.015 of 0.02,
        # the second passes it.
        pricing = StaticPricingTable(
            {"scripted-model": ModelPricing(input_per_1k=1.0, output_per_1k=1.0)}
        )
        llm = ScriptedLLM([_tool_turn("a"), usage_response("done")])
        ex = AgentExecutor(
            _counting_agent(llm, _CountingTool(), cost_estimator=pricing),
            usage_limits=UsageLimits(cost_limit=0.02),
        )

        with pytest.raises(UsageLimitExceeded) as caught:
            await ex.run("go")

        assert caught.value.limit_name == "cost_limit"
        assert caught.value.usage.cost == pytest.approx(0.03)

    async def test_each_run_starts_its_own_tally(self):
        llm = ScriptedLLM([usage_response("one"), usage_response("two")])
        ex = AgentExecutor(
            Agent(name="limited", llm=llm), usage_limits=UsageLimits(request_limit=1)
        )

        assert await ex.run("first") == "one"
        assert await ex.run("second") == "two"
        assert ex.usage_limits == UsageLimits(request_limit=1)

    async def test_a_run_counts_toward_an_enclosing_budget(self):
        llm = ScriptedLLM([_tool_turn("a"), usage_response("done")])
        ex = AgentExecutor(_counting_agent(llm, _CountingTool()))

        with usage_budget() as budget:
            await ex.run("go")

        assert budget.usage == Usage(
            tokens=TokenUsage(input_tokens=20, output_tokens=10),
            requests=2,
            tool_calls=1,
        )
