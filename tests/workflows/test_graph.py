import pytest

from agent_platform.core.cost import ModelPricing, StaticPricingTable
from agent_platform.core.errors import ConfigError, ProviderError
from agent_platform.core.persistence import InMemoryCheckpointer
from agent_platform.core.schemas.message import Prompt
from agent_platform.core.schemas.usage import Usage
from agent_platform.core.usage import (
    UsageLimitExceeded,
    UsageLimits,
    active_tallies,
    usage_budget,
)
from agent_platform.integrations.persistence import SQLiteCheckpointer
from agent_platform.workflows.errors import (
    WorkflowExecutionError,
    WorkflowValidationError,
)
from agent_platform.workflows.graph import END, WorkflowGraph
from agent_platform.workflows.nodes.router import FALSE, TRUE, binary_router
from agent_platform.workflows.state import WorkflowCheckpoint, WorkflowState
from tests.helpers.llm import FakeLLMProvider, usage_response


class CounterState(WorkflowState):
    count: int = 0
    log: tuple[str, ...] = ()


async def _increment(state: CounterState) -> CounterState:
    return state.model_copy(
        update={"count": state.count + 1, "log": (*state.log, "inc")}
    )


async def _double(state: CounterState) -> CounterState:
    return state.model_copy(
        update={"count": state.count * 2, "log": (*state.log, "double")}
    )


def _build_linear_graph() -> WorkflowGraph[CounterState]:
    graph: WorkflowGraph[CounterState] = WorkflowGraph(CounterState)
    graph.add_node("increment", _increment)
    graph.add_node("double", _double)
    graph.set_entry_point("increment")
    graph.add_edge("increment", "double")
    graph.add_edge("double", END)
    return graph


class TestCompileValidation:
    def test_missing_entry_point_raises(self):
        graph: WorkflowGraph[CounterState] = WorkflowGraph(CounterState)
        graph.add_node("increment", _increment)
        with pytest.raises(WorkflowValidationError, match="set_entry_point"):
            graph.compile()

    def test_entry_point_not_a_node_raises(self):
        graph: WorkflowGraph[CounterState] = WorkflowGraph(CounterState)
        graph.add_node("increment", _increment)
        graph.set_entry_point("missing")
        with pytest.raises(WorkflowValidationError, match="not a registered node"):
            graph.compile()

    def test_reserved_end_name_rejected(self):
        graph: WorkflowGraph[CounterState] = WorkflowGraph(CounterState)
        with pytest.raises(WorkflowValidationError, match="reserved"):
            graph.add_node(END, _increment)

    def test_duplicate_node_name_rejected(self):
        graph: WorkflowGraph[CounterState] = WorkflowGraph(CounterState)
        graph.add_node("increment", _increment)
        with pytest.raises(WorkflowValidationError, match="already registered"):
            graph.add_node("increment", _increment)

    def test_edge_source_not_a_node_raises(self):
        graph: WorkflowGraph[CounterState] = WorkflowGraph(CounterState)
        graph.add_node("increment", _increment)
        graph.set_entry_point("increment")
        graph.add_edge("increment", END)
        graph.add_edge("phantom", END)
        with pytest.raises(WorkflowValidationError, match="edge source"):
            graph.compile()

    def test_edge_target_not_a_node_raises(self):
        graph: WorkflowGraph[CounterState] = WorkflowGraph(CounterState)
        graph.add_node("increment", _increment)
        graph.set_entry_point("increment")
        graph.add_edge("increment", "nowhere")
        with pytest.raises(WorkflowValidationError, match="edge target"):
            graph.compile()

    def test_node_with_no_outgoing_edge_raises(self):
        graph: WorkflowGraph[CounterState] = WorkflowGraph(CounterState)
        graph.add_node("increment", _increment)
        graph.set_entry_point("increment")
        with pytest.raises(WorkflowValidationError, match="no outgoing edge"):
            graph.compile()

    def test_unreachable_node_raises(self):
        graph: WorkflowGraph[CounterState] = WorkflowGraph(CounterState)
        graph.add_node("increment", _increment)
        graph.add_node("double", _double)
        graph.set_entry_point("increment")
        graph.add_edge("increment", END)
        graph.add_edge("double", END)
        with pytest.raises(WorkflowValidationError, match="unreachable"):
            graph.compile()

    def test_valid_linear_graph_compiles(self):
        _build_linear_graph().compile()


class TestArun:
    @pytest.mark.asyncio
    async def test_yields_state_after_each_node(self):
        workflow = _build_linear_graph().compile()
        states = [state async for state in workflow.arun(CounterState())]
        assert [s.log for s in states] == [("inc",), ("inc", "double")]
        assert states[-1].count == 2

    @pytest.mark.asyncio
    async def test_conditional_edges_route_by_router_key(self):
        graph: WorkflowGraph[CounterState] = WorkflowGraph(CounterState)
        graph.add_node("increment", _increment)
        graph.add_node("double", _double)
        graph.set_entry_point("increment")
        graph.add_conditional_edges(
            "increment",
            binary_router(lambda s: s.count > 0),
            {TRUE: "double", FALSE: END},
        )
        graph.add_edge("double", END)
        workflow = graph.compile()

        states = [state async for state in workflow.arun(CounterState())]

        assert states[-1].count == 2

    @pytest.mark.asyncio
    async def test_router_returning_unknown_key_raises(self):
        graph: WorkflowGraph[CounterState] = WorkflowGraph(CounterState)
        graph.add_node("increment", _increment)
        graph.set_entry_point("increment")
        graph.add_conditional_edges("increment", lambda s: "nope", {"yes": END})
        workflow = graph.compile()

        with pytest.raises(WorkflowExecutionError, match="not one of"):
            async for _ in workflow.arun(CounterState()):
                pass

    @pytest.mark.asyncio
    async def test_max_steps_guards_against_a_non_converging_loop(self):
        graph: WorkflowGraph[CounterState] = WorkflowGraph(CounterState)
        graph.add_node("increment", _increment)
        graph.set_entry_point("increment")
        graph.add_edge("increment", "increment")
        workflow = graph.compile(max_steps=3)

        with pytest.raises(WorkflowExecutionError, match="max_steps"):
            async for _ in workflow.arun(CounterState()):
                pass

    @pytest.mark.asyncio
    async def test_checkpointer_without_run_id_raises(self):
        workflow = _build_linear_graph().compile()
        checkpointer = InMemoryCheckpointer()
        with pytest.raises(WorkflowExecutionError, match="run_id"):
            async for _ in workflow.arun(CounterState(), checkpointer=checkpointer):
                pass


class TestCheckpointingAndResume:
    @pytest.mark.asyncio
    async def test_saves_a_checkpoint_after_every_node(self):
        workflow = _build_linear_graph().compile()
        checkpointer = InMemoryCheckpointer()

        async for _ in workflow.arun(
            CounterState(), checkpointer=checkpointer, run_id="run-1"
        ):
            pass

        checkpoint = await checkpointer.load("run-1")
        assert checkpoint is not None
        assert checkpoint.next_node == END
        assert checkpoint.state.count == 2

    @pytest.mark.asyncio
    async def test_resume_continues_from_the_next_node(self):
        graph: WorkflowGraph[CounterState] = WorkflowGraph(CounterState)
        graph.add_node("increment", _increment)
        graph.add_node("double", _double)
        graph.set_entry_point("increment")
        graph.add_edge("increment", "double")
        graph.add_edge("double", END)
        workflow = graph.compile()
        checkpointer = InMemoryCheckpointer()

        # Simulate a run interrupted right after "increment".
        checkpoint_state = CounterState(count=1, log=("inc",))
        await checkpointer.save(
            "run-2", WorkflowCheckpoint(next_node="double", state=checkpoint_state)
        )

        states = [state async for state in workflow.resume("run-2", checkpointer)]

        assert len(states) == 1
        assert states[0].count == 2
        assert states[0].log == ("inc", "double")

    @pytest.mark.asyncio
    async def test_an_interrupted_run_resumes_from_sqlite_after_a_restart(
        self, tmp_path
    ):
        db = tmp_path / "runs.db"
        record_type = WorkflowCheckpoint[CounterState]
        workflow = _build_linear_graph().compile()
        async for _ in workflow.arun(
            CounterState(),
            checkpointer=SQLiteCheckpointer(db, record_type, namespace="runs"),
            run_id="run-sqlite",
        ):
            break  # interrupted right after "increment"

        restarted = SQLiteCheckpointer(db, record_type, namespace="runs")
        saved = await restarted.load("run-sqlite")
        states = [s async for s in workflow.resume("run-sqlite", restarted)]

        assert saved == record_type(
            next_node="double", state=CounterState(count=1, log=("inc",)), steps=1
        )
        assert [s.count for s in states] == [2]
        assert states[0].log == ("inc", "double")

    @pytest.mark.asyncio
    async def test_resume_with_no_checkpoint_raises(self):
        workflow = _build_linear_graph().compile()
        checkpointer = InMemoryCheckpointer()
        with pytest.raises(WorkflowExecutionError, match="no checkpoint"):
            async for _ in workflow.resume("missing-run", checkpointer):
                pass

    @pytest.mark.asyncio
    async def test_resume_after_a_completed_run_yields_nothing(self):
        workflow = _build_linear_graph().compile()
        checkpointer = InMemoryCheckpointer()
        async for _ in workflow.arun(
            CounterState(), checkpointer=checkpointer, run_id="done"
        ):
            pass

        states = [state async for state in workflow.resume("done", checkpointer)]

        assert states == []

    @pytest.mark.asyncio
    async def test_resume_at_an_unknown_node_raises(self):
        workflow = _build_linear_graph().compile()
        checkpointer = InMemoryCheckpointer()
        await checkpointer.save(
            "bad", WorkflowCheckpoint(next_node="ghost", state=CounterState())
        )

        with pytest.raises(WorkflowExecutionError, match="ghost"):
            async for _ in workflow.resume("bad", checkpointer):
                pass

    @pytest.mark.asyncio
    async def test_max_steps_counts_across_resumes(self):
        graph: WorkflowGraph[CounterState] = WorkflowGraph(CounterState)
        graph.add_node("increment", _increment)
        graph.set_entry_point("increment")
        graph.add_edge("increment", "increment")
        workflow = graph.compile(max_steps=3)
        checkpointer = InMemoryCheckpointer()

        # Interrupt the run after 2 steps.
        seen = 0
        async for _ in workflow.arun(
            CounterState(), checkpointer=checkpointer, run_id="loop"
        ):
            seen += 1
            if seen == 2:
                break

        resumed = 0
        with pytest.raises(WorkflowExecutionError, match="max_steps"):
            async for _ in workflow.resume("loop", checkpointer):
                resumed += 1

        assert resumed == 1

    def test_checkpoint_saved_before_steps_existed_still_loads(self):
        checkpoint = WorkflowCheckpoint[CounterState].model_validate(
            {"next_node": "double", "state": {"count": 1}}
        )

        assert checkpoint.steps == 0


_PRICING = StaticPricingTable(
    {"fake-model": ModelPricing(input_per_1k=1.0, output_per_1k=1.0)}
)


def _model_graph(llm: FakeLLMProvider, *, fail_second: bool = False):
    """`ask` then `ask_again`, each one model call (10 in, 5 out)."""

    async def ask(state: CounterState) -> CounterState:
        await llm.agenerate(Prompt.build(system="hi"))
        return state.model_copy(update={"count": state.count + 1})

    async def ask_again(state: CounterState) -> CounterState:
        await llm.agenerate(Prompt.build(system="hi"))
        if fail_second:
            raise RuntimeError("node broke after paying")
        return state.model_copy(update={"count": state.count + 1})

    graph: WorkflowGraph[CounterState] = WorkflowGraph(CounterState)
    graph.add_node("ask", ask)
    graph.add_node("ask_again", ask_again)
    graph.set_entry_point("ask")
    graph.add_edge("ask", "ask_again")
    graph.add_edge("ask_again", END)
    return graph


def _answers(n: int) -> list:
    return [usage_response("ok") for _ in range(n)]


class _FailingSaves(InMemoryCheckpointer):
    def __init__(self, fail_from: int) -> None:
        super().__init__()
        self._saves = 0
        self._fail_from = fail_from

    async def save(self, key, state) -> None:
        self._saves += 1
        if self._saves >= self._fail_from:
            raise ProviderError("database is locked")
        await super().save(key, state)


class TestWorkflowUsage:
    async def test_each_checkpoint_stores_the_runs_usage_so_far(self):
        workflow = _model_graph(FakeLLMProvider(_answers(2))).compile()
        checkpointer = InMemoryCheckpointer()
        saved_requests = []

        async for _ in workflow.arun(
            CounterState(), checkpointer=checkpointer, run_id="r"
        ):
            saved = await checkpointer.load("r")
            saved_requests.append(saved.usage.requests)
            assert active_tallies() == ()  # not leaked to the consumer

        assert saved_requests == [1, 2]
        assert saved.usage.tokens.total_tokens == 30

    async def test_a_budget_around_the_run_counts_every_node(self):
        workflow = _model_graph(FakeLLMProvider(_answers(2))).compile()

        with usage_budget() as budget:
            async for _ in workflow.arun(CounterState()):
                pass

        assert budget.usage.requests == 2

    async def test_a_failed_node_saves_what_it_spent_and_is_retried_on_resume(self):
        llm = FakeLLMProvider(_answers(2))
        workflow = _model_graph(llm, fail_second=True).compile()
        checkpointer = InMemoryCheckpointer()

        with pytest.raises(RuntimeError, match="after paying"):
            async for _ in workflow.arun(
                CounterState(), checkpointer=checkpointer, run_id="r"
            ):
                pass

        saved = await checkpointer.load("r")
        assert saved == WorkflowCheckpoint(
            next_node="ask_again",
            state=CounterState(count=1),
            steps=1,
            usage=saved.usage,
        )
        assert saved.usage.requests == 2

    async def test_a_failed_save_after_a_node_failure_keeps_the_node_error(
        self, caplog
    ):
        workflow = _model_graph(
            FakeLLMProvider(_answers(2)), fail_second=True
        ).compile()

        with pytest.raises(RuntimeError, match="after paying"):
            async for _ in workflow.arun(
                CounterState(), checkpointer=_FailingSaves(fail_from=2), run_id="r"
            ):
                pass

        assert "Could not save the checkpoint of workflow run 'r'" in caplog.text

    async def test_resume_adds_the_stored_usage_to_its_budgets(self):
        llm = FakeLLMProvider(_answers(1))
        workflow = _model_graph(llm).compile()
        checkpointer = InMemoryCheckpointer()
        await checkpointer.save(
            "r",
            WorkflowCheckpoint(
                next_node="ask_again",
                state=CounterState(count=1),
                steps=1,
                usage=Usage(requests=3),
            ),
        )

        with usage_budget(UsageLimits(request_limit=3)) as budget:
            with pytest.raises(UsageLimitExceeded):
                async for _ in workflow.resume("r", checkpointer):
                    pass

        assert budget.usage.requests == 3
        assert llm.calls == []

    async def test_a_resumed_run_keeps_counting_from_the_stored_usage(self):
        workflow = _model_graph(FakeLLMProvider(_answers(1))).compile()
        checkpointer = InMemoryCheckpointer()
        await checkpointer.save(
            "r",
            WorkflowCheckpoint(
                next_node="ask_again",
                state=CounterState(count=1),
                steps=1,
                usage=Usage(requests=3),
            ),
        )

        async for _ in workflow.resume("r", checkpointer):
            pass

        saved = await checkpointer.load("r")
        assert saved.usage.requests == 4

    async def test_checkpoints_store_cost_with_the_compiled_estimator(self):
        workflow = _model_graph(FakeLLMProvider(_answers(2))).compile(
            cost_estimator=_PRICING
        )
        checkpointer = InMemoryCheckpointer()

        with usage_budget(UsageLimits(cost_limit=1.0), cost_estimator=_PRICING):
            async for _ in workflow.arun(
                CounterState(), checkpointer=checkpointer, run_id="r"
            ):
                pass

        saved = await checkpointer.load("r")
        assert saved.usage.cost == pytest.approx(0.03)

    @pytest.mark.parametrize("resume", [False, True])
    async def test_a_checkpointed_run_under_a_cost_limit_needs_an_estimator(
        self, resume
    ):
        llm = FakeLLMProvider(_answers(2))
        workflow = _model_graph(llm).compile()
        checkpointer = InMemoryCheckpointer()
        await checkpointer.save(
            "r", WorkflowCheckpoint(next_node="ask", state=CounterState())
        )

        with usage_budget(UsageLimits(cost_limit=1.0), cost_estimator=_PRICING):
            with pytest.raises(ConfigError, match="compile\\(cost_estimator"):
                states = (
                    workflow.resume("r", checkpointer)
                    if resume
                    else workflow.arun(
                        CounterState(), checkpointer=checkpointer, run_id="r"
                    )
                )
                async for _ in states:
                    pass

        assert llm.calls == []

    async def test_an_unsaved_run_under_a_cost_limit_needs_no_estimator(self):
        workflow = _model_graph(FakeLLMProvider(_answers(2))).compile()

        with usage_budget(UsageLimits(cost_limit=1.0), cost_estimator=_PRICING):
            states = [s async for s in workflow.arun(CounterState())]

        assert states[-1].count == 2


class TestNodeTracing:
    async def test_each_node_records_its_step_and_successor(self, recorded_spans):
        workflow = _build_linear_graph().compile()

        async for _state in workflow.arun(CounterState()):
            pass

        first, second = recorded_spans.get_finished_spans()
        assert first.name == "workflow_node"
        assert first.attributes["workflow.node"] == "increment"
        assert first.attributes["workflow.step"] == 1
        assert first.attributes["workflow.next_node"] == "double"
        assert second.attributes["workflow.step"] == 2
        assert second.attributes["workflow.next_node"] == END

    async def test_a_static_edge_records_no_route(self, recorded_spans):
        workflow = _build_linear_graph().compile()

        async for _state in workflow.arun(CounterState()):
            pass

        first, _second = recorded_spans.get_finished_spans()
        assert "workflow.route" not in first.attributes

    async def test_a_router_records_the_branch_it_picked(self, recorded_spans):
        graph: WorkflowGraph[CounterState] = WorkflowGraph(CounterState)
        graph.add_node("increment", _increment)
        graph.add_node("double", _double)
        graph.set_entry_point("increment")
        graph.add_conditional_edges(
            "increment",
            binary_router(lambda s: s.count > 0),
            {TRUE: "double", FALSE: END},
        )
        graph.add_edge("double", END)

        async for _state in graph.compile().arun(CounterState()):
            pass

        first, _second = recorded_spans.get_finished_spans()
        assert first.attributes["workflow.route"] == TRUE
        assert first.attributes["workflow.next_node"] == "double"
