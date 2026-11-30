from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Generic, TypeVar

from agent_platform.core.cost import CostEstimator
from agent_platform.core.errors import ConfigError
from agent_platform.core.observability import WorkflowNode, observe
from agent_platform.core.persistence import Checkpointer
from agent_platform.core.schemas.usage import Usage
from agent_platform.core.usage import UsageTally, active_tallies, track_usage
from agent_platform.workflows.errors import (
    WorkflowExecutionError,
    WorkflowValidationError,
)
from agent_platform.workflows.state import WorkflowCheckpoint, WorkflowState

__all__ = [
    "END",
    "NodeFn",
    "Router",
    "StepContext",
    "WorkflowGraph",
    "CompiledWorkflow",
    "bind_step",
    "current_step",
]

StateT = TypeVar("StateT", bound=WorkflowState)

_logger = logging.getLogger(__name__)


@dataclass
class StepContext:
    """Where a running node sits in its run, for naming the tool calls it makes.

    `run_id`, `node` and `step` are the same on a first run and on `resume`,
    and the call counter restarts with each node run, so a node that is re-run
    after a crash builds the same call ids in the same order. `branch` is set
    inside a `fan_out`, so concurrent branches calling the same tool get
    different ids. Each branch has its own context, and so its own counter.
    """

    run_id: str | None
    node: str
    step: int
    branch: str | None = None
    _calls: int = field(default=0, repr=False)

    def next_tool_call_id(self) -> str | None:
        """Return the id for the next tool call of this node run.

        `None` when the run has no `run_id`: the caller then picks a random id.
        """
        if self.run_id is None:
            return None
        self._calls += 1
        parts = [self.run_id, self.node, str(self.step)]
        if self.branch is not None:
            parts.append(self.branch)
        parts.append(str(self._calls))
        return ":".join(parts)

    def for_branch(self, name: str) -> StepContext:
        """Return a fresh context for one `fan_out` branch, named after `name`
        (appended to the enclosing branch when fan-outs nest)."""
        branch = name if self.branch is None else f"{self.branch}:{name}"
        return StepContext(self.run_id, self.node, self.step, branch)


_current_step: ContextVar[StepContext | None] = ContextVar(
    "current_workflow_step", default=None
)


def current_step() -> StepContext | None:
    """Return the context of the node being run, or `None` outside a run."""
    return _current_step.get()


@contextmanager
def bind_step(context: StepContext) -> Iterator[None]:
    """Make `context` the current step for the duration of the block."""
    token = _current_step.set(context)
    try:
        yield
    finally:
        _current_step.reset(token)


#: Sentinel edge target marking the end of a run. Not a real node name, so it
#: can never collide with one (`WorkflowGraph.add_node` rejects it).
END = "__end__"

NodeFn = Callable[[StateT], Awaitable[StateT]]
Router = Callable[[StateT], str]


class WorkflowGraph(Generic[StateT]):
    """Builder for a typed-state DAG: register nodes, wire edges (static or
    conditional), then `compile()` into a `CompiledWorkflow` that validates
    the graph once up front instead of failing mid-run.

    Deliberately dependency-free (no LangGraph/LangChain): a node is just an
    `async def(state: StateT) -> StateT`, so anything already shaped that way
    -- an `agent_node`, a `tool_node`, a bare function -- composes without an
    adapter layer beyond what `workflows/nodes/` already provides.
    """

    def __init__(self, state_cls: type[StateT]) -> None:
        self._state_cls = state_cls
        self._nodes: dict[str, NodeFn[StateT]] = {}
        self._edges: dict[str, str] = {}
        self._conditional_edges: dict[str, tuple[Router[StateT], dict[str, str]]] = {}
        self._entry_point: str | None = None

    def add_node(self, name: str, fn: NodeFn[StateT]) -> WorkflowGraph[StateT]:
        if name == END:
            raise WorkflowValidationError(
                f"'{END}' is reserved and not a valid node name"
            )
        if name in self._nodes:
            raise WorkflowValidationError(f"node '{name}' is already registered")
        self._nodes[name] = fn
        return self

    def set_entry_point(self, name: str) -> WorkflowGraph[StateT]:
        self._entry_point = name
        return self

    def add_edge(self, from_node: str, to_node: str) -> WorkflowGraph[StateT]:
        """Unconditional transition: after `from_node` runs, go to `to_node`
        (or `END`)."""
        self._edges[from_node] = to_node
        return self

    def add_conditional_edges(
        self, from_node: str, router: Router[StateT], path_map: dict[str, str]
    ) -> WorkflowGraph[StateT]:
        """After `from_node` runs, call `router(state)` and look its return
        value up in `path_map` to find the next node (or `END`)."""
        self._conditional_edges[from_node] = (router, path_map)
        return self

    def compile(
        self,
        *,
        max_steps: int = 100,
        cost_estimator: CostEstimator | None = None,
    ) -> CompiledWorkflow[StateT]:
        """`cost_estimator` prices the usage each checkpoint stores; a
        checkpointed run inside a `cost_limit` budget requires it."""
        entry_point = self._entry_point
        if entry_point is None:
            raise WorkflowValidationError("call set_entry_point() before compile()")
        if entry_point not in self._nodes:
            raise WorkflowValidationError(
                f"entry point '{entry_point}' is not a registered node"
            )

        for source in (*self._edges, *self._conditional_edges):
            if source not in self._nodes:
                raise WorkflowValidationError(
                    f"edge source '{source}' is not a registered node"
                )

        targets = list(self._edges.values())
        for _router, path_map in self._conditional_edges.values():
            targets.extend(path_map.values())
        for target in targets:
            if target != END and target not in self._nodes:
                raise WorkflowValidationError(
                    f"edge target '{target}' is not a registered node"
                )

        for name in self._nodes:
            if name not in self._edges and name not in self._conditional_edges:
                raise WorkflowValidationError(
                    f"node '{name}' has no outgoing edge; "
                    "add one to another node or to END"
                )

        unreachable = self._nodes.keys() - self._reachable_nodes(entry_point)
        if unreachable:
            raise WorkflowValidationError(
                f"unreachable from entry point '{entry_point}': {sorted(unreachable)}"
            )

        return CompiledWorkflow(
            nodes=dict(self._nodes),
            edges=dict(self._edges),
            conditional_edges=dict(self._conditional_edges),
            entry_point=entry_point,
            max_steps=max_steps,
            cost_estimator=cost_estimator,
        )

    def _reachable_nodes(self, entry_point: str) -> set[str]:
        visited: set[str] = set()
        queue = [entry_point]
        while queue:
            current = queue.pop()
            if current == END or current in visited:
                continue
            visited.add(current)
            if current in self._edges:
                queue.append(self._edges[current])
            if current in self._conditional_edges:
                _router, path_map = self._conditional_edges[current]
                queue.extend(path_map.values())
        return visited


async def _save_after_failure(
    checkpointer: Checkpointer[WorkflowCheckpoint[StateT]],
    run_id: str,
    checkpoint: WorkflowCheckpoint[StateT],
) -> None:
    """Save `checkpoint` while a node's error is in flight; a failed save is
    logged, never raised over that error."""
    try:
        await checkpointer.save(run_id, checkpoint)
    except Exception:
        _logger.warning(
            "Could not save the checkpoint of workflow run '%s' after a node "
            "failed; its last saved usage is out of date",
            run_id,
            exc_info=True,
        )


class CompiledWorkflow(Generic[StateT]):
    """A validated, runnable graph. Only `WorkflowGraph.compile()` constructs
    one, so by the time `arun`/`resume` execute, the graph shape is already
    known-good."""

    def __init__(
        self,
        *,
        nodes: dict[str, NodeFn[StateT]],
        edges: dict[str, str],
        conditional_edges: dict[str, tuple[Router[StateT], dict[str, str]]],
        entry_point: str,
        max_steps: int = 100,
        cost_estimator: CostEstimator | None = None,
    ) -> None:
        self._nodes = nodes
        self._edges = edges
        self._conditional_edges = conditional_edges
        self._entry_point = entry_point
        self._max_steps = max_steps
        self._cost_estimator = cost_estimator

    def _require_priced_checkpoints(
        self, checkpointer: Checkpointer[WorkflowCheckpoint[StateT]] | None
    ) -> None:
        """Refuse a checkpointed run under a `cost_limit` that would store no cost.

        A resume adds the stored usage to its budgets, so an unpriced
        checkpoint would let a resumed run spend past the limit.
        """
        if checkpointer is None or self._cost_estimator is not None:
            return
        if any(tally.limits.cost_limit is not None for tally in active_tallies()):
            raise ConfigError(
                "A checkpointed workflow run under a cost_limit needs "
                "compile(cost_estimator=...) to price the usage it saves",
                code="cost_limit_without_estimator",
            )

    def _next_node(self, current: str, state: StateT) -> tuple[str, str | None]:
        """The node to run after `current`, and the route key a router picked
        to get there (`None` for a static edge, which had no decision to make)."""
        if current in self._conditional_edges:
            router, path_map = self._conditional_edges[current]
            key = router(state)
            if key not in path_map:
                raise WorkflowExecutionError(
                    f"router at node '{current}' returned '{key}', "
                    f"not one of {sorted(path_map)}"
                )
            return path_map[key], key
        return self._edges[current], None

    async def arun(
        self,
        initial_state: StateT,
        *,
        checkpointer: Checkpointer[WorkflowCheckpoint[StateT]] | None = None,
        run_id: str | None = None,
    ) -> AsyncIterator[StateT]:
        """Run from the entry point, yielding the state after every node so a
        caller can stream/observe intermediate progress rather than only the
        final result.

        If `checkpointer` is given, `run_id` must be too: the state (and
        which node runs next) is saved after each step, keyed by `run_id`, so
        `resume(run_id, checkpointer)` can continue an interrupted run.

        `run_id` must be unique per run: it seeds the idempotency key of each
        `tool_node` call (see `StepContext`), so two runs sharing one would
        share keys and a tool would treat the second run's call as a repeat.
        """
        if checkpointer is not None and run_id is None:
            raise WorkflowExecutionError("run_id is required when checkpointer is set")
        self._require_priced_checkpoints(checkpointer)

        async for state in self._run_from(
            self._entry_point, initial_state, checkpointer, run_id
        ):
            yield state

    async def resume(
        self,
        run_id: str,
        checkpointer: Checkpointer[WorkflowCheckpoint[StateT]],
    ) -> AsyncIterator[StateT]:
        """Reload the last checkpoint saved under `run_id` and continue the
        run from the node it was about to enter."""
        checkpoint = await checkpointer.load(run_id)
        if checkpoint is None:
            raise WorkflowExecutionError(f"no checkpoint found for run_id '{run_id}'")

        if checkpoint.next_node == END:
            return
        if checkpoint.next_node not in self._nodes:
            raise WorkflowExecutionError(
                f"checkpoint for run_id '{run_id}' points to unknown node "
                f"'{checkpoint.next_node}'"
            )

        self._require_priced_checkpoints(checkpointer)
        # What the run spent before counts toward the budgets it resumes in.
        # A budget that already counted it (the same tally, reused) counts it
        # twice, erring toward the limit.
        for tally in active_tallies():
            tally.add(checkpoint.usage)

        async for state in self._run_from(
            checkpoint.next_node,
            checkpoint.state,
            checkpointer,
            run_id,
            steps=checkpoint.steps,
            usage=checkpoint.usage,
        ):
            yield state

    async def _run_from(
        self,
        start_node: str,
        state: StateT,
        checkpointer: Checkpointer[WorkflowCheckpoint[StateT]] | None,
        run_id: str | None,
        *,
        steps: int = 0,
        usage: Usage | None = None,
    ) -> AsyncIterator[StateT]:
        # This run's own usage, the one each checkpoint stores. Host budgets
        # wrapping the run count the same calls through their own binding.
        run_usage = UsageTally(
            "budget", start=usage, cost_estimator=self._cost_estimator
        )
        current = start_node
        while True:
            steps += 1
            if steps > self._max_steps:
                raise WorkflowExecutionError(
                    f"workflow exceeded max_steps ({self._max_steps}); "
                    "a conditional edge may be looping without converging"
                )

            node_fn = self._nodes[current]
            try:
                with observe(WorkflowNode(node=current, step=steps)) as node:
                    # Bound only around the node call, so the consumer of this
                    # generator never sees them between two nodes.
                    with (
                        bind_step(StepContext(run_id, current, steps)),
                        track_usage(run_usage),
                    ):
                        next_state = await node_fn(state)
                    # Resolved inside the span so the trace shows where the run
                    # went next, and which branch a router chose to send it there.
                    next_node, route = self._next_node(current, next_state)
                    node.next_node = next_node
                    node.route = route
            except Exception:
                if checkpointer is not None:
                    assert run_id is not None
                    # The failed node is retried on resume; what it spent is not
                    # forgotten.
                    await _save_after_failure(
                        checkpointer,
                        run_id,
                        WorkflowCheckpoint(
                            next_node=current,
                            state=state,
                            steps=steps - 1,
                            usage=run_usage.usage,
                        ),
                    )
                raise
            state = next_state

            if checkpointer is not None:
                assert run_id is not None
                await checkpointer.save(
                    run_id,
                    WorkflowCheckpoint(
                        next_node=next_node,
                        state=state,
                        steps=steps,
                        usage=run_usage.usage,
                    ),
                )

            yield state

            if next_node == END:
                return
            current = next_node
