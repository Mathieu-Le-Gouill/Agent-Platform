from __future__ import annotations

import json
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager

from agent_platform.agents.agent import Agent
from agent_platform.agents.errors import (
    AgentMaxIterations,
    AgentRecoveryExhausted,
    InvalidApprovalDecisions,
    ToolApprovalRequired,
)
from agent_platform.agents.tools.approval import (
    ApprovalDecision,
    Approve,
    Deny,
    pending_tool_calls,
)
from agent_platform.agents.tools.base import ToolStreamChunk
from agent_platform.agents.tools.call_context import bind_idempotency_keys
from agent_platform.agents.tools.registry import is_tool_validation_error
from agent_platform.core.errors import RecoveryExhausted
from agent_platform.core.interfaces.llm.structured import StructuredOutputError
from agent_platform.core.observability import AgentRun, observe
from agent_platform.core.retry import retry_once_on_invalid
from agent_platform.core.schemas.message import (
    AssistantMessage,
    Message,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from agent_platform.core.usage import (
    UsageLimitExceeded,
    UsageLimits,
    UsageTally,
    check_tool_calls,
    track_usage,
)

_ThinkActResult = tuple[AssistantMessage, list[ToolMessage]]

# How a loop stopped: on the model's own final answer, because recovery from
# an invalid tool call failed, because it ran out of iterations, or paused on
# tool calls that need approval.
EXIT_STOP = "stop"
EXIT_RECOVERY_EXHAUSTED = "recovery_exhausted"
EXIT_MAX_ITERATIONS = "max_iterations"
EXIT_APPROVAL_REQUIRED = "approval_required"


class _PreviousAttempt:
    """The tool calls of the attempt before the corrective retry.

    When the model re-emits a call with the same name and arguments after a
    correction, the retry must not look like a new intent to a tool with a
    side effect: a call that succeeded has its result reused instead of
    running again, and a call that failed runs again under the failed call's
    idempotency key, so the tool can recognise work it may have started.
    Each stored result and each failed call's key is used at most once.
    """

    def __init__(self) -> None:
        self._results: list[tuple[tuple[str, str], ToolMessage]] = []
        self._failed: list[tuple[tuple[str, str], str]] = []

    def take(self, call: ToolCall) -> ToolMessage | None:
        """Return the stored result for `call`, re-labelled with its id.

        A call whose arguments did not parse never matches: its `arguments`
        are an empty fallback, and reusing a result would hide the error.
        """
        if call.arguments_error is not None:
            return None
        signature = _call_signature(call)
        for index, (stored_signature, message) in enumerate(self._results):
            if stored_signature == signature:
                del self._results[index]
                return ToolMessage(
                    result=message.result.model_copy(update={"tool_call_id": call.id}),
                    metadata=dict(message.metadata),
                )
        return None

    def split(
        self, calls: list[ToolCall]
    ) -> tuple[list[ToolMessage | None], list[ToolCall]]:
        """Take the stored result of each call in `calls` (None when it must
        run), and list the calls that must run, in order."""
        reused = [self.take(call) for call in calls]
        pending = [call for call, stored in zip(calls, reused) if stored is None]
        return reused, pending

    def keys_for(self, calls: list[ToolCall]) -> dict[str, str]:
        """Map the id of each call in `calls` that repeats a failed call to
        that failed call's id, the idempotency key it must run under.

        A failed id that is also the own id of a call in `calls` is not
        bound: two calls would then share one key, and a tool deduplicating
        on it would skip one. The repeating call keeps its own id instead.
        """
        own_ids = {call.id for call in calls}
        keys: dict[str, str] = {}
        for call in calls:
            if call.arguments_error is not None:
                continue
            signature = _call_signature(call)
            for index, (failed_signature, failed_id) in enumerate(self._failed):
                if failed_signature == signature:
                    del self._failed[index]
                    if failed_id not in own_ids:
                        keys[call.id] = failed_id
                    break
        return keys

    def remember(
        self, assistant_msg: AssistantMessage, tool_messages: list[ToolMessage]
    ) -> None:
        """Replace what is stored with the outcome of the attempt just run."""
        pairs = list(zip(assistant_msg.tool_calls, tool_messages))
        self._results = [
            (_call_signature(call), message)
            for call, message in pairs
            if not message.result.is_error
        ]
        self._failed = [
            (_call_signature(call), call.id)
            for call, message in pairs
            if message.result.is_error and call.arguments_error is None
        ]


class _LoopTrace:
    """Fills in one `AgentRun` as the loop progresses, and seals its outcome.

    The buffered and streaming paths run the same loop with different
    plumbing, so they share this rather than each filling the observation
    their own way (and drifting).
    """

    def __init__(self, run: AgentRun) -> None:
        self._run = run
        self._finished = False

    def start_iteration(self) -> None:
        self._run.iterations += 1

    def on_retry(self) -> None:
        self._run.recovery_attempted = True

    def record_turn(
        self, assistant_msg: AssistantMessage, tool_messages: list[ToolMessage]
    ) -> None:
        self._run.tool_calls_requested += len(assistant_msg.tool_calls)
        self._run.tool_calls_executed += len(tool_messages)

    def record_decided(self, approved: int) -> None:
        """Count the approved calls a resumed run executed; the model asked
        for them in the run that paused, which counted them as requested."""
        self._run.tool_calls_executed += approved

    def finish(self, exit_reason: str) -> None:
        """Stamp the loop's outcome. Only the first call counts, so an
        explicit reason always wins over the fallback in `_traced_loop`.
        """
        if self._finished:
            return
        self._finished = True
        self._run.exit_reason = exit_reason


class AgentExecutor:
    def __init__(
        self,
        agent: Agent,
        max_iterations: int = 10,
        *,
        usage_limits: UsageLimits | None = None,
    ) -> None:
        """`usage_limits` caps each run (one `run*` call), every model call
        and tool call made inside it included; see `core/usage.py`."""
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        self._agent = agent
        self._max_iterations = max_iterations
        self._usage_limits = usage_limits
        # Built once now so a cost_limit without an estimator fails here.
        self._run_tally()

    def _run_tally(self) -> UsageTally | None:
        if self._usage_limits is None:
            return None
        return UsageTally(
            "run", self._usage_limits, cost_estimator=self._agent.cost_estimator
        )

    @property
    def agent(self) -> Agent:
        return self._agent

    @property
    def max_iterations(self) -> int:
        return self._max_iterations

    @property
    def usage_limits(self) -> UsageLimits | None:
        return self._usage_limits

    async def run(self, user_input: str, *, conversation_id: str | None = None) -> str:
        messages: list[Message] = [UserMessage(content=user_input)]
        result, _ = await self._execute(messages, conversation_id=conversation_id)
        return result

    async def run_with_messages(
        self,
        messages: list[Message],
        *,
        conversation_id: str | None = None,
        decisions: Mapping[str, ApprovalDecision] | None = None,
    ) -> tuple[str, list[Message]]:
        """Run the loop on a copy of `messages`; see `run_in_place` for
        `decisions`."""
        return await self._execute(
            list(messages), conversation_id=conversation_id, decisions=decisions
        )

    async def run_in_place(
        self,
        messages: list[Message],
        *,
        conversation_id: str | None = None,
        decisions: Mapping[str, ApprovalDecision] | None = None,
    ) -> str:
        """Run the loop on `messages` itself and return the final answer text.

        Each message of the turn is appended to `messages` as it happens and
        stays there when the loop raises, so a caller can keep the tool calls
        that already ran.

        `decisions` resumes a run paused by `ToolApprovalRequired`: one
        `Approve` or `Deny` per Pending Tool Call of `messages`, keyed by call
        id, and required when there are any. Approved calls run under their
        own id as idempotency key, denied ones answer the model with the
        denial, then the loop goes on. The resumed run is a new run: its
        `max_iterations` and run-scope usage limits start from zero.
        """
        result, _ = await self._execute(
            messages, conversation_id=conversation_id, decisions=decisions
        )
        return result

    async def _think_and_act(
        self, messages: list[Message], previous: _PreviousAttempt
    ) -> _ThinkActResult:
        with _keeping_limited_response(messages):
            assistant_msg = await self._agent.think(messages)
        messages.append(assistant_msg)
        if not assistant_msg.tool_calls:
            return assistant_msg, []
        runnable = self._without_gated_calls(assistant_msg)
        tool_messages = (
            await self._act(runnable, previous) if runnable.tool_calls else []
        )
        messages.extend(tool_messages)
        previous.remember(runnable, tool_messages)
        return assistant_msg, tool_messages

    def _without_gated_calls(self, assistant_msg: AssistantMessage) -> AssistantMessage:
        """Return `assistant_msg` with only the calls that need no approval.

        Every call is checked before any runs, so a failing approval rule
        stops the turn with nothing run.
        """
        registry = self._agent.tool_registry
        gated = [registry.needs_approval(call) for call in assistant_msg.tool_calls]
        if not any(gated):
            return assistant_msg
        return assistant_msg.model_copy(
            update={
                "tool_calls": [
                    call
                    for call, is_gated in zip(assistant_msg.tool_calls, gated)
                    if not is_gated
                ]
            }
        )

    def _pause_if_pending(self, messages: list[Message], trace: _LoopTrace) -> None:
        """Raise `ToolApprovalRequired` when calls of the kept attempt were
        held back for approval."""
        pending = pending_tool_calls(messages)
        if not pending:
            return
        trace.finish(EXIT_APPROVAL_REQUIRED)
        raise ToolApprovalRequired(
            f"Agent '{self._agent.name}' is waiting for approval of "
            f"{len(pending)} tool call(s)",
            pending=pending,
            messages=list(messages),
        )

    async def _apply_decisions(
        self,
        pending: list[ToolCall],
        decisions: Mapping[str, ApprovalDecision],
        messages: list[Message],
        trace: _LoopTrace,
    ) -> None:
        """Run the approved calls, answer the denied ones, and append every
        result to `messages` in the order of the model's request."""
        approved = [call for call in pending if isinstance(decisions[call.id], Approve)]
        ran = iter(
            await self._agent.act(AssistantMessage(tool_calls=approved))
            if approved
            else []
        )
        registry = self._agent.tool_registry
        for call in pending:
            decision = decisions[call.id]
            messages.append(
                registry.refuse(call, decision.reason)
                if isinstance(decision, Deny)
                else next(ran)
            )
        trace.record_decided(len(approved))

    async def _act(
        self, assistant_msg: AssistantMessage, previous: _PreviousAttempt
    ) -> list[ToolMessage]:
        """Run the calls of `assistant_msg`, except those that already succeeded
        in the attempt before the corrective retry, repeated failed calls under
        their earlier key; results keep the call order."""
        reused, pending = previous.split(assistant_msg.tool_calls)
        with bind_idempotency_keys(previous.keys_for(pending)):
            if len(pending) == len(reused):
                return await self._agent.act(assistant_msg)
            fresh = iter(
                await self._agent.act(
                    assistant_msg.model_copy(update={"tool_calls": pending})
                )
                if pending
                else []
            )
        return [stored if stored is not None else next(fresh) for stored in reused]

    def _recovery_exhausted(
        self, last_message: AssistantMessage
    ) -> AgentRecoveryExhausted:
        return AgentRecoveryExhausted(
            f"Agent '{self._agent.name}' could not produce a valid tool call",
            last_message=last_message,
        )

    async def _correct_tool_call(self, messages: list[Message], error: str) -> None:
        messages.append(
            UserMessage(
                content=(
                    f"Your previous tool call was invalid: {error}. "
                    "Please retry with corrected arguments."
                )
            )
        )

    async def _run_turn(
        self,
        attempt: Callable[[], Awaitable[_ThinkActResult]],
        messages: list[Message],
        trace: _LoopTrace,
    ) -> _ThinkActResult:
        """Run one turn under the corrective retry and record it on `trace`."""
        try:
            assistant_msg, tool_messages = await retry_once_on_invalid(
                attempt=attempt,
                check=_tool_call_error,
                correct=lambda error: self._correct_tool_call(messages, error),
                on_retry=trace.on_retry,
            )
        except StructuredOutputError:
            # Raised by a structured call inside the attempt, not by
            # this retry: its last_result is not a turn to record.
            raise
        except RecoveryExhausted as exc:
            failed_msg, failed_tool_messages = exc.last_result
            trace.record_turn(failed_msg, failed_tool_messages)
            trace.finish(EXIT_RECOVERY_EXHAUSTED)
            raise self._recovery_exhausted(failed_msg) from exc
        trace.record_turn(assistant_msg, tool_messages)
        return assistant_msg, tool_messages

    def _out_of_iterations(self, trace: _LoopTrace) -> AgentMaxIterations:
        trace.finish(EXIT_MAX_ITERATIONS)
        return AgentMaxIterations(
            f"Agent '{self._agent.name}' exceeded "
            f"max iterations ({self._max_iterations})"
        )

    async def _execute(
        self,
        messages: list[Message],
        *,
        conversation_id: str | None = None,
        decisions: Mapping[str, ApprovalDecision] | None = None,
    ) -> tuple[str, list[Message]]:
        pending = _decided_pending_calls(messages, decisions)
        tally = self._run_tally()
        with (
            _traced_loop(
                self._agent.name, conversation_id, self._max_iterations
            ) as trace,
            _tracking(tally),
        ):
            if decisions is not None:
                await self._apply_decisions(pending, decisions, messages, trace)
            for _ in range(self._max_iterations):
                trace.start_iteration()
                previous = _PreviousAttempt()
                assistant_msg, _ = await self._run_turn(
                    lambda: self._think_and_act(messages, previous), messages, trace
                )
                if not assistant_msg.tool_calls:
                    trace.finish(EXIT_STOP)
                    return assistant_msg.text, messages
                self._pause_if_pending(messages, trace)

            raise self._out_of_iterations(trace)

    async def _stream_think_and_act(
        self,
        messages: list[Message],
        sink: list[ToolStreamChunk | str],
        previous: _PreviousAttempt,
    ) -> _ThinkActResult:
        with _keeping_limited_response(messages):
            assistant_msg, deltas = await self._agent.think_from_stream(messages)
        sink.extend(deltas)
        messages.append(assistant_msg)

        if not assistant_msg.tool_calls:
            return assistant_msg, []

        runnable = self._without_gated_calls(assistant_msg)
        reused, pending = previous.split(runnable.tool_calls)
        # The calls below run one `act_stream` each, so the limit is checked
        # for all of them first: either every call runs or none does.
        check_tool_calls(len(pending))
        # Computed over all the calls that will run, so a failed call's key
        # is never also the own id of another one of them.
        keys = previous.keys_for(pending)
        tool_messages: list[ToolMessage] = []
        for call, stored in zip(runnable.tool_calls, reused):
            if stored is not None:
                sink.append(
                    ToolStreamChunk(
                        tool_call_id=call.id,
                        delta=stored.result.content,
                        is_final=True,
                    )
                )
                tool_messages.append(stored)
                messages.append(stored)
                continue
            # Bound here, in this coroutine, and not around a yield to the
            # caller, so the reset runs in the context that set it.
            with bind_idempotency_keys(keys):
                async for event in self._agent.act_stream(
                    assistant_msg.model_copy(update={"tool_calls": [call]})
                ):
                    if isinstance(event, ToolMessage):
                        tool_messages.append(event)
                        messages.append(event)
                    else:
                        sink.append(event)
        previous.remember(runnable, tool_messages)
        return assistant_msg, tool_messages

    async def run_streaming(
        self, user_input: str, *, conversation_id: str | None = None
    ) -> AsyncIterator[ToolStreamChunk | str]:
        async for event in self._stream(
            [UserMessage(content=user_input)], conversation_id=conversation_id
        ):
            yield event

    async def resume_streaming(
        self,
        messages: list[Message],
        *,
        decisions: Mapping[str, ApprovalDecision],
        conversation_id: str | None = None,
    ) -> AsyncIterator[ToolStreamChunk | str]:
        """Stream the resumption of a run paused by `ToolApprovalRequired`.

        `messages` is the paused history and is completed in place, as
        `run_in_place` does with the same `decisions`. Each decided call
        yields its final `ToolStreamChunk` first, a denial as an error
        chunk, then the loop streams on. Decisions that do not cover
        exactly the Pending Tool Calls raise `InvalidApprovalDecisions`
        before the first event, with `messages` untouched.
        """
        async for event in self._stream(
            messages, conversation_id=conversation_id, decisions=decisions
        ):
            yield event

    async def _stream_decisions(
        self,
        pending: list[ToolCall],
        decisions: Mapping[str, ApprovalDecision],
        messages: list[Message],
        sink: list[ToolStreamChunk | str],
        trace: _LoopTrace,
    ) -> None:
        """Streaming `_apply_decisions`: each call in the model's order, its
        events collected in `sink`."""
        registry = self._agent.tool_registry
        approved = 0
        for call in pending:
            decision = decisions[call.id]
            if isinstance(decision, Deny):
                refusal = registry.refuse(call, decision.reason)
                messages.append(refusal)
                sink.append(
                    ToolStreamChunk(
                        tool_call_id=call.id,
                        delta=refusal.result.content,
                        is_final=True,
                        is_error=True,
                    )
                )
                continue
            approved += 1
            async for event in self._agent.act_stream(
                AssistantMessage(tool_calls=[call])
            ):
                if isinstance(event, ToolMessage):
                    messages.append(event)
                else:
                    sink.append(event)
        trace.record_decided(approved)

    async def _stream(
        self,
        messages: list[Message],
        *,
        conversation_id: str | None,
        decisions: Mapping[str, ApprovalDecision] | None = None,
    ) -> AsyncIterator[ToolStreamChunk | str]:
        pending = _decided_pending_calls(messages, decisions)
        tally = self._run_tally()

        with _traced_loop(
            self._agent.name, conversation_id, self._max_iterations
        ) as trace:
            if decisions is not None:
                decided: list[ToolStreamChunk | str] = []
                with _tracking(tally):
                    await self._stream_decisions(
                        pending, decisions, messages, decided, trace
                    )
                for event in decided:
                    yield event
            for _ in range(self._max_iterations):
                # Each attempt fills its own buffer, so only the attempt kept
                # after the corrective retry reaches the client.
                sink: list[ToolStreamChunk | str] = []
                previous = _PreviousAttempt()
                trace.start_iteration()

                async def attempt() -> _ThinkActResult:
                    nonlocal sink
                    sink = []
                    return await self._stream_think_and_act(messages, sink, previous)

                # Bound around the turn only, never across a `yield` to the
                # caller, so the binding cannot leak into the caller's context.
                with _tracking(tally):
                    assistant_msg, _ = await self._run_turn(attempt, messages, trace)
                for event in sink:
                    yield event

                if not assistant_msg.tool_calls:
                    trace.finish(EXIT_STOP)
                    return
                self._pause_if_pending(messages, trace)

            raise self._out_of_iterations(trace)


def _decided_pending_calls(
    messages: list[Message], decisions: Mapping[str, ApprovalDecision] | None
) -> list[ToolCall]:
    """Return the Pending Tool Calls of `messages` once `decisions` is shown
    to cover exactly them, raising `InvalidApprovalDecisions` otherwise."""
    pending = pending_tool_calls(messages)
    pending_ids = [call.id for call in pending]
    if decisions is None:
        if pending:
            raise InvalidApprovalDecisions(
                f"Tool calls {pending_ids} are waiting for approval: "
                "pass decisions to resume"
            )
        return []
    if not pending:
        raise InvalidApprovalDecisions(
            "Decisions were given but no tool call is waiting for approval"
        )
    missing = [call_id for call_id in pending_ids if call_id not in decisions]
    extra = [call_id for call_id in decisions if call_id not in pending_ids]
    if missing or extra:
        raise InvalidApprovalDecisions(
            "Decisions must cover exactly the pending tool calls "
            f"{pending_ids}: missing {missing}, unknown {extra}"
        )
    return pending


def _tool_call_error(result: _ThinkActResult) -> str | None:
    _, tool_messages = result
    bad = [tm for tm in tool_messages if is_tool_validation_error(tm)]
    if not bad:
        return None
    return "; ".join(tm.result.content for tm in bad)


def _call_signature(call: ToolCall) -> tuple[str, str]:
    return call.name, json.dumps(call.arguments, sort_keys=True, default=str)


@contextmanager
def _tracking(tally: UsageTally | None) -> Iterator[None]:
    if tally is None:
        yield
        return
    with track_usage(tally):
        yield


@contextmanager
def _keeping_limited_response(messages: list[Message]) -> Iterator[None]:
    """Keep in `messages` the agent's own billed response that crossed a usage limit.

    Only `turn_message` counts: a reply from another model call of the turn
    (a guardrail's) is not the agent's. A final answer survives in the turn;
    one that asked for tool calls is dropped by `ConversationAgent`, since a
    provider rejects a call without a result.
    """
    try:
        yield
    except UsageLimitExceeded as exc:
        if exc.turn_message is not None:
            messages.append(exc.turn_message)
        raise


@contextmanager
def _traced_loop(
    agent_name: str, conversation_id: str | None, max_iterations: int
) -> Iterator[_LoopTrace]:
    with observe(
        AgentRun(
            agent_name=agent_name,
            conversation_id=conversation_id,
            max_iterations=max_iterations,
        )
    ) as run:
        trace = _LoopTrace(run)
        try:
            yield trace
        except AgentRecoveryExhausted:
            # The agent's schema retry raised it inside an attempt: same exit
            # reason as the tool-call retry the executor handles itself.
            trace.finish(EXIT_RECOVERY_EXHAUSTED)
            raise
        except Exception as exc:
            # An unexpected failure still ends the loop, and is worth counting
            # as its own exit reason next to the deliberate ones.
            trace.finish(type(exc).__qualname__)
            raise
