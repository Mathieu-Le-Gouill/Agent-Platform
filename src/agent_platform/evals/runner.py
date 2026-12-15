from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Annotated
from uuid import UUID, uuid4

from agent_platform.agents.errors import ToolApprovalRequired
from agent_platform.core.observability import Fact, Observation, observe
from agent_platform.core.usage import UsageLimitExceeded, UsageTally, active_tallies
from agent_platform.evals.schemas import EvalCase, EvalReport, EvalResult
from agent_platform.evals.scorer import Scorer
from agent_platform.evals.targets import EvalTarget

logger = logging.getLogger(__name__)


@dataclass
class _EvalCaseRun(Observation):
    """One scored case. Local to this layer: `core` has no eval concept."""

    operation = "eval_case"

    run_id: Annotated[str, Fact("eval.run_id")]
    case_id: Annotated[str, Fact("eval.case_id")]


class EvalRunner:
    def __init__(
        self,
        target: EvalTarget,
        scorers: list[Scorer],
        concurrency: int = 5,
    ) -> None:
        self._target = target
        self._scorers = scorers
        self._semaphore = asyncio.Semaphore(concurrency)

    async def arun(self, dataset: Iterable[EvalCase]) -> EvalReport:
        """Run and score every case.

        A case that fails, a usage limit of the case's own scopes included (a
        run, a conversation, a budget the target opens), is a failed result,
        and so is a case that pauses on `ToolApprovalRequired`, since no one
        can approve inside an eval run.
        A limit of a scope bound around this call (a `usage_budget` the host
        wraps around it) aborts the whole run instead: the cases still running
        are cancelled and `UsageLimitExceeded` is raised.
        """
        run_id = uuid4()
        enclosing = active_tallies()

        async def _bounded(case: EvalCase) -> EvalResult:
            async with self._semaphore:
                return await self._run_case(run_id, case, enclosing)

        tasks = [asyncio.create_task(_bounded(case)) for case in dataset]
        try:
            results = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        return EvalReport(run_id=run_id, results=list(results))

    async def _run_case(
        self, run_id: UUID, case: EvalCase, enclosing: tuple[UsageTally, ...]
    ) -> EvalResult:
        with observe(_EvalCaseRun(run_id=str(run_id), case_id=case.id)):
            try:
                start = time.monotonic()
                output = await self._target(case)
                latency_ms = (time.monotonic() - start) * 1000
                output = output.model_copy(update={"latency_ms": latency_ms})

                scored = await asyncio.gather(
                    *(scorer.score(case, output) for scorer in self._scorers)
                )
                scores = {
                    scorer.name: score for scorer, score in zip(self._scorers, scored)
                }
                passed = all(
                    score.normalized >= case.threshold for score in scores.values()
                )
                return EvalResult(
                    case_id=case.id,
                    output=output,
                    scores=scores,
                    passed=passed,
                    tags=case.tags,
                )
            except asyncio.CancelledError:
                # never swallow cancellation as a case failure (e.g. run-level timeout/shutdown)
                raise
            except ToolApprovalRequired as exc:
                # Deliberately stopped here: no one can approve inside an eval
                # run, and one paused case must not abort the others.
                names = ", ".join(call.name for call in exc.pending)
                logger.warning("Eval case '%s' paused for approval", case.id)
                return self._failed(
                    case,
                    f"paused for approval of tool call(s) {names}; "
                    "an eval case cannot approve them",
                )
            except Exception as exc:
                # A scope around the eval run caps the whole run, not this case.
                if isinstance(exc, UsageLimitExceeded) and any(
                    tally is exc.tally for tally in enclosing
                ):
                    raise
                logger.exception("Eval case '%s' failed", case.id)
                return self._failed(case, str(exc))

    @staticmethod
    def _failed(case: EvalCase, error: str) -> EvalResult:
        return EvalResult(
            case_id=case.id,
            output=None,
            scores={},
            passed=False,
            error=error,
            tags=case.tags,
        )


__all__ = ["EvalRunner"]
