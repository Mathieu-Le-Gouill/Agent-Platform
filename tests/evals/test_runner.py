import asyncio

import pytest

from agent_platform.agents import ToolApprovalRequired
from agent_platform.core.schemas.message import Prompt, ToolCall
from agent_platform.core.schemas.score import Score
from agent_platform.core.schemas.usage import Usage
from agent_platform.core.usage import (
    UsageLimitExceeded,
    UsageLimits,
    active_tallies,
    usage_budget,
)
from agent_platform.evals.runner import EvalRunner
from agent_platform.evals.schemas import EvalCase, EvalOutput
from tests.helpers.llm import FakeLLMProvider, usage_response


class _StubScorer:
    name = "stub"

    def __init__(self, value: float = 1.0) -> None:
        self._value = value

    async def score(self, case, output):
        return Score.confidence(self._value)


def _dataset(*cases: EvalCase) -> list[EvalCase]:
    return list(cases)


class TestEvalRunnerHappyPath:
    @pytest.mark.asyncio
    async def test_all_cases_pass(self):
        async def target(case):
            return EvalOutput(text="ok")

        runner = EvalRunner(target, [_StubScorer(1.0)])
        dataset = _dataset(EvalCase(id="a", input="x"), EvalCase(id="b", input="y"))

        report = await runner.arun(dataset)

        assert report.pass_rate == 1.0
        assert all(r.output is not None for r in report.results)
        assert all(r.output.latency_ms >= 0 for r in report.results)

    @pytest.mark.asyncio
    async def test_threshold_boundary(self):
        async def target(case):
            return EvalOutput(text="ok")

        case_pass = EvalCase(id="a", input="x", threshold=0.5)
        case_fail = EvalCase(id="b", input="y", threshold=0.9)
        runner = EvalRunner(target, [_StubScorer(0.7)])

        report = await runner.arun(_dataset(case_pass, case_fail))

        results = {r.case_id: r for r in report.results}
        assert results["a"].passed is True
        assert results["b"].passed is False


class TestEvalRunnerIsolation:
    @pytest.mark.asyncio
    async def test_one_failing_case_does_not_abort_run(self):
        async def target(case):
            if case.id == "bad":
                raise RuntimeError("boom")
            return EvalOutput(text="ok")

        runner = EvalRunner(target, [_StubScorer(1.0)])
        dataset = _dataset(
            EvalCase(id="good", input="x"), EvalCase(id="bad", input="y")
        )

        report = await runner.arun(dataset)

        results = {r.case_id: r for r in report.results}
        assert results["good"].passed is True
        assert results["bad"].passed is False
        assert results["bad"].output is None
        assert "boom" in results["bad"].error

    @pytest.mark.asyncio
    async def test_scorer_failure_is_isolated(self):
        class _FailingScorer:
            name = "failing"

            async def score(self, case, output):
                raise ValueError("scorer exploded")

        async def target(case):
            return EvalOutput(text="ok")

        runner = EvalRunner(target, [_FailingScorer()])
        dataset = _dataset(EvalCase(id="a", input="x"))

        report = await runner.arun(dataset)

        assert report.results[0].passed is False
        assert "scorer exploded" in report.results[0].error


class TestEvalRunnerCancellation:
    @pytest.mark.asyncio
    async def test_cancelled_error_propagates(self):
        async def target(case):
            raise asyncio.CancelledError()

        runner = EvalRunner(target, [_StubScorer(1.0)])

        with pytest.raises(asyncio.CancelledError):
            await runner.arun(_dataset(EvalCase(id="a", input="x")))


class TestEvalRunnerApproval:
    async def test_a_paused_case_fails_with_the_calls_awaiting_approval(self, caplog):
        async def target(case):
            if case.id == "paused":
                raise ToolApprovalRequired(
                    "waiting",
                    pending=[
                        ToolCall(id="p1", name="pay", arguments={}),
                        ToolCall(id="p2", name="refund", arguments={}),
                    ],
                    messages=[],
                )
            return EvalOutput(text="ok")

        runner = EvalRunner(target, [_StubScorer(1.0)])
        report = await runner.arun(
            _dataset(EvalCase(id="ok", input="x"), EvalCase(id="paused", input="y"))
        )

        results = {r.case_id: r for r in report.results}
        assert results["ok"].passed is True
        assert results["paused"].passed is False
        assert results["paused"].output is None
        assert results["paused"].error == (
            "paused for approval of tool call(s) pay, refund; "
            "an eval case cannot approve them"
        )
        assert not any(record.exc_info for record in caplog.records)


def _limit(scope: str) -> UsageLimitExceeded:
    return UsageLimitExceeded(
        "limit", scope=scope, limit_name="request_limit", limit=1, usage=Usage()
    )


class TestEvalRunnerUsageLimits:
    @pytest.mark.parametrize("scope", ["run", "conversation"])
    async def test_a_case_level_limit_fails_only_its_case(self, scope):
        async def target(case):
            if case.id == "limited":
                raise _limit(scope)
            return EvalOutput(text="ok")

        runner = EvalRunner(target, [_StubScorer(1.0)])
        report = await runner.arun(
            _dataset(EvalCase(id="ok", input="x"), EvalCase(id="limited", input="y"))
        )

        results = {r.case_id: r for r in report.results}
        assert results["ok"].passed is True
        assert results["limited"].passed is False
        assert results["limited"].error == "limit"

    async def test_a_limit_of_the_enclosing_budget_aborts_and_cancels_cases(self):
        cancelled = asyncio.Event()

        async def target(case):
            if case.id == "limited":
                await asyncio.sleep(0)  # let the slow case start first
                (enclosing,) = active_tallies()
                raise UsageLimitExceeded(
                    "limit",
                    scope="budget",
                    limit_name="request_limit",
                    limit=1,
                    usage=Usage(),
                    tally=enclosing,
                )
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        runner = EvalRunner(target, [_StubScorer(1.0)])

        with usage_budget(), pytest.raises(UsageLimitExceeded) as caught:
            await runner.arun(
                _dataset(
                    EvalCase(id="slow", input="x"), EvalCase(id="limited", input="y")
                )
            )

        assert caught.value.scope == "budget"
        assert cancelled.is_set()

    async def test_a_budget_the_target_opens_fails_only_its_case(self):
        llm = FakeLLMProvider([usage_response("ok"), usage_response("never")])

        async def target(case):
            with usage_budget(UsageLimits(request_limit=1 if case.id == "ok" else 0)):
                response = await llm.agenerate(Prompt.build(system="judge"))
            return EvalOutput(text=response.message.text)

        runner = EvalRunner(target, [_StubScorer(1.0)], concurrency=1)

        with usage_budget():
            report = await runner.arun(
                _dataset(EvalCase(id="ok", input="x"), EvalCase(id="capped", input="y"))
            )

        results = {r.case_id: r for r in report.results}
        assert results["ok"].passed is True
        assert results["capped"].passed is False
        assert "request_limit" in results["capped"].error

    async def test_a_host_budget_caps_model_calls_across_cases(self):
        llm = FakeLLMProvider([usage_response("ok"), usage_response("never")])

        async def target(case):
            response = await llm.agenerate(Prompt.build(system="judge"))
            return EvalOutput(text=response.message.text)

        runner = EvalRunner(target, [_StubScorer(1.0)], concurrency=1)

        with usage_budget(UsageLimits(request_limit=1)) as budget:
            with pytest.raises(UsageLimitExceeded):
                await runner.arun(
                    _dataset(EvalCase(id="a", input="x"), EvalCase(id="b", input="y"))
                )

        assert budget.usage.requests == 1
        assert len(llm.calls) == 1


class TestEvalRunnerConcurrency:
    @pytest.mark.asyncio
    async def test_respects_concurrency_limit(self):
        active = 0
        max_active = 0

        async def target(case):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.01)
            active -= 1
            return EvalOutput(text="ok")

        cases = [EvalCase(id=str(i), input="x") for i in range(6)]
        runner = EvalRunner(target, [_StubScorer(1.0)], concurrency=2)

        await runner.arun(_dataset(*cases))

        assert max_active <= 2
