import logging

import pytest
from pydantic import ValidationError

from agent_platform.core.schemas.token import TokenUsage
from agent_platform.core.usage import (
    Usage,
    UsageLimitExceeded,
    UsageLimits,
    UsageTally,
    active_tallies,
    charge_tool_calls,
    check_before_request,
    check_tool_calls,
    record_embedding_usage,
    record_llm_usage,
    track_usage,
    usage_budget,
)
from tests.helpers.usage import usage_response


def _tokens(input_tokens: int = 10, output_tokens: int = 5) -> TokenUsage:
    return TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens)


class TestUsage:
    def test_add_and_sub(self):
        a = Usage(tokens=_tokens(10, 5), requests=1, tool_calls=2, embedding_tokens=7)
        b = Usage(tokens=_tokens(3, 1), requests=2, tool_calls=1, embedding_tokens=4)

        assert a + b == Usage(
            tokens=_tokens(13, 6), requests=3, tool_calls=3, embedding_tokens=11
        )
        assert (a + b) - a == b

    def test_a_payload_without_embedding_tokens_loads_with_zero(self):
        assert Usage.model_validate({"requests": 2}).embedding_tokens == 0


class TestEmbeddingUsage:
    def test_adds_to_every_bound_tally_without_counting_a_request(self):
        with usage_budget() as outer, usage_budget() as inner:
            record_embedding_usage(12)
        assert outer.usage == inner.usage == Usage(embedding_tokens=12)

    @pytest.mark.parametrize("input_tokens", [None, 0])
    def test_an_unreported_count_adds_nothing(self, input_tokens):
        with usage_budget() as tally:
            record_embedding_usage(input_tokens)
        assert tally.usage == Usage()

    def test_no_model_limit_counts_embedding_tokens(self):
        limits = UsageLimits(request_limit=0, total_tokens_limit=0)
        with usage_budget(limits) as tally:
            record_embedding_usage(1_000)
        assert tally.usage.embedding_tokens == 1_000


class TestUsageLimits:
    def test_every_limit_is_off_by_default(self):
        limits = UsageLimits()
        assert limits.has_token_limits is False
        assert limits.request_limit is None

    def test_a_negative_limit_is_rejected(self):
        with pytest.raises(ValidationError):
            UsageLimits(request_limit=-1)

    def test_any_token_limit_counts_as_token_limits(self):
        assert UsageLimits(per_request_input_tokens_limit=100).has_token_limits


class TestWithoutTallies:
    def test_checks_and_records_are_no_ops(self):
        check_before_request()
        record_llm_usage(_tokens())
        record_embedding_usage(5)
        charge_tool_calls(5)
        assert active_tallies() == ()


class TestRequestLimit:
    def test_the_request_past_the_limit_is_refused_before_it_is_sent(self):
        with usage_budget(UsageLimits(request_limit=2)) as tally:
            for _ in range(2):
                check_before_request()
                record_llm_usage(_tokens())

            with pytest.raises(UsageLimitExceeded) as caught:
                check_before_request()

        error = caught.value
        assert str(error) == (
            "The next request would exceed the request_limit of 2 (requests=3) "
            "(budget scope)"
        )
        assert (error.scope, error.limit_name, error.limit) == (
            "budget",
            "request_limit",
            2,
        )
        assert error.usage == tally.usage
        assert error.code == "usage_limit_exceeded"
        assert error.retryable is False
        assert error.last_response is None


class TestTokenLimits:
    @pytest.mark.parametrize(
        ("limits", "limit_name", "detail"),
        [
            (
                UsageLimits(input_tokens_limit=15),
                "input_tokens_limit",
                "input_tokens=20",
            ),
            (
                UsageLimits(output_tokens_limit=9),
                "output_tokens_limit",
                "output_tokens=10",
            ),
            (
                UsageLimits(total_tokens_limit=29),
                "total_tokens_limit",
                "total_tokens=30",
            ),
        ],
    )
    def test_the_response_that_passes_a_limit_raises_and_is_kept(
        self, limits, limit_name, detail
    ):
        response = usage_response("answer")
        with usage_budget(limits):
            record_llm_usage(_tokens(10, 5))
            with pytest.raises(UsageLimitExceeded) as caught:
                record_llm_usage(_tokens(10, 5), response=response)

        assert caught.value.limit_name == limit_name
        assert detail in str(caught.value)
        assert caught.value.last_response is response
        assert caught.value.last_message is response.message

    def test_reaching_a_limit_exactly_does_not_raise(self):
        with usage_budget(UsageLimits(total_tokens_limit=15)) as tally:
            record_llm_usage(_tokens(10, 5))
        assert tally.usage.tokens.total_tokens == 15

    def test_a_count_at_its_limit_refuses_the_next_request(self):
        with usage_budget(UsageLimits(output_tokens_limit=5)):
            record_llm_usage(_tokens(10, 5))
            with pytest.raises(UsageLimitExceeded) as caught:
                check_before_request()
        assert caught.value.limit_name == "output_tokens_limit"

    def test_per_request_input_checks_each_response_alone(self):
        with usage_budget(UsageLimits(per_request_input_tokens_limit=50)) as tally:
            record_llm_usage(_tokens(40, 1))
            record_llm_usage(_tokens(40, 1))
            with pytest.raises(UsageLimitExceeded) as caught:
                record_llm_usage(_tokens(51, 1))

        assert caught.value.limit_name == "per_request_input_tokens_limit"
        assert tally.usage.requests == 3

    def test_a_response_without_usage_warns_once(self, caplog):
        caplog.set_level(logging.WARNING, logger="agent_platform.core.usage")
        with usage_budget(UsageLimits(total_tokens_limit=100)):
            record_llm_usage(TokenUsage())
            record_llm_usage(TokenUsage())

        warnings = [r for r in caplog.records if "no token usage" in r.getMessage()]
        assert len(warnings) == 1

    def test_no_warning_without_token_limits(self, caplog):
        caplog.set_level(logging.WARNING, logger="agent_platform.core.usage")
        with usage_budget(UsageLimits(request_limit=5)):
            record_llm_usage(TokenUsage())
        assert caplog.records == []


class TestToolCallLimit:
    def test_calls_that_would_pass_the_limit_are_refused_and_not_counted(self):
        with usage_budget(UsageLimits(tool_calls_limit=3)) as tally:
            charge_tool_calls(2)
            with pytest.raises(UsageLimitExceeded) as caught:
                charge_tool_calls(2)

        assert str(caught.value).startswith(
            "The next tool call(s) would exceed the tool_calls_limit of 3 "
            "(tool_calls=4)"
        )
        assert tally.usage.tool_calls == 2

    def test_check_alone_counts_nothing(self):
        with usage_budget(UsageLimits(tool_calls_limit=3)) as tally:
            check_tool_calls(3)
        assert tally.usage.tool_calls == 0


class TestScopes:
    def test_nested_budgets_both_count_and_the_innermost_is_reported(self):
        with usage_budget(UsageLimits(total_tokens_limit=20)) as outer:
            with usage_budget(UsageLimits(total_tokens_limit=20)) as inner:
                record_llm_usage(_tokens(10, 5))
                with pytest.raises(UsageLimitExceeded) as caught:
                    record_llm_usage(_tokens(10, 5))

        assert outer.usage == inner.usage
        assert caught.value.usage is inner.usage

    def test_every_tally_records_before_any_raises(self):
        with usage_budget() as outer:
            with usage_budget(UsageLimits(total_tokens_limit=1)):
                with pytest.raises(UsageLimitExceeded):
                    record_llm_usage(_tokens(10, 5))
        assert outer.usage.tokens.total_tokens == 15

    def test_binding_a_bound_tally_again_counts_once(self):
        tally = UsageTally("run")
        with track_usage(tally), track_usage(tally):
            assert active_tallies() == (tally,)
            record_llm_usage(_tokens())
        assert tally.usage.requests == 1

    def test_leaving_the_block_unbinds_the_tally(self):
        with usage_budget():
            pass
        assert active_tallies() == ()

    def test_a_budget_starts_from_the_given_usage(self):
        start = Usage(tokens=_tokens(10, 5), requests=1)
        with usage_budget(UsageLimits(request_limit=1), start=start):
            with pytest.raises(UsageLimitExceeded):
                check_before_request()

    def test_add_restores_usage_without_checking(self):
        tally = UsageTally("budget", UsageLimits(request_limit=0))
        tally.add(Usage(requests=5))
        assert tally.usage.requests == 5
