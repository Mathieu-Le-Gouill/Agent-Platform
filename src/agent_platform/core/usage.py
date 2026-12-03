"""Usage accounting and opt-in usage limits.

A `UsageTally` is a running `Usage` with optional `UsageLimits`. While it is
bound to the current context (`track_usage`, `usage_budget`), every model call
made in that context, at any depth (an agent, a component inside a tool, a
summarizer, an eval judge), is added to it and checked against its limits.
Several tallies can be bound at once, one per scope: an executor run, a
conversation, and any number of host budgets.

LLM providers report each call through `check_before_request` and
`record_llm_usage`; `NativeLLMProvider` does it for every built-in provider,
and a host-written `BaseLLMProvider` must call them itself or its calls go
uncounted. Embedding providers report through `check_before_embedding` and
`record_embedding_usage`, which `NativeEmbeddingProvider` calls. The limits are
a soft cap: the response that crosses a limit has already been billed, and
concurrent calls under one tally all pass the check before any of them is
recorded.

A tally with a `cost_estimator` prices every call with the model it was
requested with. A `cost_limit` fails closed: a tally with one needs an
estimator, and a call to a model the estimator can't price is refused before
it is sent (`UnpricedModelError`).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal

from pydantic import BaseModel, Field

from agent_platform.core.cost import CostEstimator
from agent_platform.core.errors import ConfigError, PlatformError
from agent_platform.core.interfaces.llm.response import LLMResponse
from agent_platform.core.schemas.message import AssistantMessage
from agent_platform.core.schemas.token import TokenUsage
from agent_platform.core.schemas.usage import Usage

__all__ = [
    "UnpricedModelError",
    "Usage",
    "UsageLimitExceeded",
    "UsageLimits",
    "UsageScope",
    "UsageTally",
    "active_tallies",
    "charge_tool_calls",
    "check_before_embedding",
    "check_before_request",
    "check_tool_calls",
    "record_batch_usage",
    "record_embedding_usage",
    "record_llm_usage",
    "track_usage",
    "usage_budget",
]

_logger = logging.getLogger(__name__)

UsageScope = Literal["run", "conversation", "budget"]


class UsageLimits(BaseModel, frozen=True):
    """Opt-in limits for one scope; a `None` field is not checked.

    Token limits count `TokenUsage.input_tokens`/`output_tokens`/
    `total_tokens`, cached input and reasoning included.
    `per_request_input_tokens_limit` checks each response's input alone,
    which catches a history grown too large for one call. `cost_limit` (USD)
    covers model and embedding calls, priced by the scope's cost estimator.
    """

    request_limit: int | None = Field(default=None, ge=0)
    tool_calls_limit: int | None = Field(default=None, ge=0)
    input_tokens_limit: int | None = Field(default=None, ge=0)
    output_tokens_limit: int | None = Field(default=None, ge=0)
    total_tokens_limit: int | None = Field(default=None, ge=0)
    per_request_input_tokens_limit: int | None = Field(default=None, ge=0)
    cost_limit: float | None = Field(default=None, ge=0)

    @property
    def has_token_limits(self) -> bool:
        return any(
            limit is not None
            for limit in (
                self.input_tokens_limit,
                self.output_tokens_limit,
                self.total_tokens_limit,
                self.per_request_input_tokens_limit,
            )
        )


class UsageLimitExceeded(PlatformError):
    """Raised when a call would pass, or has passed, a scope's usage limit.

    Every layer re-raises it unchanged, so a host catches this one type
    wherever the limit was hit. When a billed response crossed the limit, it is
    kept in `last_message` (and, for a non-streamed call, `last_response`).
    `turn_message` is set only by the agent whose own model call crossed the
    limit, so a reply from another call made during its turn (a guardrail's,
    say) never joins the conversation as the agent's, and only once its
    output guardrails passed it: `last_message` is the unchecked reply, for
    diagnosis only. `tally` is the scope that raised it.
    """

    def __init__(
        self,
        message: str,
        *,
        scope: UsageScope,
        limit_name: str,
        limit: float,
        usage: Usage,
        last_response: LLMResponse | None = None,
        tally: UsageTally | None = None,
    ) -> None:
        super().__init__(message, code="usage_limit_exceeded")
        self.scope = scope
        self.limit_name = limit_name
        self.limit = limit
        self.usage = usage
        self.tally = tally
        self.last_response = last_response
        self.last_message: AssistantMessage | None = (
            last_response.message if last_response is not None else None
        )
        self.turn_message: AssistantMessage | None = None


class UnpricedModelError(ConfigError):
    """A scope with a `cost_limit` can't price a model, so the call is refused.

    A configuration error, not a provider failure: `FallbackLLMProvider` does
    not fall through it to the next model.
    """

    def __init__(self, model: str | None, scope: UsageScope) -> None:
        shown = repr(model) if model else "a call that named no model"
        super().__init__(
            f"The {scope} scope has a cost_limit but its cost estimator has no "
            f"price for {shown}; add the model to the pricing table",
            code="unpriced_model",
        )
        self.model = model
        self.scope = scope


class UsageTally:
    """A running `Usage` checked against `limits` while it is bound."""

    def __init__(
        self,
        scope: UsageScope,
        limits: UsageLimits | None = None,
        *,
        start: Usage | None = None,
        cost_estimator: CostEstimator | None = None,
    ) -> None:
        self.scope: UsageScope = scope
        self.limits = limits or UsageLimits()
        if self.limits.cost_limit is not None and cost_estimator is None:
            raise ConfigError(
                f"A cost_limit needs a cost estimator to price calls ({scope} scope)",
                code="cost_limit_without_estimator",
            )
        self.cost_estimator = cost_estimator
        self._usage = start or Usage()
        self._warned_missing_usage = False
        self._warned_missing_embedding_usage = False
        self._warned_unpriced: set[str] = set()

    @property
    def usage(self) -> Usage:
        return self._usage

    def add(self, usage: Usage) -> None:
        """Add `usage` without checking limits, e.g. usage restored on resume."""
        self._usage = self._usage + usage

    def _exceeded(
        self,
        message: str,
        limit_name: str,
        limit: float,
        last_response: LLMResponse | None = None,
    ) -> UsageLimitExceeded:
        return UsageLimitExceeded(
            f"{message} ({self.scope} scope)",
            scope=self.scope,
            limit_name=limit_name,
            limit=limit,
            usage=self._usage,
            last_response=last_response,
            tally=self,
        )

    def _price(self, model: str | None, tokens: TokenUsage) -> float | None:
        """The cost of `tokens` on `model`; `None` when the model has no price."""
        if self.cost_estimator is None:
            return 0.0
        if not model:
            return None
        return self.cost_estimator.cost_for(model, tokens)

    def _cost(self, model: str | None, tokens: TokenUsage) -> float:
        """Price a billed call. With no price it adds nothing: a cost limit
        already refused the call, and a measuring scope warns once."""
        cost = self._price(model, tokens)
        if cost is not None:
            return cost
        key = model or ""
        if key not in self._warned_unpriced:
            self._warned_unpriced.add(key)
            _logger.warning(
                "No price for model %r; its calls add no cost to this %s scope",
                model,
                self.scope,
            )
        return 0.0

    def _before_cost(self, model: str | None) -> PlatformError | None:
        """Refuse a call to an unpriced model, or one made once cost is at its limit."""
        limit = self.limits.cost_limit
        if limit is None:
            return None
        if self._price(model, TokenUsage()) is None:
            return UnpricedModelError(model, self.scope)
        # A call is never free under a cost limit, so cost already at the
        # limit is passed by the next one.
        if self._usage.cost >= limit:
            return self._exceeded(
                f"The next call would exceed the cost_limit of {limit} "
                f"(cost={self._usage.cost})",
                "cost_limit",
                limit,
            )
        return None

    def _after_cost(self, response: LLMResponse | None) -> UsageLimitExceeded | None:
        limit = self.limits.cost_limit
        if limit is not None and self._usage.cost > limit:
            return self._exceeded(
                f"Exceeded the cost_limit of {limit} (cost={self._usage.cost})",
                "cost_limit",
                limit,
                response,
            )
        return None

    def _before_request(self, model: str | None) -> PlatformError | None:
        limits, usage = self.limits, self._usage
        if (
            limits.request_limit is not None
            and usage.requests + 1 > limits.request_limit
        ):
            return self._exceeded(
                f"The next request would exceed the request_limit of "
                f"{limits.request_limit} (requests={usage.requests + 1})",
                "request_limit",
                limits.request_limit,
            )
        # A request always adds input and output tokens, so a count already at
        # its limit is passed by the next one.
        for name, value in _token_counts(usage.tokens):
            limit = getattr(limits, f"{name}_limit")
            if limit is not None and value >= limit:
                return self._exceeded(
                    f"The next request would exceed the {name}_limit of {limit} "
                    f"({name}={value})",
                    f"{name}_limit",
                    limit,
                )
        return self._before_cost(model)

    def _record(
        self,
        tokens: TokenUsage,
        response: LLMResponse | None,
        model: str | None = None,
    ) -> UsageLimitExceeded | None:
        cost = self._cost(model, tokens)
        self._usage = self._usage + Usage(tokens=tokens, requests=1, cost=cost)
        limits = self.limits
        if tokens.total_tokens == 0 and limits.has_token_limits:
            self._warn_missing_usage()
        per_request = limits.per_request_input_tokens_limit
        if per_request is not None and tokens.input_tokens > per_request:
            return self._exceeded(
                f"Exceeded the per_request_input_tokens_limit of {per_request} "
                f"(input_tokens={tokens.input_tokens})",
                "per_request_input_tokens_limit",
                per_request,
                response,
            )
        for name, value in _token_counts(self._usage.tokens):
            limit = getattr(limits, f"{name}_limit")
            if limit is not None and value > limit:
                return self._exceeded(
                    f"Exceeded the {name}_limit of {limit} ({name}={value})",
                    f"{name}_limit",
                    limit,
                    response,
                )
        return self._after_cost(response)

    def _record_embedding(
        self, input_tokens: int | None, model: str | None
    ) -> UsageLimitExceeded | None:
        if input_tokens is None:
            if self.limits.cost_limit is not None:
                self._warn_missing_embedding_usage()
            return None
        cost = self._cost(model, TokenUsage(input_tokens=input_tokens))
        self._usage = self._usage + Usage(embedding_tokens=input_tokens, cost=cost)
        return self._after_cost(None)

    def _check_tool_calls(self, count: int) -> UsageLimitExceeded | None:
        limit = self.limits.tool_calls_limit
        projected = self._usage.tool_calls + count
        if limit is not None and projected > limit:
            return self._exceeded(
                f"The next tool call(s) would exceed the tool_calls_limit of "
                f"{limit} (tool_calls={projected})",
                "tool_calls_limit",
                limit,
            )
        return None

    def _warn_missing_usage(self) -> None:
        if self._warned_missing_usage:
            return
        self._warned_missing_usage = True
        _logger.warning(
            "A model response reported no token usage; the token limits of this "
            "%s scope cannot count it",
            self.scope,
        )

    def _warn_missing_embedding_usage(self) -> None:
        if self._warned_missing_embedding_usage:
            return
        self._warned_missing_embedding_usage = True
        _logger.warning(
            "An embedding call reported no token count; the cost_limit of this "
            "%s scope cannot count it",
            self.scope,
        )


_active: ContextVar[tuple[UsageTally, ...]] = ContextVar(
    "agent_platform_usage_tallies", default=()
)


def active_tallies() -> tuple[UsageTally, ...]:
    """The tallies bound to the current context, innermost last."""
    return _active.get()


@contextmanager
def track_usage(tally: UsageTally) -> Iterator[UsageTally]:
    """Bind `tally` to the current context, so every call inside counts toward it.

    Binding a tally that is already bound is a no-op, so nothing is counted
    twice. Inside an async generator, bind only around code that does not
    `yield`: a binding held across a `yield` would leak into the consumer.
    """
    current = _active.get()
    if any(bound is tally for bound in current):
        yield tally
        return
    token = _active.set((*current, tally))
    try:
        yield tally
    finally:
        _active.reset(token)


@contextmanager
def usage_budget(
    limits: UsageLimits | None = None,
    *,
    start: Usage | None = None,
    cost_estimator: CostEstimator | None = None,
) -> Iterator[UsageTally]:
    """Count, and optionally limit, the usage of everything run inside the block.

    Budgets nest: a call adds to every enclosing budget and is checked against
    each. With no `limits`, the budget only measures: `tally.usage` is what the
    block consumed (plus `start`), priced when a `cost_estimator` is given. A
    budget is for one event loop; sharing one tally across threads is not
    supported.
    """
    tally = UsageTally("budget", limits, start=start, cost_estimator=cost_estimator)
    with track_usage(tally):
        yield tally


def check_before_request(model: str | None = None) -> None:
    """Raise if the next model request would pass a limit.

    `model` is the model the request names; a scope with a `cost_limit`
    refuses a request it can't price with `UnpricedModelError`.
    """
    _raise_first([tally._before_request(model) for tally in _active.get()])


def record_llm_usage(
    usage: TokenUsage,
    *,
    model: str | None = None,
    response: LLMResponse | None = None,
) -> None:
    """Add one model response to every bound tally, then check their limits.

    `model` is the model the request named, which prices the response (a
    vendor's `response.model` is often a dated id no pricing table lists).
    Every tally is updated before any limit is checked, so a raise never loses
    usage from another scope. The raised error keeps `response`.
    """
    _raise_first([tally._record(usage, response, model) for tally in _active.get()])


def record_batch_usage(responses: Sequence[LLMResponse]) -> None:
    """Add the responses of a fetched batch to every bound tally, at full price.

    A batch was billed when it ran, so a limit it passes raises nothing here:
    the next request is refused instead. A scope with a `cost_limit` that
    can't price one of the responses' models raises `UnpricedModelError`
    before anything is recorded, so fetching again after fixing the pricing
    counts the batch once. Fetching the same batch twice counts it twice.
    """
    tallies = _active.get()
    for tally in tallies:
        if tally.limits.cost_limit is None:
            continue
        for response in responses:
            if tally._price(response.model, TokenUsage()) is None:
                raise UnpricedModelError(response.model, tally.scope)
    for response in responses:
        for tally in tallies:
            tally._record(response.usage, response, response.model)


def check_before_embedding(model: str | None) -> None:
    """Raise if the next embedding call would pass a cost limit or can't be priced."""
    _raise_first([tally._before_cost(model) for tally in _active.get()])


def record_embedding_usage(
    input_tokens: int | None, *, model: str | None = None
) -> None:
    """Add one embedding call's billed tokens to every bound tally.

    `None` means the vendor reported no count: it adds nothing, and a scope
    with a `cost_limit` warns once. Only `cost_limit` counts embedding calls.
    """
    _raise_first(
        [tally._record_embedding(input_tokens, model) for tally in _active.get()]
    )


def check_tool_calls(count: int) -> None:
    """Raise `UsageLimitExceeded` if running `count` more tool calls would pass a limit."""
    _raise_first([tally._check_tool_calls(count) for tally in _active.get()])


def charge_tool_calls(count: int) -> None:
    """Check, then count, `count` tool calls about to run; none run if any limit fails."""
    check_tool_calls(count)
    for tally in _active.get():
        tally.add(Usage(tool_calls=count))


def _token_counts(tokens: TokenUsage) -> tuple[tuple[str, int], ...]:
    return (
        ("input_tokens", tokens.input_tokens),
        ("output_tokens", tokens.output_tokens),
        ("total_tokens", tokens.total_tokens),
    )


def _raise_first(errors: Sequence[PlatformError | None]) -> None:
    """Raise the innermost scope's error, the one closest to the call."""
    for error in reversed(errors):
        if error is not None:
            raise error
