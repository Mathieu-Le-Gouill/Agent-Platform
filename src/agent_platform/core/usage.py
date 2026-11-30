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
uncounted. The limits are a soft cap: the response that crosses a token limit
has already been billed, and concurrent calls under one tally all pass the
check before any of them is recorded.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal

from pydantic import BaseModel, Field

from agent_platform.core.errors import PlatformError
from agent_platform.core.interfaces.llm.response import LLMResponse
from agent_platform.core.schemas.message import AssistantMessage
from agent_platform.core.schemas.token import TokenUsage

__all__ = [
    "Usage",
    "UsageLimitExceeded",
    "UsageLimits",
    "UsageScope",
    "UsageTally",
    "active_tallies",
    "charge_tool_calls",
    "check_before_request",
    "check_tool_calls",
    "record_llm_usage",
    "track_usage",
    "usage_budget",
]

_logger = logging.getLogger(__name__)

UsageScope = Literal["run", "conversation", "budget"]


class Usage(BaseModel, frozen=True):
    """What a scope consumed: billed tokens, model responses and tool calls."""

    tokens: TokenUsage = Field(default_factory=TokenUsage)
    requests: int = 0
    tool_calls: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            tokens=self.tokens + other.tokens,
            requests=self.requests + other.requests,
            tool_calls=self.tool_calls + other.tool_calls,
        )

    def __sub__(self, other: Usage) -> Usage:
        """The usage accumulated since the `other` snapshot."""
        return Usage(
            tokens=self.tokens - other.tokens,
            requests=self.requests - other.requests,
            tool_calls=self.tool_calls - other.tool_calls,
        )


class UsageLimits(BaseModel, frozen=True):
    """Opt-in limits for one scope; a `None` field is not checked.

    Token limits count `TokenUsage.input_tokens`/`output_tokens`/
    `total_tokens`, cached input and reasoning included.
    `per_request_input_tokens_limit` checks each response's input alone,
    which catches a history grown too large for one call.
    """

    request_limit: int | None = Field(default=None, ge=0)
    tool_calls_limit: int | None = Field(default=None, ge=0)
    input_tokens_limit: int | None = Field(default=None, ge=0)
    output_tokens_limit: int | None = Field(default=None, ge=0)
    total_tokens_limit: int | None = Field(default=None, ge=0)
    per_request_input_tokens_limit: int | None = Field(default=None, ge=0)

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
    ) -> None:
        super().__init__(message, code="usage_limit_exceeded")
        self.scope = scope
        self.limit_name = limit_name
        self.limit = limit
        self.usage = usage
        self.last_response = last_response
        self.last_message: AssistantMessage | None = (
            last_response.message if last_response is not None else None
        )


class UsageTally:
    """A running `Usage` checked against `limits` while it is bound."""

    def __init__(
        self,
        scope: UsageScope,
        limits: UsageLimits | None = None,
        *,
        start: Usage | None = None,
    ) -> None:
        self.scope: UsageScope = scope
        self.limits = limits or UsageLimits()
        self._usage = start or Usage()
        self._warned_missing_usage = False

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
        )

    def _before_request(self) -> UsageLimitExceeded | None:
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
        return None

    def _record(
        self, tokens: TokenUsage, response: LLMResponse | None
    ) -> UsageLimitExceeded | None:
        self._usage = self._usage + Usage(tokens=tokens, requests=1)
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
        return None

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


def _token_counts(tokens: TokenUsage) -> tuple[tuple[str, int], ...]:
    return (
        ("input_tokens", tokens.input_tokens),
        ("output_tokens", tokens.output_tokens),
        ("total_tokens", tokens.total_tokens),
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
    limits: UsageLimits | None = None, *, start: Usage | None = None
) -> Iterator[UsageTally]:
    """Count, and optionally limit, the usage of everything run inside the block.

    Budgets nest: a call adds to every enclosing budget and is checked against
    each. With no `limits`, the budget only measures: `tally.usage` is what the
    block consumed (plus `start`). A budget is for one event loop; sharing one
    tally across threads is not supported.
    """
    with track_usage(UsageTally("budget", limits, start=start)) as tally:
        yield tally


def check_before_request() -> None:
    """Raise `UsageLimitExceeded` if the next model request would pass a limit."""
    for tally in reversed(_active.get()):
        error = tally._before_request()
        if error is not None:
            raise error


def record_llm_usage(usage: TokenUsage, *, response: LLMResponse | None = None) -> None:
    """Add one model response to every bound tally, then check their limits.

    Every tally is updated before any limit is checked, so a raise never loses
    usage from another scope. The raised error keeps `response`.
    """
    tallies = _active.get()
    errors = [tally._record(usage, response) for tally in tallies]
    for error in reversed(errors):
        if error is not None:
            raise error


def check_tool_calls(count: int) -> None:
    """Raise `UsageLimitExceeded` if running `count` more tool calls would pass a limit."""
    for tally in reversed(_active.get()):
        error = tally._check_tool_calls(count)
        if error is not None:
            raise error


def charge_tool_calls(count: int) -> None:
    """Check, then count, `count` tool calls about to run; none run if any limit fails."""
    check_tool_calls(count)
    for tally in _active.get():
        tally.add(Usage(tool_calls=count))
