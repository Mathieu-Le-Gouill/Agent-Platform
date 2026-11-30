from __future__ import annotations

from pydantic import BaseModel, Field

from agent_platform.core.schemas.token import TokenUsage


class Usage(BaseModel, frozen=True):
    """What a usage scope consumed: billed tokens, model responses and tool calls."""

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
