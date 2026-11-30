from __future__ import annotations

from pydantic import BaseModel, Field

from agent_platform.core.schemas.token import TokenUsage


class Usage(BaseModel, frozen=True):
    """What a usage scope consumed: billed tokens, model responses, tool calls
    and their estimated cost.

    `tokens` and `requests` count model (LLM) calls only; `embedding_tokens`
    counts the input tokens billed by embedding calls, kept apart so the token
    and request limits keep meaning what they say. `cost` (USD) prices both,
    and stays 0 in a scope with no cost estimator.
    """

    tokens: TokenUsage = Field(default_factory=TokenUsage)
    requests: int = 0
    tool_calls: int = 0
    embedding_tokens: int = 0
    cost: float = 0.0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            tokens=self.tokens + other.tokens,
            requests=self.requests + other.requests,
            tool_calls=self.tool_calls + other.tool_calls,
            embedding_tokens=self.embedding_tokens + other.embedding_tokens,
            cost=self.cost + other.cost,
        )

    def __sub__(self, other: Usage) -> Usage:
        """The usage accumulated since the `other` snapshot."""
        return Usage(
            tokens=self.tokens - other.tokens,
            requests=self.requests - other.requests,
            tool_calls=self.tool_calls - other.tool_calls,
            embedding_tokens=self.embedding_tokens - other.embedding_tokens,
            cost=self.cost - other.cost,
        )
