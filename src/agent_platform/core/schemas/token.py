from __future__ import annotations

from pydantic import BaseModel


class TokenUsage(BaseModel, frozen=True):
    """The tokens one or more model responses were billed for.

    `input_tokens` counts every input token, cached or not: `cache_read_tokens`
    and `cache_write_tokens` are a breakdown of it. `output_tokens` counts every
    output token, reasoning included: `reasoning_tokens` is a breakdown of it.
    Vendors report these differently (Anthropic leaves cache tokens out of its
    input count, Gemini leaves thinking out of its output count); each provider
    maps its vendor's fields onto this one shape so nothing billed is lost.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )

    def __sub__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens - other.input_tokens,
            output_tokens=self.output_tokens - other.output_tokens,
            reasoning_tokens=self.reasoning_tokens - other.reasoning_tokens,
            cache_read_tokens=self.cache_read_tokens - other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens - other.cache_write_tokens,
        )

    @classmethod
    def zero(cls) -> TokenUsage:
        return cls()
