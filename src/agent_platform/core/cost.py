from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field

from agent_platform.core.schemas.token import TokenUsage

__all__ = ["ModelPricing", "CostEstimator", "StaticPricingTable"]


class ModelPricing(BaseModel, frozen=True):
    """USD per 1k tokens. Cached input is priced at `input_per_1k` unless the
    vendor's cache rates are given."""

    input_per_1k: float = Field(ge=0)
    output_per_1k: float = Field(ge=0)
    cache_read_per_1k: float | None = Field(default=None, ge=0)
    cache_write_per_1k: float | None = Field(default=None, ge=0)

    def cost(self, usage: TokenUsage) -> float:
        cache_read_rate = self.cache_read_per_1k
        cache_write_rate = self.cache_write_per_1k
        uncached_input = max(
            usage.input_tokens - usage.cache_read_tokens - usage.cache_write_tokens, 0
        )
        return (
            uncached_input * self.input_per_1k
            + usage.cache_read_tokens
            * (self.input_per_1k if cache_read_rate is None else cache_read_rate)
            + usage.cache_write_tokens
            * (self.input_per_1k if cache_write_rate is None else cache_write_rate)
            + usage.output_tokens * self.output_per_1k
        ) / 1000


class CostEstimator(Protocol):
    def cost_for(self, model: str, usage: TokenUsage) -> float | None:
        """The USD cost of `usage` on `model`, or `None` when `model` has no price."""
        ...


class StaticPricingTable:
    """`CostEstimator` backed by a fixed `{model: ModelPricing}` table.

    Prices change independently of this codebase's release cycle, so no
    vendor table ships here - callers construct this with whatever prices
    they want (or seed one in `config/container.py`). Models are matched by
    exact id: list every id a call is made with, embedding models included.
    """

    def __init__(self, prices: dict[str, ModelPricing]) -> None:
        self._prices = prices

    def cost_for(self, model: str, usage: TokenUsage) -> float | None:
        pricing = self._prices.get(model)
        return None if pricing is None else pricing.cost(usage)
