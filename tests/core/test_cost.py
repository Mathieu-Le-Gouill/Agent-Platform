import pytest
from pydantic import ValidationError

from agent_platform.core.cost import ModelPricing, StaticPricingTable
from agent_platform.core.schemas.token import TokenUsage


class TestStaticPricingTable:
    def test_cost_for_known_model(self):
        table = StaticPricingTable(
            {"gpt-4o": ModelPricing(input_per_1k=0.005, output_per_1k=0.015)}
        )
        usage = TokenUsage(input_tokens=2000, output_tokens=1000)

        cost = table.cost_for("gpt-4o", usage)

        assert cost == pytest.approx(0.005 * 2 + 0.015 * 1)

    def test_an_unknown_model_has_no_price(self):
        table = StaticPricingTable({})

        cost = table.cost_for(
            "unknown", TokenUsage(input_tokens=1000, output_tokens=1000)
        )

        assert cost is None

    def test_cost_for_zero_usage(self):
        table = StaticPricingTable(
            {"m": ModelPricing(input_per_1k=1.0, output_per_1k=1.0)}
        )

        assert table.cost_for("m", TokenUsage.zero()) == 0.0


class TestModelPricing:
    def test_cached_input_is_priced_at_the_cache_rates(self):
        pricing = ModelPricing(
            input_per_1k=1.0,
            output_per_1k=4.0,
            cache_read_per_1k=0.1,
            cache_write_per_1k=1.25,
        )
        usage = TokenUsage(
            input_tokens=3000,
            cache_read_tokens=1000,
            cache_write_tokens=1000,
            output_tokens=1000,
        )

        assert pricing.cost(usage) == pytest.approx(1.0 + 0.1 + 1.25 + 4.0)

    def test_cache_rates_fall_back_to_the_input_rate(self):
        pricing = ModelPricing(input_per_1k=1.0, output_per_1k=0.0)
        usage = TokenUsage(
            input_tokens=3000, cache_read_tokens=1000, cache_write_tokens=1000
        )

        assert pricing.cost(usage) == pytest.approx(3.0)

    def test_a_negative_price_is_rejected(self):
        with pytest.raises(ValidationError):
            ModelPricing(input_per_1k=-1.0, output_per_1k=0.0)
