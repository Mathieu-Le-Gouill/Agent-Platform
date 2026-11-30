import inspect

import pytest

from agent_platform.core.cost import ModelPricing, StaticPricingTable
from agent_platform.core.errors import ProviderError
from agent_platform.core.interfaces.embeddings.base import BaseEmbeddingProvider
from agent_platform.core.interfaces.embeddings.config import EmbeddingConfig
from agent_platform.core.interfaces.embeddings.response import EmbeddingResponse
from agent_platform.core.schemas.chunk import TextChunk
from agent_platform.core.schemas.embedding import Embedding
from agent_platform.core.usage import (
    UnpricedModelError,
    Usage,
    UsageLimits,
    usage_budget,
)
from agent_platform.integrations.embeddings._base import (
    EmbedResult,
    NativeEmbeddingProvider,
)

# ================================================================
# EmbeddingResponse model tests
# ================================================================


class TestEmbeddingResponse:
    def test_iter_returns_embeddings(self):
        emb1 = Embedding(vector=(0.1, 0.2))
        emb2 = Embedding(vector=(0.3, 0.4))
        response = EmbeddingResponse(embeddings=[emb1, emb2], model="test")
        assert list(response) == [emb1, emb2]

    def test_len_returns_count(self):
        response = EmbeddingResponse(
            embeddings=[Embedding(vector=(0.1,))], model="test"
        )
        assert len(response) == 1

    def test_len_empty(self):
        response = EmbeddingResponse(embeddings=[], model="test")
        assert len(response) == 0

    def test_iter_over_empty(self):
        response = EmbeddingResponse(embeddings=[], model="test")
        assert list(response) == []

    def test_iter_multiple(self):
        embs = [Embedding(vector=(float(i),)) for i in range(5)]
        response = EmbeddingResponse(embeddings=embs, model="t")
        assert len(list(response)) == 5

    def test_input_tokens_default_to_unreported(self):
        assert EmbeddingResponse(embeddings=[], model="t").input_tokens is None


class _ScriptedEmbedder(NativeEmbeddingProvider[EmbeddingConfig]):
    """Returns one fixed vector per text and reports `input_tokens`."""

    def __init__(self, input_tokens: int | None, vectors: int | None = None) -> None:
        self._input_tokens = input_tokens
        self._vectors = vectors
        self.vendor_calls = 0

    def _default_config(self) -> EmbeddingConfig:
        return EmbeddingConfig(model="scripted")

    def _result(self, texts: list[str]) -> EmbedResult:
        self.vendor_calls += 1
        count = len(texts) if self._vectors is None else self._vectors
        return EmbedResult([[0.5]] * count, self._input_tokens)

    def _embed_sync(self, texts, config):
        return self._result(texts)

    async def _embed_async(self, texts, config):
        return self._result(texts)


class TestNativeEmbeddingProviderUsage:
    @pytest.mark.parametrize(
        "call",
        [
            lambda p: p.embed_document([TextChunk(text="a")]),
            lambda p: p.aembed_document([TextChunk(text="a")]),
            lambda p: p.embed_query("a"),
            lambda p: p.aembed_query("a"),
        ],
        ids=["embed_document", "aembed_document", "embed_query", "aembed_query"],
    )
    async def test_every_call_reports_its_tokens(self, call):
        with usage_budget() as tally:
            response = call(_ScriptedEmbedder(input_tokens=9))
            if inspect.isawaitable(response):
                response = await response

        assert response.input_tokens == 9
        assert tally.usage == Usage(embedding_tokens=9)

    def test_an_unreported_count_stays_unreported(self):
        with usage_budget() as tally:
            response = _ScriptedEmbedder(input_tokens=None).embed_query("a")

        assert response.input_tokens is None
        assert tally.usage == Usage()

    def test_a_call_is_priced_with_its_configured_model(self):
        pricing = StaticPricingTable(
            {"scripted": ModelPricing(input_per_1k=1.0, output_per_1k=0.0)}
        )
        with usage_budget(cost_estimator=pricing) as tally:
            _ScriptedEmbedder(input_tokens=500).embed_query("a")

        assert tally.usage.cost == pytest.approx(0.5)

    @pytest.mark.parametrize("asynchronous", [False, True])
    async def test_an_unpriced_model_never_reaches_the_vendor(self, asynchronous):
        provider = _ScriptedEmbedder(input_tokens=9)
        limits = UsageLimits(cost_limit=1.0)
        with usage_budget(limits, cost_estimator=StaticPricingTable({})):
            with pytest.raises(UnpricedModelError, match="'scripted'"):
                if asynchronous:
                    await provider.aembed_document([TextChunk(text="a")])
                else:
                    provider.embed_document([TextChunk(text="a")])

        assert provider.vendor_calls == 0

    def test_a_rejected_response_is_still_counted(self):
        provider = _ScriptedEmbedder(input_tokens=4, vectors=1)
        with usage_budget() as tally:
            with pytest.raises(ProviderError, match="returned 1 vectors for 2 texts"):
                provider.embed_document([TextChunk(text="a"), TextChunk(text="b")])

        assert tally.usage.embedding_tokens == 4


class TestBaseEmbeddingProvider:
    def test_stores_credentials(self):
        marker = object()

        class _Concrete(BaseEmbeddingProvider[EmbeddingConfig]):
            def __init__(self, credentials):
                self._credentials = credentials

            def embed_document(self, items, config=None):
                return EmbeddingResponse(embeddings=[], model="")

            async def aembed_document(self, items, config=None):
                return EmbeddingResponse(embeddings=[], model="")

            def embed_query(self, query, config=None):
                return EmbeddingResponse(embeddings=[], model="")

            async def aembed_query(self, query, config=None):
                return EmbeddingResponse(embeddings=[], model="")

        provider = _Concrete(marker)
        assert provider._credentials is marker
