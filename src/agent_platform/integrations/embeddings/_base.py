from __future__ import annotations

import functools
from abc import abstractmethod
from collections.abc import Sequence
from typing import Generic, NamedTuple

from agent_platform.core.errors import ProviderError, error_logged
from agent_platform.core.interfaces.embeddings.base import (
    BaseEmbeddingProvider,
    EmbeddingConfigT,
)
from agent_platform.core.interfaces.embeddings.response import EmbeddingResponse
from agent_platform.core.retry import with_retry
from agent_platform.core.schemas.chunk import TextChunk
from agent_platform.core.schemas.embedding import Embedding
from agent_platform.core.usage import check_before_embedding, record_embedding_usage
from agent_platform.integrations.sdk_errors import translate_sdk_error

_ERROR_MESSAGE = "Embedding generation failed"
_translate = functools.partial(translate_sdk_error, operation=_ERROR_MESSAGE)


class EmbedResult(NamedTuple):
    """One raw vector per text, in order, and the input tokens the vendor billed
    (`None` when it reports none)."""

    vectors: Sequence[list[float]]
    input_tokens: int | None = None


class NativeEmbeddingProvider(
    BaseEmbeddingProvider[EmbeddingConfigT], Generic[EmbeddingConfigT]
):
    """Shared request/response plumbing for embedding providers calling a vendor
    SDK directly. Every subclass owns its own vendor-specific pieces (client
    construction, native call, vector extraction, including any local-vs-hosted
    branching); this base owns the `TextChunk`/query -> `EmbeddingResponse`
    shape that is otherwise identical across providers, and reports each call's
    billed tokens to the bound usage tallies.
    """

    @abstractmethod
    def _default_config(self) -> EmbeddingConfigT: ...

    @abstractmethod
    def _embed_sync(self, texts: list[str], config: EmbeddingConfigT) -> EmbedResult:
        """Embed `texts` via the blocking native call."""

    @abstractmethod
    async def _embed_async(
        self, texts: list[str], config: EmbeddingConfigT
    ) -> EmbedResult:
        """Embed `texts` via the async native call."""

    def _checked(self, config: EmbeddingConfigT | None) -> EmbeddingConfigT:
        """Resolve the config, and refuse the call a cost limit forbids."""
        config = config or self._default_config()
        check_before_embedding(config.model)
        return config

    def _document_response(
        self,
        items: Sequence[TextChunk],
        result: EmbedResult,
        config: EmbeddingConfigT,
    ) -> EmbeddingResponse:
        record_embedding_usage(result.input_tokens, model=config.model)
        vectors = result.vectors
        if len(vectors) != len(items):
            raise ProviderError(
                f"{_ERROR_MESSAGE}: the provider returned {len(vectors)} vectors "
                f"for {len(items)} texts"
            )
        embeddings = [
            Embedding.from_list(vector, model=config.model, id=item.id)
            for item, vector in zip(items, vectors, strict=True)
        ]
        return EmbeddingResponse(
            embeddings=embeddings,
            model=config.model,
            input_tokens=result.input_tokens,
        )

    def _query_response(
        self, result: EmbedResult, config: EmbeddingConfigT
    ) -> EmbeddingResponse:
        record_embedding_usage(result.input_tokens, model=config.model)
        return EmbeddingResponse(
            embeddings=[Embedding.from_list(result.vectors[0])],
            model=config.model,
            input_tokens=result.input_tokens,
        )

    def embed_document(
        self,
        items: Sequence[TextChunk],
        config: EmbeddingConfigT | None = None,
    ) -> EmbeddingResponse:
        config = self._checked(config)
        result = self._embed_sync([item.text for item in items], config)
        return self._document_response(items, result, config)

    @error_logged(re_raise=ProviderError, message=_ERROR_MESSAGE)
    @with_retry(translate=_translate)
    async def aembed_document(
        self,
        items: Sequence[TextChunk],
        config: EmbeddingConfigT | None = None,
    ) -> EmbeddingResponse:
        config = self._checked(config)
        result = await self._embed_async([item.text for item in items], config)
        return self._document_response(items, result, config)

    def embed_query(
        self,
        query: str,
        config: EmbeddingConfigT | None = None,
    ) -> EmbeddingResponse:
        config = self._checked(config)
        return self._query_response(self._embed_sync([query], config), config)

    @error_logged(re_raise=ProviderError, message=_ERROR_MESSAGE)
    @with_retry(translate=_translate)
    async def aembed_query(
        self,
        query: str,
        config: EmbeddingConfigT | None = None,
    ) -> EmbeddingResponse:
        config = self._checked(config)
        return self._query_response(await self._embed_async([query], config), config)
