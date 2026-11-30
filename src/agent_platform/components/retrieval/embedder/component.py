from __future__ import annotations

from typing import Generic, NamedTuple, TypeVar

from agent_platform.components.base import Component
from agent_platform.core.interfaces.embeddings.base import BaseEmbeddingProvider
from agent_platform.core.interfaces.embeddings.config import EmbeddingConfig
from agent_platform.core.interfaces.embeddings.response import EmbeddingResponse
from agent_platform.core.schemas.chunk import TextChunk
from agent_platform.utils.batching import chunked

EmbedConfigT = TypeVar("EmbedConfigT", bound=EmbeddingConfig)


class EmbedderInput(NamedTuple, Generic[EmbedConfigT]):
    chunks: list[TextChunk]
    config: EmbedConfigT | None


class Embedder(
    Component[EmbedderInput[EmbedConfigT], EmbeddingResponse],
    Generic[EmbedConfigT],
):
    # A GenAI semantic-convention operation name, unlike the class-derived
    # default, so embedding calls are comparable with the rest of the domain.
    operation_name = "embeddings"

    def __init__(
        self,
        backend: BaseEmbeddingProvider[EmbedConfigT],
    ) -> None:
        self._backend = backend

    async def arun(self, input: EmbedderInput[EmbedConfigT]) -> EmbeddingResponse:
        chunks, config = input
        batch_size = (config or EmbeddingConfig()).batch_size

        embeddings = []
        model = ""
        input_tokens: int | None = None
        for batch in chunked(chunks, batch_size):
            response = await self._backend.aembed_document(list(batch), config)
            embeddings.extend(response.embeddings)
            model = response.model
            if response.input_tokens is not None:
                input_tokens = (input_tokens or 0) + response.input_tokens

        return EmbeddingResponse(
            embeddings=embeddings, model=model, input_tokens=input_tokens
        )
