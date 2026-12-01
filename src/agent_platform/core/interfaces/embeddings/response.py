from dataclasses import dataclass

from agent_platform.core.schemas.embedding import Embedding


@dataclass(slots=True, frozen=True)
class EmbeddingResponse:
    """`input_tokens` is what the vendor billed, `None` when it reported none."""

    embeddings: list[Embedding]
    model: str
    input_tokens: int | None = None

    def __iter__(self):
        return iter(self.embeddings)

    def __len__(self):
        return len(self.embeddings)
