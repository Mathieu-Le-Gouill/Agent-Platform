from __future__ import annotations

from pydantic import Field

from agent_platform.core.interfaces.llm.config import GenerationConfig


class OllamaGenerationConfig(GenerationConfig):
    # `model` is an Ollama model tag such as "llama3.2" or "mistral".

    repeat_penalty: float | None = None
    """Ollama-native repetition control: multiplicative, default 1.1, symmetric around
    1.0 — not the same semantics as OpenAI/Anthropic-style additive `frequency_penalty`."""

    mirostat: int | None = None
    """Mirostat sampling mode: 0 disabled, 1 Mirostat, 2 Mirostat 2.0."""

    mirostat_tau: float | None = None
    """Mirostat target entropy (coherence vs diversity balance)."""

    mirostat_eta: float | None = None
    """Mirostat learning rate."""

    num_ctx: int | None = None
    """Context window size in tokens."""

    expected_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    """The weights `model` must resolve to on the server: the full 64-hex `digest`
    `/api/tags` lists for it, not the 12-char ID `ollama list` prints. A tag can be
    re-pulled to new weights, so a call fails with `LLMServedModelMismatchError` when
    it differs (a missing model stays a `ConfigError`). Checked against `/api/tags`
    before every call; never sent to the server."""


# sources: https://github.com/ollama/ollama/blob/main/docs/api.md
