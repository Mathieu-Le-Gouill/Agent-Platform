from __future__ import annotations

from typing import Any

from ollama import AsyncClient, Client, EmbedResponse

from agent_platform.core.credentials import (
    ClientOptions,
    resolve_client_options,
    resolve_credentials,
    resolve_timeout,
)
from agent_platform.integrations.credentials import OllamaCredentials
from agent_platform.integrations.embeddings._base import (
    EmbedResult,
    NativeEmbeddingProvider,
)
from agent_platform.integrations.embeddings.ollama.config import OllamaEmbeddingConfig
from agent_platform.utils.env import from_env

# Ollama has no auth concept, only a server location; when no client_options.base_url
# is given, fall back to the env var / the SDK's own local-daemon default.
_DEFAULT_BASE_URL = "http://localhost:11434"


class OllamaEmbeddingProvider(NativeEmbeddingProvider[OllamaEmbeddingConfig]):
    def __init__(
        self,
        credentials: OllamaCredentials | None = None,
        client_options: ClientOptions | None = None,
    ) -> None:
        self._credentials = resolve_credentials(credentials, OllamaCredentials)
        self._client_options = resolve_client_options(client_options)

    def _default_config(self) -> OllamaEmbeddingConfig:
        return OllamaEmbeddingConfig()

    def _client_kwargs(self, config: OllamaEmbeddingConfig) -> dict[str, Any]:
        base_url = self._client_options.base_url or from_env(
            "OLLAMA_BASE_URL", _DEFAULT_BASE_URL
        )
        kwargs: dict[str, Any] = {"host": base_url}
        timeout = resolve_timeout(config.timeout, self._client_options)
        if timeout is not None:
            kwargs["timeout"] = timeout
        return kwargs

    def _client(self, config: OllamaEmbeddingConfig) -> AsyncClient:
        return AsyncClient(**self._client_kwargs(config))

    def _sync_client(self, config: OllamaEmbeddingConfig) -> Client:
        return Client(**self._client_kwargs(config))

    def _params(self, config: OllamaEmbeddingConfig) -> dict[str, Any]:
        options: dict[str, Any] = {}
        if config.temperature is not None:
            options["temperature"] = config.temperature
        if config.top_p is not None:
            options["top_p"] = config.top_p
        if config.top_k is not None:
            options["top_k"] = config.top_k

        params: dict[str, Any] = {}
        if options:
            params["options"] = options
        if config.dimensions is not None:
            params["dimensions"] = config.dimensions
        if config.keep_alive is not None:
            params["keep_alive"] = config.keep_alive

        params.update(config.extra_params)
        return params

    def _result(self, response: EmbedResponse) -> EmbedResult:
        return EmbedResult(
            [list(vector) for vector in response.embeddings],
            response.prompt_eval_count,
        )

    def _embed_sync(
        self, texts: list[str], config: OllamaEmbeddingConfig
    ) -> EmbedResult:
        client = self._sync_client(config)
        response = client.embed(model=config.model, input=texts, **self._params(config))
        return self._result(response)

    async def _embed_async(
        self, texts: list[str], config: OllamaEmbeddingConfig
    ) -> EmbedResult:
        client = self._client(config)
        response = await client.embed(
            model=config.model, input=texts, **self._params(config)
        )
        return self._result(response)
