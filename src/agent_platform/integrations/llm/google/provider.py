from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

# google-genai sends async calls through aiohttp whenever it is installed, and
# aiohttp's connection errors are neither `ConnectionError` nor httpx errors.
try:
    from aiohttp import ClientConnectionError as _AiohttpConnectionError

    _AIOHTTP_CONNECTION_ERROR: type[Exception] | None = _AiohttpConnectionError
except ImportError:  # pragma: no cover - aiohttp is optional
    _AIOHTTP_CONNECTION_ERROR = None

from agent_platform.core.credentials import (
    ClientOptions,
    resolve_client_options,
    resolve_credentials,
)
from agent_platform.core.errors import require_secret
from agent_platform.core.interfaces.llm.config import GenerationConfig
from agent_platform.core.interfaces.llm.response import (
    LLMResponse,
    StreamChunk,
    ToolCallDelta,
)
from agent_platform.core.schemas import model_schema
from agent_platform.core.schemas.message import Prompt
from agent_platform.core.schemas.token import TokenUsage
from agent_platform.integrations.credentials import GoogleCredentials
from agent_platform.integrations.llm._base import NativeLLMProvider
from agent_platform.integrations.llm._finish_reason import to_finish_reason
from agent_platform.integrations.llm.google.config import GoogleGenerationConfig
from agent_platform.integrations.llm.google.mappers import (
    from_native_response,
    to_native_config,
    to_native_contents,
    usage_from_native,
)

if TYPE_CHECKING:
    from agent_platform.core.interfaces.llm.tool_spec import ToolSpec


class GoogleLLM(
    NativeLLMProvider[
        GoogleGenerationConfig,
        genai.Client,
        genai.Client,
        types.GenerateContentResponse,
    ]
):
    _provider_name = "google"
    _missing_api_key_message = "Google API key is required but was not provided"
    # The first of the names `GoogleCredentials` reads.
    _api_key_env = "GOOGLE_API_KEY"
    _config_cls = GoogleGenerationConfig

    def __init__(
        self,
        credentials: GoogleCredentials | None = None,
        client_options: ClientOptions | None = None,
        *,
        model: str = "",
        options: Mapping[str, Any] | None = None,
    ) -> None:
        self._credentials = resolve_credentials(credentials, GoogleCredentials)
        self._client_options = resolve_client_options(client_options)
        self._bind(model, options)

    def _tool_to_schema(self, tool: ToolSpec) -> types.Tool:
        return types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name=tool.name,
                    description=tool.description,
                    parameters_json_schema=model_schema(tool.input_schema),
                )
            ]
        )

    def _client(self, config: GoogleGenerationConfig) -> genai.Client:
        api_key = require_secret(
            self._credentials.api_key, self._missing_api_key_message
        )
        return genai.Client(
            api_key=api_key.get_secret_value(),
            http_options=types.HttpOptions(timeout=int(self._timeout(config) * 1000)),
        )

    def _is_transient(self, exc: Exception) -> bool:
        if isinstance(exc, httpx.TransportError):
            return True
        if _AIOHTTP_CONNECTION_ERROR is not None and isinstance(
            exc, _AIOHTTP_CONNECTION_ERROR
        ):
            return True
        return super()._is_transient(exc)

    def _status_code(self, exc: Exception) -> int | None:
        if isinstance(exc, genai_errors.APIError):
            return exc.code
        return None

    def _is_timeout(self, exc: Exception) -> bool:
        return isinstance(exc, httpx.TimeoutException) or super()._is_timeout(exc)

    def _async_client(self, config: GoogleGenerationConfig) -> genai.Client:
        # Single client class, no sync/async split (like Mistral): async calls
        # go through `client.aio.models.*`, sync through `client.models.*`.
        return self._client(config)

    def _sync_client(self, config: GoogleGenerationConfig) -> genai.Client:
        return self._client(config)

    def _invoke_sync(
        self,
        client: genai.Client,
        prompt: Prompt,
        config: GoogleGenerationConfig,
        tools: Sequence[ToolSpec] | None,
    ) -> types.GenerateContentResponse:
        system, contents = to_native_contents(prompt)
        native_config = to_native_config(config, system, tools, self._tool_to_schema)
        return client.models.generate_content(
            model=config.model,
            contents=contents,
            config=native_config,
        )

    async def _invoke_async(
        self,
        client: genai.Client,
        prompt: Prompt,
        config: GoogleGenerationConfig,
        tools: Sequence[ToolSpec] | None,
    ) -> types.GenerateContentResponse:
        system, contents = to_native_contents(prompt)
        native_config = to_native_config(config, system, tools, self._tool_to_schema)
        return await client.aio.models.generate_content(
            model=config.model,
            contents=contents,
            config=native_config,
        )

    def _from_native(
        self, response: types.GenerateContentResponse, model: str
    ) -> LLMResponse:
        return from_native_response(response, model)

    async def _stream(
        self,
        prompt: Prompt,
        config: GenerationConfig | None = None,
        tools: Sequence[ToolSpec] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        resolved = self._resolve(config)
        client = self._async_client(resolved)
        system, contents = to_native_contents(prompt)
        native_config = to_native_config(resolved, system, tools, self._tool_to_schema)

        with self._observe(resolved) as call:
            # Every chunk repeats the usage so far (the whole prompt, the
            # candidates generated up to it), so only the last one counts.
            usage: TokenUsage | None = None
            raw_finish_reason: object = None
            tool_call_count = 0
            served_model: str | None = None
            events = await client.aio.models.generate_content_stream(
                model=resolved.model,
                contents=contents,
                config=native_config,
            )
            # Read each chunk's usage before yielding its parts, so a stream
            # that stops early still records what was billed so far.
            finished = False
            try:
                async for chunk in events:
                    served_model = served_model or chunk.model_version
                    if chunk.usage_metadata is not None:
                        usage = usage_from_native(chunk.usage_metadata)
                    if not chunk.candidates:
                        continue
                    candidate = chunk.candidates[0]
                    if candidate.finish_reason is not None:
                        raw_finish_reason = candidate.finish_reason
                    content = candidate.content
                    for part in (content.parts if content else None) or []:
                        if part.text and not part.thought:
                            yield StreamChunk(delta=part.text)
                        if part.function_call:
                            fc = part.function_call
                            # Gemini emits each function call whole in one
                            # chunk (no argument fragmentation like OpenAI/
                            # Anthropic), and has no native call id, so the
                            # index counts calls across the whole stream.
                            yield StreamChunk(
                                delta="",
                                tool_call_deltas=[
                                    ToolCallDelta(
                                        index=tool_call_count,
                                        id=fc.id or uuid4().hex,
                                        name=fc.name,
                                        arguments_delta=json.dumps(dict(fc.args or {})),
                                    )
                                ],
                            )
                            tool_call_count += 1

                finished = True
                yield self._end_stream(
                    call,
                    usage,
                    to_finish_reason(raw_finish_reason),
                    served_model or resolved.model,
                )
            finally:
                if not finished:
                    self._record_unfinished_stream(usage, resolved)
