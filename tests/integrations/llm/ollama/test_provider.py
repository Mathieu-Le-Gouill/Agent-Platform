from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from ollama import ResponseError
from pydantic import BaseModel
from pydantic import ValidationError as PydanticValidationError

from agent_platform.agents.tools.base import Tool
from agent_platform.core.credentials import ClientOptions
from agent_platform.core.errors import ConfigError, ProviderError
from agent_platform.core.interfaces.llm.errors import LLMServedModelMismatchError
from agent_platform.core.interfaces.llm.response import ResponseFormat
from agent_platform.core.schemas.document import AudioDocument, ImageDocument
from agent_platform.core.schemas.enums import AudioFormat, FinishReason, ImageFormat
from agent_platform.core.schemas.message import (
    AssistantMessage,
    AudioBlock,
    ImageBlock,
    Prompt,
    SystemMessage,
    TextBlock,
    ToolCall,
    ToolMessage,
    ToolResult,
    UserMessage,
)
from agent_platform.core.schemas.token import TokenUsage
from agent_platform.integrations.credentials import OllamaCredentials
from agent_platform.integrations.llm.ollama.config import OllamaGenerationConfig
from agent_platform.integrations.llm.ollama.mappers import (
    from_native_response as _from_native_response,
)
from agent_platform.integrations.llm.ollama.mappers import (
    message_content as _message_content,
)
from agent_platform.integrations.llm.ollama.mappers import (
    to_native_messages as _to_native_messages,
)
from agent_platform.integrations.llm.ollama.mappers import (
    to_native_params as _to_native_params,
)
from agent_platform.integrations.llm.ollama.provider import OllamaLLM


def _tool_call(name: str, arguments: dict) -> SimpleNamespace:
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))


def _response(
    content: str | None,
    tool_calls: list[SimpleNamespace] | None = None,
    prompt_eval_count: int = 0,
    eval_count: int = 0,
    done_reason: str | None = "stop",
    model: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        model=model,
        message=SimpleNamespace(content=content, tool_calls=tool_calls),
        done_reason=done_reason,
        prompt_eval_count=prompt_eval_count,
        eval_count=eval_count,
    )


class TestMessageContent:
    def test_plain_string_content(self):
        content, images = _message_content(UserMessage(content="hi there"))
        assert content == "hi there"
        assert images == []

    def test_text_and_image_blocks(self):
        msg = UserMessage(
            content=[
                TextBlock(text="describe this"),
                ImageBlock(image="https://x/y.png"),
            ]
        )
        content, images = _message_content(msg)
        assert content == "describe this"
        assert images == ["https://x/y.png"]

    def test_data_url_image_is_sent_as_raw_base64(self):
        msg = UserMessage(content=[ImageBlock(image="data:image/png;base64,iVBORw0K")])
        _, images = _message_content(msg)
        assert images == ["iVBORw0K"]

    def test_image_document_base64(self):
        doc = ImageDocument(content=b"\x89PNG", format=ImageFormat.PNG)
        msg = UserMessage(content=[ImageBlock(image=doc)])
        _, images = _message_content(msg)
        assert len(images) == 1
        assert images[0]

    def test_audio_block_unsupported(self):
        doc = AudioDocument(content=b"RIFF....", format=AudioFormat.WAV)
        msg = UserMessage(content=[AudioBlock(audio=doc)])
        with pytest.raises(ProviderError, match="does not support audio"):
            _message_content(msg)


class TestToNative:
    def test_system_message(self):
        prompt = Prompt(messages=[SystemMessage(content="Be helpful.")])
        result = _to_native_messages(prompt)
        assert result == [{"role": "system", "content": "Be helpful."}]

    def test_user_message(self):
        prompt = Prompt(messages=[UserMessage(content="Hello")])
        result = _to_native_messages(prompt)
        assert result == [{"role": "user", "content": "Hello"}]

    def test_assistant_message_without_tool_calls(self):
        prompt = Prompt(messages=[AssistantMessage(content="Hi there!")])
        result = _to_native_messages(prompt)
        assert result == [{"role": "assistant", "content": "Hi there!"}]

    def test_assistant_message_with_tool_calls(self):
        prompt = Prompt().add_assistant(
            "",
            tool_calls=[
                ToolCall(id="call_1", name="get_weather", arguments={"loc": "Paris"})
            ],
        )
        result = _to_native_messages(prompt)
        assert result[0]["tool_calls"] == [
            {"function": {"name": "get_weather", "arguments": {"loc": "Paris"}}}
        ]

    def test_tool_message(self):
        prompt = Prompt(
            messages=[
                ToolMessage(
                    result=ToolResult(
                        tool_call_id="call_123",
                        name="get_weather",
                        content='{"temp": 72}',
                    )
                )
            ]
        )
        result = _to_native_messages(prompt)
        assert result == [
            {"role": "tool", "content": '{"temp": 72}', "tool_name": "get_weather"}
        ]

    def test_user_message_with_images(self):
        prompt = Prompt().add_user_content(
            [TextBlock(text="what is this?"), ImageBlock(image="https://x/y.png")]
        )
        result = _to_native_messages(prompt)
        assert result == [
            {
                "role": "user",
                "content": "what is this?",
                "images": ["https://x/y.png"],
            }
        ]

    def test_system_message_with_images(self):
        prompt = Prompt(
            messages=[
                SystemMessage(
                    content=[
                        TextBlock(text="context"),
                        ImageBlock(image="https://x/y.png"),
                    ]
                )
            ]
        )
        result = _to_native_messages(prompt)
        assert result[0]["images"] == ["https://x/y.png"]

    def test_assistant_message_with_images(self):
        prompt = Prompt(
            messages=[
                AssistantMessage(
                    content=[
                        TextBlock(text="here"),
                        ImageBlock(image="https://x/y.png"),
                    ]
                )
            ]
        )
        result = _to_native_messages(prompt)
        assert result[0]["images"] == ["https://x/y.png"]

    def test_empty_prompt(self):
        assert _to_native_messages(Prompt(messages=[])) == []


class TestToNativeParams:
    def test_default_config(self):
        cfg = OllamaGenerationConfig()
        result = _to_native_params(cfg)
        assert result == {"options": {}}

    def test_unsupported_generic_fields_warn_and_are_not_sent(self, caplog):
        cfg = OllamaGenerationConfig(reasoning_effort="low", parallel_tool_calls=True)
        with caplog.at_level("WARNING"):
            result = _to_native_params(cfg, has_tools=True)
        assert result == {"options": {}}
        assert "reasoning_effort is ignored" in caplog.text
        assert "parallel_tool_calls is ignored" in caplog.text

    def test_parallel_tool_calls_without_tools_does_not_warn(self, caplog):
        cfg = OllamaGenerationConfig(parallel_tool_calls=True)
        with caplog.at_level("WARNING"):
            _to_native_params(cfg)
        assert caplog.text == ""

    def test_with_fields(self):
        cfg = OllamaGenerationConfig(
            temperature=0.5,
            max_tokens=500,
            top_p=0.95,
            top_k=40,
            seed=99,
            stop_sequences=["stop"],
        )
        result = _to_native_params(cfg)
        options = result["options"]
        assert options["temperature"] == 0.5
        assert options["num_predict"] == 500
        assert options["top_p"] == 0.95
        assert options["top_k"] == 40
        assert options["seed"] == 99
        assert options["stop"] == ["stop"]

    def test_frequency_penalty_is_not_remapped_to_repeat_penalty(self):
        cfg = OllamaGenerationConfig(frequency_penalty=0.3)
        result = _to_native_params(cfg)
        assert "repeat_penalty" not in result["options"]

    def test_repeat_penalty_native_field(self):
        cfg = OllamaGenerationConfig(repeat_penalty=1.2)
        result = _to_native_params(cfg)
        assert result["options"]["repeat_penalty"] == 1.2

    def test_mirostat_fields(self):
        cfg = OllamaGenerationConfig(mirostat=2, mirostat_tau=5.0, mirostat_eta=0.1)
        result = _to_native_params(cfg)
        assert result["options"]["mirostat"] == 2
        assert result["options"]["mirostat_tau"] == 5.0
        assert result["options"]["mirostat_eta"] == 0.1

    def test_num_ctx_field(self):
        cfg = OllamaGenerationConfig(num_ctx=4096)
        result = _to_native_params(cfg)
        assert result["options"]["num_ctx"] == 4096

    def test_optional_fields_omitted_when_unset(self):
        cfg = OllamaGenerationConfig()
        result = _to_native_params(cfg)
        for key in (
            "repeat_penalty",
            "mirostat",
            "mirostat_tau",
            "mirostat_eta",
            "num_ctx",
        ):
            assert key not in result["options"]

    def test_response_format_json(self):
        cfg = OllamaGenerationConfig(response_format=ResponseFormat.JSON)
        result = _to_native_params(cfg)
        assert result["format"] == "json"

    def test_response_format_json_schema(self):
        schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
        cfg = OllamaGenerationConfig(
            response_format=ResponseFormat.JSON_SCHEMA, json_schema=schema
        )
        result = _to_native_params(cfg)
        assert result["format"] == schema

    def test_json_schema_missing_raises(self):
        cfg = OllamaGenerationConfig(
            response_format=ResponseFormat.JSON_SCHEMA, json_schema=None
        )
        with pytest.raises(ValueError, match="json_schema is required"):
            _to_native_params(cfg)

    def test_extra_params_applied(self):
        cfg = OllamaGenerationConfig(extra_params={"think": True})
        result = _to_native_params(cfg)
        assert result["think"] is True


class TestFromNative:
    def test_model_is_the_one_the_vendor_served(self):
        response = _response("Hi", model="llama3.2:3b-instruct")
        result = _from_native_response(response, model="llama3.2")
        assert result.model == "llama3.2:3b-instruct"

    @pytest.mark.parametrize("served", [None, ""])
    def test_model_falls_back_to_requested_without_a_served_id(self, served):
        response = _response("Hi", model=served)
        result = _from_native_response(response, model="llama3.2")
        assert result.model == "llama3.2"

    def test_simple_message(self):
        response = _response("Hello world", prompt_eval_count=1, eval_count=2)
        result = _from_native_response(response, model="llama3.2")
        assert result.message.content == "Hello world"
        assert result.message.tool_calls == []
        assert result.model == "llama3.2"
        assert result.finish_reason == FinishReason.STOP
        assert result.usage.input_tokens == 1
        assert result.usage.output_tokens == 2

    def test_with_tool_calls_generates_id(self):
        response = _response(
            None, tool_calls=[_tool_call("get_weather", {"location": "Paris"})]
        )
        result = _from_native_response(response, model="llama3.2")
        tc = result.message.tool_calls[0]
        assert tc.id
        assert tc.name == "get_weather"
        assert tc.arguments == {"location": "Paris"}

    def test_no_tool_calls(self):
        response = _response("Hi")
        result = _from_native_response(response, model="llama3.2")
        assert result.message.tool_calls == []


class TestOllamaLLMConstruction:
    def test_construct(self):
        provider = OllamaLLM(OllamaCredentials())
        assert hasattr(provider, "_credentials")

    def test_the_bound_model_and_options_resolve_into_the_provider_config(self):
        provider = OllamaLLM(model="llama3.2", options={"seed": 4})
        cfg = provider._resolve(None)
        assert isinstance(cfg, OllamaGenerationConfig)
        assert (cfg.model, cfg.seed) == ("llama3.2", 4)

    def test_tool_to_schema(self):
        class _Input(BaseModel):
            query: str

        class _SchemaTool(Tool):
            name = "test_tool"
            description = "A test tool"
            input_schema = _Input

            async def run(self, **kwargs):
                return "ok"

        provider = OllamaLLM()
        schema = provider._tool_to_schema(_SchemaTool())
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "test_tool"

    def test_no_credential_needed(self):
        provider = OllamaLLM(OllamaCredentials())
        cfg = OllamaGenerationConfig(model="llama3")
        client = provider._async_client(cfg)
        assert client is not None

    def test_client_kwargs_default_timeout(self):
        provider = OllamaLLM()
        kwargs = provider._client_kwargs(OllamaGenerationConfig())
        assert kwargs["timeout"] == 120.0

    def test_client_kwargs_default_host_falls_back_to_localhost(self):
        provider = OllamaLLM()
        kwargs = provider._client_kwargs(OllamaGenerationConfig())
        assert kwargs["host"] == "http://localhost:11434"

    def test_client_kwargs_explicit_host(self):
        provider = OllamaLLM(
            client_options=ClientOptions(base_url="http://custom-ollama:1234")
        )
        kwargs = provider._client_kwargs(OllamaGenerationConfig())
        assert kwargs["host"] == "http://custom-ollama:1234"

    def test_client_kwargs_explicit_timeout(self):
        provider = OllamaLLM()
        kwargs = provider._client_kwargs(OllamaGenerationConfig(timeout=30.0))
        assert kwargs["timeout"] == 30.0

    def test_max_retries_default(self):
        provider = OllamaLLM()
        assert provider._max_retries(OllamaGenerationConfig()) == 3

    def test_max_retries_explicit(self):
        provider = OllamaLLM()
        cfg = OllamaGenerationConfig(max_retries=5)
        assert provider._max_retries(cfg) == 5

    def test_generate_client_makes_no_transport_retries(self):
        provider = OllamaLLM()
        client = provider._async_client(OllamaGenerationConfig(max_retries=2))
        assert client._client._transport._pool._retries == 0

    def test_sync_generate_client_makes_no_transport_retries(self):
        provider = OllamaLLM()
        client = provider._sync_client(OllamaGenerationConfig(max_retries=4))
        assert client._client._transport._pool._retries == 0

    def test_stream_client_wires_max_retries_into_transport(self):
        provider = OllamaLLM()
        client = provider._stream_client(OllamaGenerationConfig(max_retries=2))
        assert client._client._transport._pool._retries == 2

    @pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
    def test_a_client_error_is_not_transient(self, status):
        provider = OllamaLLM()
        assert provider._is_transient(ResponseError("bad", status)) is False

    @pytest.mark.parametrize("status", [408, 409, 429, 500, 503])
    def test_a_temporary_status_is_transient(self, status):
        provider = OllamaLLM()
        assert provider._is_transient(ResponseError("busy", status)) is True

    def test_a_timeout_or_connection_error_is_transient(self):
        provider = OllamaLLM()

        assert provider._is_transient(httpx.ReadTimeout("slow"))
        assert provider._is_transient(httpx.ConnectError("down"))
        assert provider._is_transient(ConnectionError("down"))
        assert provider._is_transient(ValueError("other")) is False


class TestOllamaLLMGenerate:
    def test_sync_generate(self, mocker):
        mock_client_cls = mocker.patch(
            "agent_platform.integrations.llm.ollama.provider.Client"
        )
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.chat.return_value = _response("Sync hello")

        provider = OllamaLLM()
        prompt = Prompt(messages=[UserMessage(content="Hi")])
        config = OllamaGenerationConfig(model="llama3.2")
        result = provider.generate(prompt, config=config)

        assert result.message.content == "Sync hello"
        mock_client.chat.assert_called_once()

    def test_sync_generate_with_tools(self, mocker):
        class _Input(BaseModel):
            query: str

        class _SchemaTool(Tool):
            name = "search"
            description = "search tool"
            input_schema = _Input

            async def run(self, **kwargs):
                return "ok"

        mock_client_cls = mocker.patch(
            "agent_platform.integrations.llm.ollama.provider.Client"
        )
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.chat.return_value = _response("ok")

        provider = OllamaLLM()
        prompt = Prompt(messages=[UserMessage(content="Hi")])
        config = OllamaGenerationConfig(model="llama3.2")
        provider.generate(prompt, config=config, tools=[_SchemaTool()])

        _, kwargs = mock_client.chat.call_args
        assert kwargs["tools"][0]["function"]["name"] == "search"

    async def test_agenerate(self, mocker):
        mock_client_cls = mocker.patch(
            "agent_platform.integrations.llm.ollama.provider.AsyncClient"
        )
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.chat = AsyncMock(return_value=_response("Async hello"))

        provider = OllamaLLM()
        prompt = Prompt(messages=[UserMessage(content="Hi")])
        config = OllamaGenerationConfig(model="llama3.2")
        result = await provider.agenerate(prompt, config=config)

        assert result.message.content == "Async hello"

    async def test_agenerate_with_tools(self, mocker):
        class _Input(BaseModel):
            query: str

        class _SchemaTool(Tool):
            name = "search"
            description = "search tool"
            input_schema = _Input

            async def run(self, **kwargs):
                return "ok"

        mock_client_cls = mocker.patch(
            "agent_platform.integrations.llm.ollama.provider.AsyncClient"
        )
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.chat = AsyncMock(return_value=_response("ok"))

        provider = OllamaLLM()
        prompt = Prompt(messages=[UserMessage(content="Hi")])
        config = OllamaGenerationConfig(model="llama3.2")
        await provider.agenerate(prompt, config=config, tools=[_SchemaTool()])

        _, kwargs = mock_client.chat.call_args
        assert kwargs["tools"][0]["function"]["name"] == "search"

    async def test_agenerate_retries_transient_failure_then_succeeds(
        self, mocker, no_retry_sleep
    ):
        mock_client_cls = mocker.patch(
            "agent_platform.integrations.llm.ollama.provider.AsyncClient"
        )
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        calls = {"n": 0}

        async def flaky(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] < 2:
                raise ConnectionError("transient")
            return _response("ok")

        mock_client.chat = flaky

        provider = OllamaLLM()
        prompt = Prompt(messages=[UserMessage(content="Hi")])
        result = await provider.agenerate(
            prompt, config=OllamaGenerationConfig(model="llama3.2")
        )
        assert calls["n"] == 2
        assert result.message.content == "ok"

    async def test_agenerate_translates_permanent_failure(self, mocker, no_retry_sleep):
        mock_client_cls = mocker.patch(
            "agent_platform.integrations.llm.ollama.provider.AsyncClient"
        )
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        async def always_fails(*args, **kwargs):
            raise ConnectionError("boom")

        mock_client.chat = always_fails

        provider = OllamaLLM()
        prompt = Prompt(messages=[UserMessage(content="Hi")])
        with pytest.raises(ProviderError) as caught:
            await provider.agenerate(
                prompt, config=OllamaGenerationConfig(model="llama3.2")
            )
        assert caught.value.code == "provider_unavailable"


class TestOllamaLLMStream:
    async def _stream_models(self, mocker, served: list[str | None]):
        mock_client_cls = mocker.patch(
            "agent_platform.integrations.llm.ollama.provider.AsyncClient"
        )
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        chunks = [
            SimpleNamespace(
                model=m,
                message=SimpleNamespace(content="x", tool_calls=None),
                done=False,
            )
            for m in served
        ]

        async def _gen():
            for chunk in chunks:
                yield chunk

        mock_client.chat = AsyncMock(return_value=_gen())
        provider = OllamaLLM()
        prompt = Prompt(messages=[UserMessage(content="Hi")])
        config = OllamaGenerationConfig(model="llama3.2")
        return [c.model async for c in provider.stream(prompt, config=config)]

    async def test_the_final_chunk_alone_carries_the_first_served_model(self, mocker):
        models = await self._stream_models(mocker, [None, "llama3.2:3b", "later"])

        assert models == [None, None, None, "llama3.2:3b"]

    async def test_the_final_chunk_falls_back_to_the_requested_model(self, mocker):
        models = await self._stream_models(mocker, [None, ""])

        assert models == [None, None, "llama3.2"]

    async def test_stream_yields_text_and_usage(self, mocker):
        mock_client_cls = mocker.patch(
            "agent_platform.integrations.llm.ollama.provider.AsyncClient"
        )
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        chunks = [
            SimpleNamespace(
                model=None,
                message=SimpleNamespace(content="Hello", tool_calls=None),
                done=False,
            ),
            SimpleNamespace(
                model=None,
                message=SimpleNamespace(content=" World", tool_calls=None),
                done=False,
            ),
            SimpleNamespace(
                model=None,
                message=None,
                done=True,
                done_reason="length",
                prompt_eval_count=5,
                eval_count=10,
            ),
        ]

        async def _gen():
            for chunk in chunks:
                yield chunk

        mock_client.chat = AsyncMock(return_value=_gen())

        provider = OllamaLLM()
        prompt = Prompt(messages=[UserMessage(content="Hi")])
        config = OllamaGenerationConfig(model="llama3.2")
        results = [c async for c in provider.stream(prompt, config=config)]

        assert [c.delta for c in results] == ["Hello", " World", ""]
        assert [c.usage for c in results if c.usage is not None] == [
            TokenUsage(input_tokens=5, output_tokens=10)
        ]
        assert results[-1].finish_reason == FinishReason.LENGTH

    async def test_stream_with_no_chunks(self, mocker):
        mock_client_cls = mocker.patch(
            "agent_platform.integrations.llm.ollama.provider.AsyncClient"
        )
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        async def _gen():
            if False:
                yield

        mock_client.chat = AsyncMock(return_value=_gen())

        provider = OllamaLLM()
        prompt = Prompt(messages=[UserMessage(content="Hi")])
        config = OllamaGenerationConfig(model="llama3.2")
        results = [c async for c in provider.stream(prompt, config=config)]

        assert len(results) == 1
        assert results[0].delta == ""
        assert results[0].usage == TokenUsage()
        assert results[0].finish_reason == FinishReason.UNKNOWN

    async def test_stream_with_tools_yields_tool_call_deltas(self, mocker):
        class _Input(BaseModel):
            query: str

        class _SchemaTool(Tool):
            name = "search"
            description = "search tool"
            input_schema = _Input

            async def run(self, **kwargs):
                return "ok"

        mock_client_cls = mocker.patch(
            "agent_platform.integrations.llm.ollama.provider.AsyncClient"
        )
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        chunks = [
            SimpleNamespace(
                model=None,
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[_tool_call("search", {"query": "hi"})],
                ),
                done=False,
            ),
            SimpleNamespace(
                model=None,
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[_tool_call("lookup", {"query": "ho"})],
                ),
                done=False,
            ),
            SimpleNamespace(
                model=None,
                message=None,
                done=True,
                done_reason="stop",
                prompt_eval_count=1,
                eval_count=1,
            ),
        ]

        async def _gen():
            for chunk in chunks:
                yield chunk

        mock_client.chat = AsyncMock(return_value=_gen())

        provider = OllamaLLM()
        prompt = Prompt(messages=[UserMessage(content="Hi")])
        config = OllamaGenerationConfig(model="llama3.2")
        results = [
            c
            async for c in provider.stream(prompt, config=config, tools=[_SchemaTool()])
        ]

        _, kwargs = mock_client.chat.call_args
        assert kwargs["tools"][0]["function"]["name"] == "search"

        deltas = [d for c in results for d in c.tool_call_deltas]
        assert deltas[0].name == "search"
        assert deltas[0].arguments_delta == '{"query": "hi"}'
        # Each call arrives in its own chunk; indices must not restart at 0.
        assert [(d.index, d.name) for d in deltas] == [(0, "search"), (1, "lookup")]


_DIGEST = "a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72"
_OTHER_DIGEST = "0a8c266910232fd3291e71e5ba1e058cc5af9d411192cf88b6d30e92b6e73163"


def _tags(*entries: tuple[str, str]) -> SimpleNamespace:
    return SimpleNamespace(
        models=[SimpleNamespace(model=name, digest=digest) for name, digest in entries]
    )


class TestExpectedDigest:
    @pytest.fixture
    def async_client(self, mocker):
        client = MagicMock()
        client.chat = AsyncMock(return_value=_response("ok"))
        client.list = AsyncMock(return_value=_tags(("llama3.2:latest", _DIGEST)))
        mocker.patch(
            "agent_platform.integrations.llm.ollama.provider.AsyncClient",
            return_value=client,
        )
        return client

    @staticmethod
    def _config(model: str = "llama3.2", digest: str | None = _DIGEST):
        return OllamaGenerationConfig(model=model, expected_digest=digest)

    async def test_a_weights_swap_after_a_verified_call_fails_the_next_call(
        self, async_client
    ):
        prompt = Prompt(messages=[UserMessage(content="Hi")])
        provider = OllamaLLM()
        await provider.agenerate(prompt, config=self._config())
        async_client.list.return_value = _tags(("llama3.2:latest", _OTHER_DIGEST))

        with pytest.raises(LLMServedModelMismatchError, match="digest"):
            await provider.agenerate(prompt, config=self._config())

        async_client.chat.assert_awaited_once()

    async def test_a_mismatched_digest_fails_closed_before_any_call(self, async_client):
        prompt = Prompt(messages=[UserMessage(content="Hi")])

        with pytest.raises(LLMServedModelMismatchError, match="digest") as caught:
            await OllamaLLM().agenerate(
                prompt, config=self._config(digest=_OTHER_DIGEST)
            )

        assert caught.value.code == "llm_model_digest_mismatch"
        async_client.chat.assert_not_called()
        async_client.list.assert_awaited_once()

    async def test_a_digest_mismatch_is_not_retried(self, async_client, no_retry_sleep):
        async_client.list.return_value = _tags(("llama3.2:latest", _OTHER_DIGEST))
        config = self._config().model_copy(update={"max_retries": 3})

        with pytest.raises(LLMServedModelMismatchError) as caught:
            await OllamaLLM().agenerate(
                Prompt(messages=[UserMessage(content="Hi")]), config=config
            )

        assert caught.value.retryable is False
        async_client.list.assert_awaited_once()
        async_client.chat.assert_not_called()

    def test_sync_digest_mismatch_is_not_retried(self, mocker, no_retry_sleep):
        client = MagicMock()
        client.list.return_value = _tags(("llama3.2:latest", _OTHER_DIGEST))
        mocker.patch(
            "agent_platform.integrations.llm.ollama.provider.Client",
            return_value=client,
        )
        config = self._config().model_copy(update={"max_retries": 3})

        with pytest.raises(LLMServedModelMismatchError):
            OllamaLLM().generate(
                Prompt(messages=[UserMessage(content="Hi")]), config=config
            )

        client.list.assert_called_once()

    @pytest.mark.parametrize(
        ("listing", "code", "error"),
        [
            (
                _tags(("llama3.2:latest", _OTHER_DIGEST)),
                "llm_model_digest_mismatch",
                LLMServedModelMismatchError,
            ),
            (_tags(), "llm_model_not_found", ConfigError),
        ],
    )
    async def test_the_error_never_echoes_a_credentialed_base_url(
        self, async_client, listing, code, error
    ):
        async_client.list.return_value = listing
        provider = OllamaLLM(
            client_options=ClientOptions(base_url="http://user:s3cret@ollama:11434")
        )

        with pytest.raises(error) as caught:
            await provider.agenerate(
                Prompt(messages=[UserMessage(content="Hi")]), config=self._config()
            )

        assert caught.value.code == code
        assert "s3cret" not in str(caught.value)
        assert "ollama:11434" not in str(caught.value)

    async def test_a_model_missing_from_the_server_fails_closed(self, async_client):
        prompt = Prompt(messages=[UserMessage(content="Hi")])

        with pytest.raises(ConfigError, match="not found"):
            await OllamaLLM().agenerate(prompt, config=self._config(model="mistral"))

        async_client.chat.assert_not_called()

    async def test_an_explicit_tag_must_match_the_listed_tag(self, async_client):
        async_client.list.return_value = _tags(
            ("llama3.2:latest", _OTHER_DIGEST), ("llama3.2:3b", _DIGEST)
        )
        prompt = Prompt(messages=[UserMessage(content="Hi")])

        await OllamaLLM().agenerate(prompt, config=self._config(model="llama3.2:3b"))

        async_client.chat.assert_awaited_once()

    async def test_a_registry_port_is_not_mistaken_for_a_tag(self, async_client):
        async_client.list.return_value = _tags(
            ("localhost:5000/llama3.2:latest", _DIGEST)
        )
        prompt = Prompt(messages=[UserMessage(content="Hi")])

        await OllamaLLM().agenerate(
            prompt, config=self._config(model="localhost:5000/llama3.2")
        )

        async_client.chat.assert_awaited_once()

    async def test_without_an_expected_digest_the_server_is_not_listed(
        self, async_client
    ):
        prompt = Prompt(messages=[UserMessage(content="Hi")])

        await OllamaLLM().agenerate(prompt, config=self._config(digest=None))

        async_client.list.assert_not_called()

    async def test_a_digest_bound_as_an_option_is_checked(self, async_client):
        provider = OllamaLLM(
            model="llama3.2", options={"expected_digest": _OTHER_DIGEST}
        )

        with pytest.raises(LLMServedModelMismatchError):
            await provider.agenerate(Prompt(messages=[UserMessage(content="Hi")]))

    def test_sync_generate_runs_when_the_digest_matches(self, mocker):
        client = MagicMock()
        client.list.return_value = _tags(("llama3.2:latest", _DIGEST))
        client.chat.return_value = _response("ok")
        mocker.patch(
            "agent_platform.integrations.llm.ollama.provider.Client",
            return_value=client,
        )

        result = OllamaLLM().generate(
            Prompt(messages=[UserMessage(content="Hi")]), config=self._config()
        )

        assert result.message.content == "ok"
        client.list.assert_called_once()

    def test_sync_generate_checks_the_digest(self, mocker):
        client = MagicMock()
        client.list.return_value = _tags(("llama3.2:latest", _OTHER_DIGEST))
        mocker.patch(
            "agent_platform.integrations.llm.ollama.provider.Client",
            return_value=client,
        )

        with pytest.raises(LLMServedModelMismatchError) as caught:
            OllamaLLM().generate(
                Prompt(messages=[UserMessage(content="Hi")]), config=self._config()
            )

        assert caught.value.code == "llm_model_digest_mismatch"
        client.chat.assert_not_called()

    async def test_stream_checks_the_digest(self, async_client):
        async_client.list.return_value = _tags(("llama3.2:latest", _OTHER_DIGEST))
        prompt = Prompt(messages=[UserMessage(content="Hi")])

        with pytest.raises(LLMServedModelMismatchError) as caught:
            async for _ in OllamaLLM().stream(prompt, config=self._config()):
                pass

        assert caught.value.code == "llm_model_digest_mismatch"
        async_client.chat.assert_not_called()

    @pytest.mark.parametrize(
        "digest", ["a80c4f17acd5", f"sha256:{_DIGEST}", _DIGEST.upper()]
    )
    def test_the_config_rejects_a_digest_that_is_not_64_lowercase_hex(self, digest):
        with pytest.raises(PydanticValidationError):
            OllamaGenerationConfig(model="llama3.2", expected_digest=digest)

    def test_the_digest_is_not_sent_to_the_server(self):
        params = _to_native_params(self._config())

        assert "expected_digest" not in str(params)
