from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from huggingface_hub.errors import HfHubHTTPError, InferenceTimeoutError
from pydantic import BaseModel, SecretStr

from agent_platform.agents.tools.base import Tool
from agent_platform.core.errors import MissingCredentialError, ProviderError
from agent_platform.core.interfaces.llm.response import ResponseFormat
from agent_platform.core.schemas.document import AudioDocument, ImageDocument
from agent_platform.core.schemas.enums import AudioFormat, FinishReason, ImageFormat
from agent_platform.core.schemas.message import (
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
from agent_platform.integrations.credentials import HuggingFaceCredentials
from agent_platform.integrations.llm.huggingface.config import (
    HuggingFaceGenerationConfig,
)
from agent_platform.integrations.llm.huggingface.mappers import (
    block_to_native as _block_to_native,
)
from agent_platform.integrations.llm.huggingface.mappers import (
    from_native_response as _from_native_response,
)
from agent_platform.integrations.llm.huggingface.mappers import (
    to_native_messages as _to_native_messages,
)
from agent_platform.integrations.llm.huggingface.mappers import (
    to_native_params as _to_native_params,
)
from agent_platform.integrations.llm.huggingface.provider import HuggingFaceLLM
from tests.helpers import (
    make_chat_completion,
    make_chat_completion_chunk,
    make_chat_tool_call,
)


def _creds(key: str = "hf_test") -> HuggingFaceCredentials:
    return HuggingFaceCredentials(api_key=SecretStr(key))


class TestBlockToNative:
    def test_text_block(self):
        assert _block_to_native(TextBlock(text="hello")) == {
            "type": "text",
            "text": "hello",
        }

    def test_image_block_url(self):
        result = _block_to_native(ImageBlock(image="https://example.com/a.png"))
        assert result == {
            "type": "image_url",
            "image_url": {"url": "https://example.com/a.png"},
        }

    def test_image_block_document_base64(self):
        doc = ImageDocument(content=b"\x89PNG", format=ImageFormat.PNG)
        result = _block_to_native(ImageBlock(image=doc))
        assert result["image_url"]["url"].startswith("data:image/png;base64,")

    def test_image_block_unknown_format_falls_back_to_png(self):
        doc = ImageDocument(content=b"\x89PNG")
        result = _block_to_native(ImageBlock(image=doc))
        assert result["image_url"]["url"].startswith("data:image/png;base64,")

    def test_audio_block_unsupported(self):
        doc = AudioDocument(content=b"RIFF....", format=AudioFormat.WAV)
        with pytest.raises(ProviderError, match="does not support audio"):
            _block_to_native(AudioBlock(audio=doc))


class TestToNative:
    def test_system_message(self):
        prompt = Prompt(messages=[SystemMessage(content="Be helpful.")])
        result = _to_native_messages(prompt)
        assert result == [{"role": "system", "content": "Be helpful."}]

    def test_user_message(self):
        prompt = Prompt(messages=[UserMessage(content="Hello")])
        result = _to_native_messages(prompt)
        assert result == [{"role": "user", "content": "Hello"}]

    def test_assistant_message_with_tool_calls(self):
        prompt = Prompt().add_assistant(
            "",
            tool_calls=[
                ToolCall(id="call_1", name="get_weather", arguments={"loc": "Paris"})
            ],
        )
        result = _to_native_messages(prompt)
        assert result[0]["tool_calls"] == [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"loc": "Paris"}'},
            }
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
            {
                "role": "tool",
                "content": '{"temp": 72}',
                "tool_call_id": "call_123",
            }
        ]

    def test_multimodal_user_message(self):
        prompt = Prompt().add_user_content(
            [TextBlock(text="what is this?"), ImageBlock(image="https://x/y.png")]
        )
        result = _to_native_messages(prompt)
        assert result[0]["content"] == [
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": "https://x/y.png"}},
        ]

    def test_empty_prompt(self):
        assert _to_native_messages(Prompt(messages=[])) == []


class TestToNativeParams:
    def test_default_config(self):
        cfg = HuggingFaceGenerationConfig()
        result = _to_native_params(cfg)
        assert "temperature" not in result
        assert "extra_body" not in result

    def test_unsupported_generic_fields_warn_and_are_not_sent(self, caplog):
        cfg = HuggingFaceGenerationConfig(
            reasoning_effort="low", parallel_tool_calls=True
        )
        with caplog.at_level("WARNING"):
            result = _to_native_params(cfg, has_tools=True)
        assert "reasoning_effort" not in result
        assert "parallel_tool_calls" not in result
        assert "reasoning_effort is ignored" in caplog.text
        assert "parallel_tool_calls is ignored" in caplog.text

    def test_parallel_tool_calls_without_tools_does_not_warn(self, caplog):
        cfg = HuggingFaceGenerationConfig(parallel_tool_calls=True)
        with caplog.at_level("WARNING"):
            _to_native_params(cfg)
        assert caplog.text == ""

    def test_temperature_zero_is_sent(self):
        # Regression: `if config.temperature:` used to drop an explicit 0.0.
        cfg = HuggingFaceGenerationConfig(temperature=0.0)
        result = _to_native_params(cfg)
        assert result["temperature"] == 0.0

    def test_max_tokens_zero_is_sent(self):
        cfg = HuggingFaceGenerationConfig(max_tokens=0)
        result = _to_native_params(cfg)
        assert result["max_tokens"] == 0

    def test_with_fields(self):
        cfg = HuggingFaceGenerationConfig(
            temperature=0.5, max_tokens=200, top_p=0.9, stop_sequences=["stop"], seed=7
        )
        result = _to_native_params(cfg)
        assert result["temperature"] == 0.5
        assert result["max_tokens"] == 200
        assert result["top_p"] == 0.9
        assert result["stop"] == ["stop"]
        assert result["seed"] == 7

    def test_new_fields_forwarded_via_extra_body(self):
        cfg = HuggingFaceGenerationConfig(
            top_k=40,
            repetition_penalty=1.1,
            do_sample=True,
            typical_p=0.9,
            return_full_text=False,
        )
        result = _to_native_params(cfg)
        assert result["extra_body"] == {
            "top_k": 40,
            "repetition_penalty": 1.1,
            "do_sample": True,
            "typical_p": 0.9,
            "return_full_text": False,
        }

    def test_do_sample_false_is_forwarded(self):
        cfg = HuggingFaceGenerationConfig(do_sample=False)
        result = _to_native_params(cfg)
        assert result["extra_body"]["do_sample"] is False

    def test_return_full_text_false_is_forwarded(self):
        cfg = HuggingFaceGenerationConfig(return_full_text=False)
        result = _to_native_params(cfg)
        assert result["extra_body"]["return_full_text"] is False

    def test_extra_params_applied(self):
        cfg = HuggingFaceGenerationConfig(extra_params={"n": 2})
        result = _to_native_params(cfg)
        assert result["n"] == 2

    def test_frequency_penalty_forwarded(self):
        cfg = HuggingFaceGenerationConfig(frequency_penalty=0.3)
        result = _to_native_params(cfg)
        assert result["frequency_penalty"] == 0.3

    def test_presence_penalty_forwarded(self):
        cfg = HuggingFaceGenerationConfig(presence_penalty=0.4)
        result = _to_native_params(cfg)
        assert result["presence_penalty"] == 0.4

    def test_penalties_omitted_when_unset(self):
        cfg = HuggingFaceGenerationConfig()
        result = _to_native_params(cfg)
        assert "frequency_penalty" not in result
        assert "presence_penalty" not in result

    def test_response_format_json(self):
        cfg = HuggingFaceGenerationConfig(response_format=ResponseFormat.JSON)
        result = _to_native_params(cfg)
        assert result["response_format"] == {"type": "json_object"}

    def test_response_format_json_schema_missing_raises(self):
        cfg = HuggingFaceGenerationConfig(
            response_format=ResponseFormat.JSON_SCHEMA, json_schema=None
        )
        with pytest.raises(ValueError, match="json_schema is required"):
            _to_native_params(cfg)

    def test_response_format_json_schema_wires_response_format(self):
        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        cfg = HuggingFaceGenerationConfig(
            response_format=ResponseFormat.JSON_SCHEMA, json_schema=schema
        )
        result = _to_native_params(cfg)
        assert result["response_format"] == {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": schema, "strict": True},
        }

    def test_response_format_json_schema_name_comes_from_the_title(self):
        schema = {"title": "Weather Report", "type": "object", "properties": {}}
        cfg = HuggingFaceGenerationConfig(
            response_format=ResponseFormat.JSON_SCHEMA, json_schema=schema
        )
        result = _to_native_params(cfg)
        assert result["response_format"]["json_schema"]["name"] == "WeatherReport"
        assert result["response_format"]["json_schema"]["strict"] is True


class TestFromNative:
    def test_model_is_the_one_the_vendor_served(self):
        response = make_chat_completion("Hi", model="test/model-served")
        result = _from_native_response(response, model="test/model")
        assert result.model == "test/model-served"

    @pytest.mark.parametrize("served", [None, ""])
    def test_model_falls_back_to_requested_without_a_served_id(self, served):
        response = make_chat_completion("Hi", model=served)
        result = _from_native_response(response, model="test/model")
        assert result.model == "test/model"

    def test_simple_message(self):
        response = make_chat_completion(
            "Hello world", prompt_tokens=1, completion_tokens=2
        )
        result = _from_native_response(response, model="test/model")
        assert result.message.content == "Hello world"
        assert result.message.tool_calls == []
        assert result.model == "test/model"
        assert result.finish_reason == FinishReason.STOP
        assert result.usage.input_tokens == 1
        assert result.usage.output_tokens == 2

    def test_with_tool_calls(self):
        response = make_chat_completion(
            None,
            tool_calls=[
                make_chat_tool_call("call_abc", "get_weather", '{"location": "Paris"}')
            ],
        )
        result = _from_native_response(response, model="test/model")
        tc = result.message.tool_calls[0]
        assert tc.id == "call_abc"
        assert tc.name == "get_weather"
        assert tc.arguments == {"location": "Paris"}

    def test_no_tool_calls(self):
        response = make_chat_completion("Hi")
        result = _from_native_response(response, model="test/model")
        assert result.message.tool_calls == []


class TestHuggingFaceLLMConstruction:
    def test_construct(self):
        provider = HuggingFaceLLM(_creds("hf_123"))
        assert provider._credentials.api_key.get_secret_value() == "hf_123"

    def test_the_bound_model_and_options_resolve_into_the_provider_config(self):
        provider = HuggingFaceLLM(
            model="deepseek-ai/DeepSeek-R1-0528", options={"provider": "cerebras"}
        )
        cfg = provider._resolve(None)
        assert isinstance(cfg, HuggingFaceGenerationConfig)
        assert cfg.model == "deepseek-ai/DeepSeek-R1-0528"
        assert cfg.provider == "cerebras"

    def test_the_provider_defaults_to_auto(self):
        assert HuggingFaceLLM(model="m")._resolve(None).provider == "auto"

    def test_tool_to_schema(self):
        class _Input(BaseModel):
            query: str

        class _SchemaTool(Tool):
            name = "test_tool"
            description = "A test tool"
            input_schema = _Input

            async def run(self, **kwargs):
                return "ok"

        provider = HuggingFaceLLM(_creds(), model="test/model")
        schema = provider._tool_to_schema(_SchemaTool())
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "test_tool"

    def test_missing_credential_error(self):
        provider = HuggingFaceLLM()
        provider._credentials = HuggingFaceCredentials()
        cfg = HuggingFaceGenerationConfig(model="test/model")
        with pytest.raises(
            MissingCredentialError, match="Hugging Face Hub API token is required"
        ):
            provider._async_client(cfg)

    def test_client_kwargs(self, mocker):
        provider = HuggingFaceLLM(_creds(), model="test/model")
        cfg = HuggingFaceGenerationConfig(model="test/model", provider="cerebras")
        kwargs = provider._client_kwargs(cfg)
        assert kwargs["model"] == "test/model"
        assert kwargs["provider"] == "cerebras"
        assert kwargs["token"] == "hf_test"
        assert kwargs["timeout"] == 120.0

    def test_client_kwargs_explicit_timeout(self):
        provider = HuggingFaceLLM(_creds(), model="test/model")
        cfg = HuggingFaceGenerationConfig(timeout=30.0)
        kwargs = provider._client_kwargs(cfg)
        assert kwargs["timeout"] == 30.0

    @staticmethod
    def _status_error(status: int) -> HfHubHTTPError:
        response = httpx.Response(status, request=httpx.Request("POST", "http://x"))
        return HfHubHTTPError("boom", response=response)

    @pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
    def test_a_client_error_is_not_transient(self, status):
        provider = HuggingFaceLLM(_creds(), model="test/model")
        assert provider._is_transient(self._status_error(status)) is False

    @pytest.mark.parametrize("status", [408, 409, 429, 500, 503])
    def test_a_temporary_status_is_transient(self, status):
        provider = HuggingFaceLLM(_creds(), model="test/model")
        assert provider._is_transient(self._status_error(status)) is True

    def test_a_timeout_or_connection_error_is_transient(self):
        provider = HuggingFaceLLM(_creds(), model="test/model")

        assert provider._is_transient(InferenceTimeoutError("slow"))
        assert provider._is_transient(httpx.ConnectError("down"))
        assert provider._is_transient(ValueError("other")) is False


class TestHuggingFaceLLMGenerate:
    def test_sync_generate(self, mocker):
        mock_client_cls = mocker.patch(
            "agent_platform.integrations.llm.huggingface.provider.InferenceClient"
        )
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.chat_completion.return_value = make_chat_completion("Sync hello")

        provider = HuggingFaceLLM(_creds(), model="test/model")
        prompt = Prompt(messages=[UserMessage(content="Hi")])
        config = HuggingFaceGenerationConfig(model="test/model")
        result = provider.generate(prompt, config=config)

        assert result.message.content == "Sync hello"
        mock_client.chat_completion.assert_called_once()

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
            "agent_platform.integrations.llm.huggingface.provider.InferenceClient"
        )
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.chat_completion.return_value = make_chat_completion("ok")

        provider = HuggingFaceLLM(_creds(), model="test/model")
        prompt = Prompt(messages=[UserMessage(content="Hi")])
        config = HuggingFaceGenerationConfig(model="test/model")
        provider.generate(prompt, config=config, tools=[_SchemaTool()])

        _, kwargs = mock_client.chat_completion.call_args
        assert kwargs["tools"][0]["function"]["name"] == "search"

    async def test_agenerate(self, mocker):
        mock_client_cls = mocker.patch(
            "agent_platform.integrations.llm.huggingface.provider.AsyncInferenceClient"
        )
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.chat_completion = AsyncMock(
            return_value=make_chat_completion("Async hello")
        )

        provider = HuggingFaceLLM(_creds(), model="test/model")
        prompt = Prompt(messages=[UserMessage(content="Hi")])
        config = HuggingFaceGenerationConfig(model="test/model")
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
            "agent_platform.integrations.llm.huggingface.provider.AsyncInferenceClient"
        )
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.chat_completion = AsyncMock(return_value=make_chat_completion("ok"))

        provider = HuggingFaceLLM(_creds(), model="test/model")
        prompt = Prompt(messages=[UserMessage(content="Hi")])
        config = HuggingFaceGenerationConfig(model="test/model")
        await provider.agenerate(prompt, config=config, tools=[_SchemaTool()])

        _, kwargs = mock_client.chat_completion.call_args
        assert kwargs["tools"][0]["function"]["name"] == "search"

    async def test_agenerate_retries_transient_failure_then_succeeds(
        self, mocker, no_retry_sleep
    ):
        mock_client_cls = mocker.patch(
            "agent_platform.integrations.llm.huggingface.provider.AsyncInferenceClient"
        )
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        calls = {"n": 0}

        async def flaky(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] < 2:
                raise ConnectionError("transient")
            return make_chat_completion("ok")

        mock_client.chat_completion = flaky

        provider = HuggingFaceLLM(_creds(), model="test/model")
        prompt = Prompt(messages=[UserMessage(content="Hi")])
        result = await provider.agenerate(
            prompt, config=HuggingFaceGenerationConfig(model="test/model")
        )
        assert calls["n"] == 2
        assert result.message.content == "ok"

    async def test_agenerate_translates_permanent_failure(self, mocker, no_retry_sleep):
        mock_client_cls = mocker.patch(
            "agent_platform.integrations.llm.huggingface.provider.AsyncInferenceClient"
        )
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        async def always_fails(*args, **kwargs):
            raise ConnectionError("boom")

        mock_client.chat_completion = always_fails

        provider = HuggingFaceLLM(_creds(), model="test/model")
        prompt = Prompt(messages=[UserMessage(content="Hi")])
        with pytest.raises(ProviderError) as caught:
            await provider.agenerate(
                prompt, config=HuggingFaceGenerationConfig(model="test/model")
            )
        assert caught.value.code == "provider_unavailable"


class TestHuggingFaceLLMStream:
    async def _stream_models(self, mocker, served: list[str | None]):
        mock_client_cls = mocker.patch(
            "agent_platform.integrations.llm.huggingface.provider.AsyncInferenceClient"
        )
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        chunks = [make_chat_completion_chunk(content="x", model=m) for m in served]

        async def _gen():
            for chunk in chunks:
                yield chunk

        mock_client.chat_completion = AsyncMock(return_value=_gen())
        provider = HuggingFaceLLM(_creds(), model="test/model")
        prompt = Prompt(messages=[UserMessage(content="Hi")])
        config = HuggingFaceGenerationConfig(model="test/model")
        return [c.model async for c in provider.stream(prompt, config=config)]

    async def test_the_final_chunk_alone_carries_the_first_served_model(self, mocker):
        models = await self._stream_models(mocker, [None, "test/model-v2", "later"])

        assert models == [None, None, None, "test/model-v2"]

    async def test_the_final_chunk_falls_back_to_the_requested_model(self, mocker):
        models = await self._stream_models(mocker, [None, ""])

        assert models == [None, None, "test/model"]

    async def test_stream_yields_text_and_usage(self, mocker):
        mock_client_cls = mocker.patch(
            "agent_platform.integrations.llm.huggingface.provider.AsyncInferenceClient"
        )
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        chunks = [
            make_chat_completion_chunk(content="Hello"),
            make_chat_completion_chunk(content=" World", finish_reason="length"),
            SimpleNamespace(
                model=None,
                choices=[],
                usage=SimpleNamespace(prompt_tokens=5, completion_tokens=10),
            ),
        ]

        async def _gen():
            for chunk in chunks:
                yield chunk

        mock_client.chat_completion = AsyncMock(return_value=_gen())

        provider = HuggingFaceLLM(_creds(), model="test/model")
        prompt = Prompt(messages=[UserMessage(content="Hi")])
        config = HuggingFaceGenerationConfig(model="test/model")
        results = [c async for c in provider.stream(prompt, config=config)]

        _, kwargs = mock_client.chat_completion.call_args
        assert kwargs["stream_options"].include_usage is True
        assert [c.delta for c in results] == ["Hello", " World", ""]
        assert [c.usage for c in results if c.usage is not None] == [
            TokenUsage(input_tokens=5, output_tokens=10)
        ]
        assert results[-1].finish_reason == FinishReason.LENGTH

    async def test_stream_with_no_chunks(self, mocker):
        mock_client_cls = mocker.patch(
            "agent_platform.integrations.llm.huggingface.provider.AsyncInferenceClient"
        )
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        async def _gen():
            if False:
                yield

        mock_client.chat_completion = AsyncMock(return_value=_gen())

        provider = HuggingFaceLLM(_creds(), model="test/model")
        prompt = Prompt(messages=[UserMessage(content="Hi")])
        config = HuggingFaceGenerationConfig(model="test/model")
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
            "agent_platform.integrations.llm.huggingface.provider.AsyncInferenceClient"
        )
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        chunks = [
            make_chat_completion_chunk(
                tool_calls=[
                    SimpleNamespace(
                        index=0,
                        id="call_1",
                        function=SimpleNamespace(name="search", arguments=""),
                    )
                ]
            ),
            make_chat_completion_chunk(
                tool_calls=[
                    SimpleNamespace(
                        index=0,
                        id=None,
                        function=SimpleNamespace(
                            name=None, arguments='{"query": "hi"}'
                        ),
                    )
                ],
                finish_reason="tool_calls",
            ),
            SimpleNamespace(
                model=None,
                choices=[],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            ),
        ]

        async def _gen():
            for chunk in chunks:
                yield chunk

        mock_client.chat_completion = AsyncMock(return_value=_gen())

        provider = HuggingFaceLLM(_creds(), model="test/model")
        prompt = Prompt(messages=[UserMessage(content="Hi")])
        config = HuggingFaceGenerationConfig(model="test/model")
        results = [
            c
            async for c in provider.stream(prompt, config=config, tools=[_SchemaTool()])
        ]

        _, kwargs = mock_client.chat_completion.call_args
        assert kwargs["tools"][0]["function"]["name"] == "search"

        deltas = [d for c in results for d in c.tool_call_deltas]
        assert deltas[0].id == "call_1"
        assert deltas[0].name == "search"
        assert deltas[1].arguments_delta == '{"query": "hi"}'
        assert results[-1].finish_reason == FinishReason.TOOL_CALL
