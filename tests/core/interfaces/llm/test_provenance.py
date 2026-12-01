from datetime import date

import pytest
from pydantic import BaseModel, ValidationError

from agent_platform.core.errors import ConfigError
from agent_platform.core.interfaces.llm.config import GenerationConfig
from agent_platform.core.interfaces.llm.provenance import (
    CallRecord,
    InMemoryCallRecords,
    PinnedModel,
    canonical_request,
    request_hash,
    resolve_pinned_config,
    response_hash,
)
from agent_platform.core.interfaces.llm.response import LLMResponse
from agent_platform.core.schemas.document import AudioDocument, ImageDocument
from agent_platform.core.schemas.message import (
    AudioBlock,
    ImageBlock,
    Prompt,
    TextBlock,
)
from agent_platform.core.schemas.token import TokenUsage
from tests.helpers import make_fake_llm_response


class _SearchArgs(BaseModel):
    query: str


class _Tool:
    def __init__(self, description: str = "search", schema=_SearchArgs) -> None:
        self.name = "search"
        self.description = description
        self.input_schema = schema


def _pinned(version: str = "model-2025-01-01") -> PinnedModel:
    return PinnedModel(
        version=version,
        training_cutoff=date(2024, 6, 1),
        release_date=date(2025, 1, 1),
    )


def _hash(
    prompt: Prompt | None = None,
    config: GenerationConfig | None = None,
    tools=None,
) -> str:
    return request_hash(
        prompt or Prompt.build(system="s", user="hello"),
        config or GenerationConfig(model="m"),
        tools,
    )


class TestPinnedModel:
    def test_accepts_dated_version(self):
        assert _pinned().version == "model-2025-01-01"

    @pytest.mark.parametrize("version", ["gpt-latest", "LATEST", "claude-Latest-1"])
    def test_rejects_alias(self, version):
        with pytest.raises(ValidationError, match="alias"):
            _pinned(version)

    @pytest.mark.parametrize("version", ["", "   "])
    def test_rejects_empty_version(self, version):
        with pytest.raises(ValidationError):
            _pinned(version)

    def test_rejects_cutoff_after_release(self):
        with pytest.raises(ValidationError, match="training_cutoff"):
            PinnedModel(
                version="m-1",
                training_cutoff=date(2025, 2, 1),
                release_date=date(2025, 1, 1),
            )


class TestRequestHash:
    def test_stable_across_identical_prompts(self):
        first = _hash(Prompt.build(system="s", user="hello"))
        second = _hash(Prompt.build(system="s", user="hello"))

        assert first == second
        assert len(first) == 64

    def test_changes_with_text(self):
        assert _hash(Prompt.build(user="a")) != _hash(Prompt.build(user="b"))

    def test_changes_with_tool_schema(self):
        class Other(BaseModel):
            query: str
            limit: int = 3

        assert _hash(tools=[_Tool()]) != _hash(tools=[_Tool(schema=Other)])

    def test_changes_with_tool_description(self):
        assert _hash(tools=[_Tool("a")]) != _hash(tools=[_Tool("b")])

    def test_no_tools_equals_empty_tools(self):
        assert _hash(tools=None) == _hash(tools=[])

    def test_changes_with_sampling_param(self):
        assert _hash(config=GenerationConfig(model="m", temperature=0.0)) != _hash(
            config=GenerationConfig(model="m", temperature=0.7)
        )

    def test_changes_with_model(self):
        assert _hash(config=GenerationConfig(model="a")) != _hash(
            config=GenerationConfig(model="b")
        )

    def test_ignores_transport_settings(self):
        assert _hash(config=GenerationConfig(model="m")) == _hash(
            config=GenerationConfig(model="m", timeout=5.0, max_retries=2)
        )

    def test_ignores_message_metadata(self):
        with_meta = Prompt.build(user="hello").add_assistant(
            "ok", metadata={"trace": "x"}
        )
        without = Prompt.build(user="hello").add_assistant("ok")

        assert _hash(with_meta) == _hash(without)

    def test_image_bytes_change_hash_but_id_and_source_do_not(self):
        def prompt(content: bytes, source: str) -> Prompt:
            image = ImageDocument(content=content, source=source)
            return Prompt.build(
                user_blocks=[TextBlock(text="look"), ImageBlock(image=image)]
            )

        base = _hash(prompt(b"\xff\xfe\x00", "a.png"))

        assert base == _hash(prompt(b"\xff\xfe\x00", "other/b.png"))
        assert base != _hash(prompt(b"\xff\xfe\x01", "a.png"))

    def test_audio_id_and_source_ignored(self):
        def prompt(source: str) -> Prompt:
            audio = AudioDocument(content=b"\x00\x01", source=source)
            return Prompt.build(user_blocks=[AudioBlock(audio=audio)])

        assert _hash(prompt("a.wav")) == _hash(prompt("b.wav"))

    def test_canonical_request_drops_generated_fields(self):
        payload = canonical_request(Prompt.build(user="hi"), GenerationConfig(), None)

        message = payload["messages"][0]
        assert "id" not in message
        assert "created_at" not in message
        assert payload["tools"] == []


class TestResponseHash:
    def test_ignores_latency_usage_and_response_id(self):
        base = make_fake_llm_response("hi")
        other = base.model_copy(
            update={
                "latency_ms": 99.0,
                "usage": TokenUsage(input_tokens=1, output_tokens=1),
                "response_id": "resp_1",
            }
        )

        assert response_hash(base) == response_hash(other)

    def test_changes_with_text(self):
        assert response_hash(make_fake_llm_response("a")) != response_hash(
            make_fake_llm_response("b")
        )

    def test_ignores_message_identity(self):
        assert response_hash(make_fake_llm_response("a")) == response_hash(
            make_fake_llm_response("a")
        )

    def test_handles_missing_message(self):
        response = LLMResponse(
            message=None, usage=TokenUsage(input_tokens=0, output_tokens=0), model="m"
        )

        assert len(response_hash(response)) == 64


class TestResolvePinnedConfig:
    def test_none_builds_config_with_pinned_version(self):
        resolved = resolve_pinned_config(None, _pinned())

        assert resolved.model == "model-2025-01-01"

    def test_empty_model_is_filled_and_other_fields_kept(self):
        resolved = resolve_pinned_config(GenerationConfig(temperature=0.3), _pinned())

        assert resolved.model == "model-2025-01-01"
        assert resolved.temperature == 0.3

    def test_matching_model_is_unchanged(self):
        config = GenerationConfig(model="model-2025-01-01")

        assert resolve_pinned_config(config, _pinned()) is config

    def test_other_model_raises_naming_both(self):
        with pytest.raises(ConfigError, match="model-x") as exc:
            resolve_pinned_config(GenerationConfig(model="model-x"), _pinned())

        assert "model-2025-01-01" in str(exc.value)


class TestInMemoryCallRecords:
    def _record(self) -> CallRecord:
        prompt = Prompt.build(user="hi")
        config = GenerationConfig(model="m")
        response = make_fake_llm_response("yo")
        return CallRecord(
            pinned=_pinned(),
            request_hash=request_hash(prompt, config, None),
            request=canonical_request(prompt, config, None),
            response_hash=response_hash(response),
            response=response,
        )

    def test_round_trip(self):
        record = self._record()
        records = InMemoryCallRecords()

        records.record(record)

        assert records.get(record.request_hash) == record

    async def test_async_record(self):
        record = self._record()
        records = InMemoryCallRecords()

        await records.arecord(record)

        assert records.get(record.request_hash) == record

    def test_unknown_hash_returns_none(self):
        assert InMemoryCallRecords().get("nope") is None

    def test_constructor_accepts_records(self):
        record = self._record()

        assert InMemoryCallRecords([record]).get(record.request_hash) == record
