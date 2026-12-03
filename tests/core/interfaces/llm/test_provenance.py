import hashlib

import pytest
from pydantic import BaseModel, ValidationError

from agent_platform.core.errors import ConfigError
from agent_platform.core.errors import ValidationError as PlatformValidationError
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
from agent_platform.core.interfaces.llm.response import LLMResponse, ResponseFormat
from agent_platform.core.schemas.document import AudioDocument, ImageDocument
from agent_platform.core.schemas.message import (
    AudioBlock,
    ImageBlock,
    Prompt,
    TextBlock,
    ToolCall,
    ToolResult,
    UserMessage,
)
from agent_platform.core.schemas.token import TokenUsage
from agent_platform.integrations.llm.ollama.config import OllamaGenerationConfig
from tests.helpers import make_fake_llm_response

# Pinned on purpose: if this changes, stored Call Records stop replaying.
# Change the canonical form only together with a new hash scheme version.
GOLDEN_REQUEST_DIGEST = (
    "sha256:d2a6b486b96b5880df2e782d51021c2857e3a74ac530df62551ea3769a230ccd"
)


class _SearchArgs(BaseModel):
    query: str


class _Tool:
    def __init__(self, description: str = "search", schema=_SearchArgs) -> None:
        self.name = "search"
        self.description = description
        self.input_schema = schema


_DIGEST = "a" * 64
_OTHER_DIGEST = "b" * 64


def _pinned(
    version: str = "model-2025-01-01", weights_digest: str | None = None
) -> PinnedModel:
    return PinnedModel(version=version, weights_digest=weights_digest)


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

    def test_weights_digest_defaults_to_none(self):
        assert _pinned().weights_digest is None

    def test_accepts_a_64_hex_weights_digest(self):
        assert _pinned(weights_digest=_DIGEST).weights_digest == _DIGEST

    @pytest.mark.parametrize(
        "digest", ["a80c4f17acd5", f"sha256:{_DIGEST}", _DIGEST.upper(), ""]
    )
    def test_rejects_a_weights_digest_that_is_not_64_lowercase_hex(self, digest):
        with pytest.raises(ValidationError):
            _pinned(weights_digest=digest)

    def test_ignores_the_date_fields_a_0_2_0_pin_carried(self):
        pinned = PinnedModel.model_validate(
            {
                "version": "m-1",
                "training_cutoff": "2024-06-01",
                "release_date": "2025-01-01",
            }
        )

        assert pinned == PinnedModel(version="m-1")
        assert "training_cutoff" not in pinned.model_dump()


class TestRequestHash:
    def test_stable_across_identical_prompts(self):
        first = _hash(Prompt.build(system="s", user="hello"))
        second = _hash(Prompt.build(system="s", user="hello"))

        assert first == second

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

        assert response_hash(response).startswith("sha256:")


class TestHashSchemeV1:
    def test_digest_is_prefixed_hex_sha256(self):
        digest = _hash()

        assert digest.startswith("sha256:")
        assert len(digest.removeprefix("sha256:")) == 64

    def test_matches_hand_written_canonical_json(self):
        prompt = Prompt(messages=[UserMessage(content="hi")])
        config = GenerationConfig(model="m", temperature=0.5, max_tokens=10, seed=7)
        expected = (
            '{"config":{"max_tokens":"10","model":"m","response_format":"text",'
            '"seed":"7","temperature":"0.5"},'
            '"messages":[{"content":"hi","role":"user"}],"tools":[]}'
        )

        assert request_hash(prompt, config, None) == (
            "sha256:" + hashlib.sha256(expected.encode("utf-8")).hexdigest()
        )

    def test_numbers_become_strings_and_booleans_stay(self):
        prompt = Prompt.build(user="hi").add_assistant(
            "",
            tool_calls=[
                ToolCall(
                    id="c1",
                    name="search",
                    arguments={"limit": 3, "score": 0.25, "exact": True},
                )
            ],
        )

        payload = canonical_request(prompt, GenerationConfig(temperature=0.5), None)

        assert payload["config"]["temperature"] == "0.5"
        assert payload["messages"][1]["tool_calls"][0]["arguments"] == {
            "limit": "3",
            "score": "0.25",
            "exact": True,
        }

    @pytest.mark.parametrize("value", [float("nan"), float("inf")])
    def test_non_finite_number_is_rejected(self, value):
        with pytest.raises(PlatformValidationError, match="finite"):
            _hash(config=GenerationConfig(model="m", temperature=value))

    def test_unset_optional_config_field_leaves_hash_unchanged(self):
        class ExtendedConfig(GenerationConfig):
            new_knob: int | None = None
            new_list: list[str] = []

        assert _hash(config=ExtendedConfig(model="m")) == _hash(
            config=GenerationConfig(model="m")
        )
        assert _hash(config=ExtendedConfig(model="m", new_knob=1)) != _hash(
            config=GenerationConfig(model="m")
        )

    def test_unset_optional_message_field_is_omitted(self):
        payload = canonical_request(Prompt.build(user="hi"), GenerationConfig(), None)

        assert payload["messages"][0] == {"content": "hi", "role": "user"}

    def test_golden_digest_is_stable(self):
        image = ImageDocument(content=b"\x89PNG\x00\xff", source="a.png")
        prompt = (
            Prompt.build(
                system="You classify headlines.",
                user_blocks=[TextBlock(text="Classify: é"), ImageBlock(image=image)],
            )
            .add_assistant(
                "",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="search",
                        arguments={"query": "q", "limit": 3, "w": 0.1, "x": None},
                    )
                ],
            )
            .add_tool_result(
                ToolResult(tool_call_id="call_1", name="search", content="r")
            )
        )
        config = GenerationConfig(
            model="model-2025-01-01",
            extra_params={"logprobs": True},
            temperature=0.0,
            max_tokens=256,
            top_p=0.9,
            top_k=40,
            stop_sequences=["\n\n"],
            seed=42,
            frequency_penalty=0.1,
            presence_penalty=-0.2,
            response_format=ResponseFormat.JSON_SCHEMA,
            json_schema={"type": "object", "properties": {"n": {"minimum": 0}}},
            reasoning_effort="low",
            parallel_tool_calls=False,
        )

        assert request_hash(prompt, config, [_Tool()]) == GOLDEN_REQUEST_DIGEST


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


class TestResolvePinnedConfigWithWeightsDigest:
    def _pin(self) -> PinnedModel:
        return _pinned(weights_digest=_DIGEST)

    def test_no_config_raises_instead_of_dropping_the_pin(self):
        with pytest.raises(ConfigError, match="expected_digest"):
            resolve_pinned_config(None, self._pin())

    def test_a_config_that_cannot_check_weights_raises(self):
        with pytest.raises(ConfigError, match="expected_digest"):
            resolve_pinned_config(
                GenerationConfig(model="model-2025-01-01"), self._pin()
            )

    def test_a_different_expected_digest_raises(self):
        config = OllamaGenerationConfig(
            model="model-2025-01-01", expected_digest=_OTHER_DIGEST
        )

        with pytest.raises(ConfigError, match="expected_digest"):
            resolve_pinned_config(config, self._pin())

    def test_an_empty_model_with_a_different_digest_raises(self):
        config = OllamaGenerationConfig(expected_digest=_OTHER_DIGEST)

        with pytest.raises(ConfigError, match="expected_digest"):
            resolve_pinned_config(config, self._pin())

    def test_a_matching_digest_passes(self):
        config = OllamaGenerationConfig(
            model="model-2025-01-01", expected_digest=_DIGEST
        )

        assert resolve_pinned_config(config, self._pin()) is config

    def test_a_matching_digest_with_an_empty_model_fills_the_model(self):
        config = OllamaGenerationConfig(expected_digest=_DIGEST)

        resolved = resolve_pinned_config(config, self._pin())

        assert resolved.model == "model-2025-01-01"

    def test_without_a_digest_pin_the_config_digest_is_not_checked(self):
        config = OllamaGenerationConfig(
            model="model-2025-01-01", expected_digest=_OTHER_DIGEST
        )

        assert resolve_pinned_config(config, _pinned()) is config


class TestExpectedDigestInTheRequest:
    def test_an_ollama_config_puts_expected_digest_in_the_canonical_request(self):
        config = OllamaGenerationConfig(model="m", expected_digest=_DIGEST)

        canonical = canonical_request(Prompt.build(user="hi"), config, None)

        assert canonical["config"]["expected_digest"] == _DIGEST

    def test_a_different_digest_changes_the_request_hash(self):
        prompt = Prompt.build(user="hi")

        assert _hash(
            prompt, OllamaGenerationConfig(model="m", expected_digest=_DIGEST)
        ) != _hash(
            prompt, OllamaGenerationConfig(model="m", expected_digest=_OTHER_DIGEST)
        )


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


class TestCallRecord:
    def _record(self) -> CallRecord:
        prompt = Prompt.build(user="hi")
        config = GenerationConfig(model="m", temperature=0.7)
        response = make_fake_llm_response(
            "yo", tool_calls=[{"id": "c1", "name": "f", "args": {"p": 0.5}}]
        )
        return CallRecord(
            pinned=_pinned(),
            request_hash=request_hash(prompt, config, None),
            request=canonical_request(prompt, config, None),
            response_hash=response_hash(response),
            response=response,
        )

    def test_defaults_to_scheme_v1(self):
        assert self._record().hash_scheme == "v1"

    def test_rejects_unknown_scheme(self):
        with pytest.raises(ValidationError):
            CallRecord.model_validate(
                {**self._record().model_dump(), "hash_scheme": "v0"}
            )

    def test_stays_intact_after_json_round_trip(self):
        record = self._record()

        restored = CallRecord.model_validate_json(record.model_dump_json())

        assert restored.is_intact()
        assert restored.request_hash == record.request_hash

    def test_a_record_without_weights_digest_still_validates_and_is_intact(self):
        payload = self._record().model_dump(mode="json")
        del payload["pinned"]["weights_digest"]

        restored = CallRecord.model_validate(payload)

        assert restored.pinned.weights_digest is None
        assert restored.is_intact()

    def test_the_weights_digest_is_not_part_of_the_hashes(self):
        record = self._record()
        pinned = record.pinned.model_copy(update={"weights_digest": _DIGEST})

        with_digest = record.model_copy(update={"pinned": pinned})

        assert with_digest.is_intact()
        assert with_digest.request_hash == record.request_hash

    def test_edited_request_is_not_intact(self):
        record = self._record()
        edited = record.model_copy(
            update={"request": {**record.request, "tools": ["x"]}}
        )

        assert not edited.is_intact()
