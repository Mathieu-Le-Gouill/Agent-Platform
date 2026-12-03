from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_platform.core.errors import ConfigError
from agent_platform.core.interfaces.llm.config import GenerationConfig
from agent_platform.core.interfaces.llm.errors import LLMReplayMissError
from agent_platform.core.interfaces.llm.provenance import (
    CallRecord,
    InMemoryCallRecords,
    PinnedModel,
    request_hash,
    response_hash,
)
from agent_platform.core.interfaces.llm.recording import RecordingLLMProvider
from agent_platform.core.interfaces.llm.replay import ReplayLLMProvider
from agent_platform.core.schemas.message import AssistantMessage, Prompt
from agent_platform.integrations.llm.ollama.config import OllamaGenerationConfig
from tests.helpers import make_fake_llm_response

PINNED = PinnedModel(version="model-2025-01-01")


def _recorded(records: InMemoryCallRecords) -> None:
    inner = MagicMock()
    served = make_fake_llm_response("answer").model_copy(
        update={"model": PINNED.version}
    )
    inner.generate.return_value = served
    inner.agenerate = AsyncMock(return_value=served)
    llm = RecordingLLMProvider(inner, PINNED, records)
    llm.generate(Prompt.build(system="s", user="hi"))


def _stored(records: InMemoryCallRecords) -> CallRecord:
    key = request_hash(
        Prompt.build(system="s", user="hi"),
        GenerationConfig(model=PINNED.version),
        None,
    )
    record = records.get(key)
    assert record is not None
    return record


@pytest.fixture
def records() -> InMemoryCallRecords:
    store = InMemoryCallRecords()
    _recorded(store)
    return store


class TestReplay:
    def test_returns_recorded_response_for_identical_fresh_prompt(self, records):
        replay = ReplayLLMProvider(records, PINNED)

        response = replay.generate(Prompt.build(system="s", user="hi"))

        assert response.message.text == "answer"
        assert response.model == PINNED.version

    async def test_async_replay(self, records):
        replay = ReplayLLMProvider(records, PINNED)

        response = await replay.agenerate(Prompt.build(system="s", user="hi"))

        assert response.message.text == "answer"

    def test_explicit_matching_config_replays(self, records):
        replay = ReplayLLMProvider(records, PINNED)

        response = replay.generate(
            Prompt.build(system="s", user="hi"),
            GenerationConfig(model=PINNED.version, timeout=3.0),
        )

        assert response.message.text == "answer"

    def test_miss_raises_non_retryable(self, records):
        replay = ReplayLLMProvider(records, PINNED)

        with pytest.raises(LLMReplayMissError) as exc:
            replay.generate(Prompt.build(system="s", user="different"))

        assert exc.value.retryable is False

    async def test_async_miss_raises(self, records):
        replay = ReplayLLMProvider(records, PINNED)

        with pytest.raises(LLMReplayMissError):
            await replay.agenerate(Prompt.build(user="other"))

    def test_tampered_response_raises(self, records):
        record = _stored(records)
        tampered = record.model_copy(
            update={
                "response": record.response.model_copy(
                    update={"message": AssistantMessage(content="forged")}
                )
            }
        )
        replay = ReplayLLMProvider(InMemoryCallRecords([tampered]), PINNED)

        with pytest.raises(LLMReplayMissError, match="hashes"):
            replay.generate(Prompt.build(system="s", user="hi"))

    def test_tampered_stored_request_raises(self, records):
        record = _stored(records)
        tampered = record.model_copy(
            update={"request": {**record.request, "tools": [{"name": "forged"}]}}
        )
        replay = ReplayLLMProvider(InMemoryCallRecords([tampered]), PINNED)

        with pytest.raises(LLMReplayMissError, match="hashes"):
            replay.generate(Prompt.build(system="s", user="hi"))

    def test_record_under_wrong_request_hash_raises(self, records):
        record = _stored(records)
        wrong = record.model_copy(update={"request_hash": "0" * 64})
        source = MagicMock()
        source.get.return_value = wrong
        replay = ReplayLLMProvider(source, PINNED)

        with pytest.raises(LLMReplayMissError, match="request"):
            replay.generate(Prompt.build(system="s", user="hi"))

    def test_record_from_other_pinned_version_raises(self, records):
        other = PinnedModel(version="model-2025-06-01")
        replay = ReplayLLMProvider(records, other)

        with pytest.raises(ConfigError):
            replay.generate(
                Prompt.build(system="s", user="hi"),
                GenerationConfig(model=PINNED.version),
            )

    def test_record_pinned_version_mismatch_raises(self, records):
        record = _stored(records)
        relabelled = record.model_copy(
            update={
                "pinned": PinnedModel(version="model-2024-01-01"),
            }
        )
        source = MagicMock()
        source.get.return_value = relabelled
        replay = ReplayLLMProvider(source, PINNED)

        with pytest.raises(LLMReplayMissError, match="pinned"):
            replay.generate(Prompt.build(system="s", user="hi"))

    def test_record_with_another_weights_digest_raises(self):
        config = OllamaGenerationConfig(expected_digest="b" * 64)
        inner = MagicMock()
        inner.generate.return_value = make_fake_llm_response("answer").model_copy(
            update={"model": PINNED.version}
        )
        recorder = MagicMock()
        RecordingLLMProvider(
            inner, PINNED.model_copy(update={"weights_digest": "b" * 64}), recorder
        ).generate(Prompt.build(system="s", user="hi"), config)
        record = recorder.record.call_args.args[0]
        relabelled = record.model_copy(
            update={
                "pinned": record.pinned.model_copy(update={"weights_digest": "a" * 64})
            }
        )
        source = MagicMock()
        source.get.return_value = relabelled
        replay = ReplayLLMProvider(
            source, PINNED.model_copy(update={"weights_digest": "b" * 64})
        )

        with pytest.raises(LLMReplayMissError, match="weights"):
            replay.generate(Prompt.build(system="s", user="hi"), config)

    def test_record_without_a_weights_digest_is_refused_under_a_digest_pin(self):
        digest_pin = PINNED.model_copy(update={"weights_digest": "a" * 64})
        config = OllamaGenerationConfig(model=PINNED.version, expected_digest="a" * 64)
        inner = MagicMock()
        inner.generate.return_value = make_fake_llm_response("answer").model_copy(
            update={"model": PINNED.version}
        )
        store = InMemoryCallRecords()
        RecordingLLMProvider(inner, PINNED, store).generate(
            Prompt.build(system="s", user="hi"), config
        )
        replay = ReplayLLMProvider(store, digest_pin)

        with pytest.raises(LLMReplayMissError, match="weights"):
            replay.generate(Prompt.build(system="s", user="hi"), config)

    def test_old_record_without_the_field_replays_under_a_pin_without_a_digest(
        self, records
    ):
        payload = _stored(records).model_dump(mode="json")
        del payload["pinned"]["weights_digest"]
        old = CallRecord.model_validate(payload)
        replay = ReplayLLMProvider(InMemoryCallRecords([old]), PINNED)

        response = replay.generate(Prompt.build(system="s", user="hi"))

        assert response.message.text == "answer"

    def test_a_0_2_0_record_with_the_date_fields_still_replays(self, records):
        payload = _stored(records).model_dump(mode="json")
        payload["pinned"]["training_cutoff"] = "2024-06-01"
        payload["pinned"]["release_date"] = "2025-01-01"
        old = CallRecord.model_validate(payload)
        replay = ReplayLLMProvider(InMemoryCallRecords([old]), PINNED)

        response = replay.generate(Prompt.build(system="s", user="hi"))

        assert response.message.text == "answer"

    def test_record_served_model_differing_from_pin_raises(self, records):
        record = _stored(records)
        other = record.response.model_copy(update={"model": "model-2025-02-02"})
        mismatched = CallRecord(
            pinned=record.pinned,
            request_hash=record.request_hash,
            request=record.request,
            response_hash=response_hash(other),
            response=other,
        )
        replay = ReplayLLMProvider(InMemoryCallRecords([mismatched]), PINNED)

        with pytest.raises(LLMReplayMissError) as exc:
            replay.generate(Prompt.build(system="s", user="hi"))

        assert exc.value.retryable is False
        assert "model-2025-02-02" in str(exc.value)
        assert PINNED.version in str(exc.value)

    def test_stream_refused(self, records):
        replay = ReplayLLMProvider(records, PINNED)

        with pytest.raises(ConfigError, match="streaming"):
            replay.stream(Prompt.build(user="hi"))
