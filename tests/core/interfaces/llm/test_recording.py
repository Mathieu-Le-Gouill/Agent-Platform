from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_platform.core.errors import ConfigError
from agent_platform.core.interfaces.llm.config import GenerationConfig
from agent_platform.core.interfaces.llm.errors import LLMServedModelMismatchError
from agent_platform.core.interfaces.llm.provenance import (
    CallRecord,
    PinnedModel,
    request_hash,
    response_hash,
)
from agent_platform.core.interfaces.llm.recording import RecordingLLMProvider
from agent_platform.core.schemas.message import Prompt
from agent_platform.integrations.llm.ollama.config import OllamaGenerationConfig
from tests.helpers import make_fake_llm_response

PINNED = PinnedModel(version="model-2025-01-01")


def _served(model: str = PINNED.version):
    return make_fake_llm_response("answer").model_copy(update={"model": model})


@pytest.fixture
def inner() -> MagicMock:
    provider = MagicMock()
    provider.generate.return_value = _served()
    provider.agenerate = AsyncMock(return_value=_served())
    return provider


@pytest.fixture
def recorder() -> MagicMock:
    rec = MagicMock()
    rec.arecord = AsyncMock()
    return rec


@pytest.fixture
def prompt() -> Prompt:
    return Prompt.build(user="hi")


class TestGenerate:
    def test_records_then_returns_response(self, inner, recorder, prompt):
        llm = RecordingLLMProvider(inner, PINNED, recorder)

        response = llm.generate(prompt)

        assert response.message.text == "answer"
        used_config = inner.generate.call_args.args[1]
        assert used_config.model == PINNED.version
        record: CallRecord = recorder.record.call_args.args[0]
        assert record.pinned == PINNED
        assert record.request_hash == request_hash(
            prompt, GenerationConfig(model=PINNED.version), None
        )
        assert record.response_hash == response_hash(response)
        assert record.response == response

    def test_recorder_failure_propagates(self, inner, recorder, prompt):
        recorder.record.side_effect = OSError("disk full")
        llm = RecordingLLMProvider(inner, PINNED, recorder)

        with pytest.raises(OSError, match="disk full"):
            llm.generate(prompt)

        inner.generate.assert_called_once()

    def test_inner_failure_records_nothing(self, inner, recorder, prompt):
        inner.generate.side_effect = RuntimeError("boom")
        llm = RecordingLLMProvider(inner, PINNED, recorder)

        with pytest.raises(RuntimeError, match="boom"):
            llm.generate(prompt)

        recorder.record.assert_not_called()

    def test_served_model_differing_from_pin_raises_and_records_nothing(
        self, inner, recorder, prompt
    ):
        inner.generate.return_value = _served("model-2025-02-02")
        llm = RecordingLLMProvider(inner, PINNED, recorder)

        with pytest.raises(LLMServedModelMismatchError) as exc:
            llm.generate(prompt)

        assert exc.value.retryable is False
        assert PINNED.version in str(exc.value)
        assert "model-2025-02-02" in str(exc.value)
        recorder.record.assert_not_called()

    def test_model_mismatch_raises_before_calling_inner(self, inner, recorder, prompt):
        llm = RecordingLLMProvider(inner, PINNED, recorder)

        with pytest.raises(ConfigError):
            llm.generate(prompt, GenerationConfig(model="other"))

        inner.generate.assert_not_called()
        recorder.record.assert_not_called()


class TestWeightsDigestPin:
    _DIGEST = "c" * 64

    def _pinned(self) -> PinnedModel:
        return PINNED.model_copy(update={"weights_digest": self._DIGEST})

    async def test_the_record_carries_the_digest_in_request_and_pin(
        self, inner, recorder, prompt
    ):
        llm = RecordingLLMProvider(inner, self._pinned(), recorder)

        await llm.agenerate(
            prompt,
            OllamaGenerationConfig(expected_digest=self._DIGEST),
        )

        record = recorder.arecord.await_args.args[0]
        assert record.request["config"]["expected_digest"] == self._DIGEST
        assert record.pinned.weights_digest == self._DIGEST
        assert record.is_intact()

    async def test_a_digest_pin_without_a_config_calls_nothing(
        self, inner, recorder, prompt
    ):
        llm = RecordingLLMProvider(inner, self._pinned(), recorder)

        with pytest.raises(ConfigError, match="expected_digest"):
            await llm.agenerate(prompt)

        inner.agenerate.assert_not_called()
        recorder.arecord.assert_not_called()


class TestAgenerate:
    async def test_records_then_returns_response(self, inner, recorder, prompt):
        llm = RecordingLLMProvider(inner, PINNED, recorder)

        response = await llm.agenerate(prompt)

        assert response.message.text == "answer"
        assert inner.agenerate.call_args.args[1].model == PINNED.version
        record: CallRecord = recorder.arecord.call_args.args[0]
        assert record.response == response
        recorder.record.assert_not_called()

    async def test_recorder_failure_propagates(self, inner, recorder, prompt):
        recorder.arecord.side_effect = OSError("disk full")
        llm = RecordingLLMProvider(inner, PINNED, recorder)

        with pytest.raises(OSError, match="disk full"):
            await llm.agenerate(prompt)

        inner.agenerate.assert_awaited_once()

    async def test_inner_failure_records_nothing(self, inner, recorder, prompt):
        inner.agenerate.side_effect = RuntimeError("boom")
        llm = RecordingLLMProvider(inner, PINNED, recorder)

        with pytest.raises(RuntimeError, match="boom"):
            await llm.agenerate(prompt)

        recorder.arecord.assert_not_called()

    async def test_served_model_differing_from_pin_raises_and_records_nothing(
        self, inner, recorder, prompt
    ):
        inner.agenerate.return_value = _served("model-2025-02-02")
        llm = RecordingLLMProvider(inner, PINNED, recorder)

        with pytest.raises(LLMServedModelMismatchError, match="model-2025-02-02"):
            await llm.agenerate(prompt)

        recorder.arecord.assert_not_called()

    async def test_model_mismatch_raises_before_calling_inner(
        self, inner, recorder, prompt
    ):
        llm = RecordingLLMProvider(inner, PINNED, recorder)

        with pytest.raises(ConfigError):
            await llm.agenerate(prompt, GenerationConfig(model="other"))

        inner.agenerate.assert_not_called()


class TestStream:
    def test_refused(self, inner, recorder, prompt):
        llm = RecordingLLMProvider(inner, PINNED, recorder)

        with pytest.raises(ConfigError, match="streaming is not recorded"):
            llm.stream(prompt)

        inner.stream.assert_not_called()
