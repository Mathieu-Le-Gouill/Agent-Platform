from datetime import date
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_platform.core.errors import ConfigError
from agent_platform.core.interfaces.llm.config import GenerationConfig
from agent_platform.core.interfaces.llm.provenance import (
    CallRecord,
    PinnedModel,
    request_hash,
    response_hash,
)
from agent_platform.core.interfaces.llm.recording import RecordingLLMProvider
from agent_platform.core.schemas.message import Prompt
from tests.helpers import make_fake_llm_response

PINNED = PinnedModel(
    version="model-2025-01-01",
    training_cutoff=date(2024, 6, 1),
    release_date=date(2025, 1, 1),
)


@pytest.fixture
def inner() -> MagicMock:
    provider = MagicMock()
    provider.generate.return_value = make_fake_llm_response("answer")
    provider.agenerate = AsyncMock(return_value=make_fake_llm_response("answer"))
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

    def test_model_mismatch_raises_before_calling_inner(self, inner, recorder, prompt):
        llm = RecordingLLMProvider(inner, PINNED, recorder)

        with pytest.raises(ConfigError):
            llm.generate(prompt, GenerationConfig(model="other"))

        inner.generate.assert_not_called()
        recorder.record.assert_not_called()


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
