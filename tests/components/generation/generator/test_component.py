import pytest

from agent_platform.components.generation.generator.component import (
    Generator,
    GeneratorInput,
)
from agent_platform.core.interfaces.llm.config import GenerationConfig
from agent_platform.core.interfaces.llm.errors import LLMGenerationError
from tests.helpers import make_fake_llm_response


class TestGenerator:
    async def test_forwards_prompt_and_config_to_backend(self, fake_llm, fake_prompt):
        response = make_fake_llm_response(content="Hi there")
        fake_llm.script(response)
        config = GenerationConfig(temperature=0.2)

        result = await Generator(fake_llm).arun(GeneratorInput(fake_prompt, config))

        assert result is response
        (call,) = fake_llm.calls
        assert call.prompt is fake_prompt
        assert call.config == GenerationConfig(model="fake-model", temperature=0.2)

    async def test_forwards_none_config(self, fake_llm, fake_prompt):
        fake_llm.script(make_fake_llm_response())

        await Generator(fake_llm).arun(GeneratorInput(fake_prompt, None))

        (call,) = fake_llm.calls
        assert call.prompt is fake_prompt
        assert call.config == GenerationConfig(model="fake-model")

    async def test_backend_error_propagates(self, fake_llm, fake_prompt):
        fake_llm.script(LLMGenerationError("boom"))

        with pytest.raises(LLMGenerationError, match="boom"):
            await Generator(fake_llm).arun(GeneratorInput(fake_prompt, None))
