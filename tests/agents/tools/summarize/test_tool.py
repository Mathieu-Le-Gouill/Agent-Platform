import pytest
from pydantic import ValidationError

from agent_platform.agents.tools import SummarizeInput, SummarizeTool, ToolError
from agent_platform.core.errors import ProviderError
from agent_platform.core.interfaces.llm.response import LLMResponse
from agent_platform.core.schemas.message import AssistantMessage
from agent_platform.core.schemas.token import TokenUsage


def _response(text: str) -> LLMResponse:
    return LLMResponse(
        message=AssistantMessage(content=text),
        usage=TokenUsage(),
        model="test-model",
    )


@pytest.fixture
def tool(fake_llm):
    return SummarizeTool(llm=fake_llm)


class TestSummarizeInput:
    def test_valid_input(self):
        inp = SummarizeInput(text="some long text")
        assert inp.text == "some long text"
        assert inp.max_words is None

    def test_empty_text_raises(self):
        with pytest.raises(ValidationError):
            SummarizeInput(text="")

    def test_max_words_must_be_positive(self):
        with pytest.raises(ValidationError):
            SummarizeInput(text="hi", max_words=0)


class TestSummarizeTool:
    def test_name_and_description(self, tool):
        assert tool.name == "summarize"
        assert tool.description

    async def test_run_success(self, tool, fake_llm):
        fake_llm.script(_response("A short summary."))
        result = await tool.run(text="some long text")
        assert result == "A short summary."
        assert len(fake_llm.calls) == 1
        prompt = fake_llm.calls[0].prompt
        assert prompt.last_user_message().text == "some long text"

    async def test_run_with_max_words_in_system_prompt(self, tool, fake_llm):
        fake_llm.script(_response("A short summary."))
        await tool.run(text="some long text", max_words=20)
        prompt = fake_llm.calls[-1].prompt
        assert "20 words" in prompt.system_prompt()

    async def test_run_provider_error_wrapped(self, tool, fake_llm):
        fake_llm.script(ProviderError("boom"))
        with pytest.raises(ToolError, match="Summarization failed"):
            await tool.run(text="some long text")

    async def test_run_empty_response_raises(self, tool, fake_llm):
        fake_llm.script(*[_response("")] * 2)
        with pytest.raises(ToolError, match="no content"):
            await tool.run(text="some long text")

    async def test_run_missing_text_raises(self, tool):
        with pytest.raises(ValidationError):
            await tool.run()
