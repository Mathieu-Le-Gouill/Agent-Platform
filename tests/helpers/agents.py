from pydantic import BaseModel

from agent_platform.agents.errors import AgentGuardrailError
from agent_platform.agents.tools import current_tool_call
from agent_platform.agents.tools.base import Tool
from agent_platform.core.schemas.message import AssistantMessage


class WeatherTool(Tool):
    name = "get_weather"
    description = "Get weather"
    input_schema = BaseModel

    async def run(self, **kwargs):
        return {"temp": 22}


class StrictWeatherInput(BaseModel):
    location: str


class StrictWeatherTool(Tool):
    """Rejects a call without `location`, to drive the corrective retry."""

    name = "strict_weather"
    description = "Get weather, requires a location"
    input_schema = StrictWeatherInput

    async def run(self, **kwargs):
        return {"temp": 22, "location": kwargs["location"]}


class PaymentInput(BaseModel):
    amount: int


class RecordingTool(Tool):
    """Records each run's arguments and idempotency key, to prove whether a
    call ran and under which key."""

    name = "pay"
    description = "Pay an amount"
    input_schema = PaymentInput

    def __init__(self, name: str = "pay") -> None:
        self.name = name
        self.runs: list[tuple[dict, str | None]] = []

    async def run(self, **kwargs):
        context = current_tool_call()
        self.runs.append((kwargs, context.idempotency_key if context else None))
        return "done"


class Answer(BaseModel):
    value: int


class BlockingOutputGuardrail:
    async def before(self, ctx):
        return None

    async def after(self, ctx, result):
        raise AgentGuardrailError("output blocked")


class RewritingGuardrail:
    async def before(self, ctx):
        return None

    async def after(self, ctx, result):
        return AssistantMessage(content="[redacted]")


def invoke_agent_span(recorded_spans):
    spans = [s for s in recorded_spans.get_finished_spans() if s.name == "invoke_agent"]
    assert len(spans) == 1
    return spans[0]
