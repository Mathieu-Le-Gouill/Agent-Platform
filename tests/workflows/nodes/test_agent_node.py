import pytest

from agent_platform.agents import ToolApprovalRequired
from agent_platform.agents.agent import Agent
from agent_platform.agents.tools.registry import ToolRegistry
from agent_platform.core.persistence import InMemoryCheckpointer
from agent_platform.core.schemas.message import UserMessage
from agent_platform.workflows.graph import END, WorkflowGraph
from agent_platform.workflows.nodes.agent_node import agent_node
from agent_platform.workflows.state import MessagesState
from tests.helpers import make_fake_llm_response
from tests.helpers.agents import RecordingTool
from tests.helpers.llm import FakeLLMProvider, usage_response


class TestAgentNode:
    @pytest.mark.asyncio
    async def test_runs_agent_and_appends_turn(self, fake_llm):
        fake_llm.script(make_fake_llm_response(content="Hello there"))
        agent = Agent(name="assistant", llm=fake_llm)
        node = agent_node(agent)

        state = MessagesState(messages=[UserMessage(content="hi")])
        new_state = await node(state)

        assert len(new_state.messages) == 2
        assert new_state.messages[-1].text == "Hello there"
        # Original state is untouched (state flows by value).
        assert len(state.messages) == 1

    @pytest.mark.asyncio
    async def test_max_iterations_is_configurable(self, fake_llm):
        fake_llm.script(make_fake_llm_response(content="ok"))
        agent = Agent(name="assistant", llm=fake_llm)
        node = agent_node(agent, max_iterations=1)

        state = MessagesState(messages=[UserMessage(content="hi")])
        new_state = await node(state)

        assert new_state.messages[-1].text == "ok"


class TestAgentNodeApproval:
    """A node's pause crosses the workflow unchanged; pause and resume of the
    node itself is a follow-up, so resuming the run pauses again."""

    async def test_a_paused_node_is_saved_and_pauses_again_on_resume(self):
        pay = RecordingTool()
        llm = FakeLLMProvider(
            [usage_response(tool_calls=[("p1", "pay", {"amount": 5})])] * 2
        )
        registry = ToolRegistry()
        registry.register(pay, requires_approval=True)
        graph: WorkflowGraph[MessagesState] = WorkflowGraph(MessagesState)
        graph.add_node(
            "payer", agent_node(Agent(name="payer", llm=llm, tool_registry=registry))
        )
        graph.set_entry_point("payer")
        graph.add_edge("payer", END)
        workflow = graph.compile()
        checkpointer = InMemoryCheckpointer()
        start = MessagesState(messages=[UserMessage(content="pay 5")])

        with pytest.raises(ToolApprovalRequired) as first:
            async for _ in workflow.arun(start, checkpointer=checkpointer, run_id="r"):
                pass

        saved = await checkpointer.load("r")
        assert saved.next_node == "payer"
        assert saved.state == start
        assert [c.id for c in first.value.pending] == ["p1"]

        with pytest.raises(ToolApprovalRequired):
            async for _ in workflow.resume("r", checkpointer):
                pass

        assert pay.runs == []
        assert len(llm.calls) == 2
