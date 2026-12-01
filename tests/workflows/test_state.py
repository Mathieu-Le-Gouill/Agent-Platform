import json

from agent_platform.core.codec import RecordCodec
from agent_platform.core.schemas.message import UserMessage
from agent_platform.core.schemas.usage import Usage
from agent_platform.workflows.state import (
    HandoffState,
    MessagesState,
    WorkflowCheckpoint,
)


class TestMessagesState:
    def test_defaults_to_empty_messages(self):
        state = MessagesState()
        assert state.messages == []

    def test_model_copy_replaces_messages(self):
        state = MessagesState()
        new_messages = [UserMessage(content="hi")]
        updated = state.model_copy(update={"messages": new_messages})
        assert updated.messages == new_messages
        assert state.messages == []


class TestHandoffState:
    def test_defaults_to_no_active_agent(self):
        state = HandoffState()
        assert state.active_agent == ""
        assert state.messages == []


class TestWorkflowCheckpoint:
    def test_holds_next_node_and_state(self):
        state = MessagesState(messages=[UserMessage(content="hi")])
        checkpoint = WorkflowCheckpoint(next_node="step_2", state=state)
        assert checkpoint.next_node == "step_2"
        assert checkpoint.state.messages == state.messages
        assert checkpoint.usage == Usage()

    def test_round_trips_its_usage_through_the_codec(self):
        codec = RecordCodec(WorkflowCheckpoint[MessagesState])
        checkpoint = WorkflowCheckpoint(
            next_node="step_2",
            state=MessagesState(),
            steps=3,
            usage=Usage(requests=2, cost=0.5),
        )

        assert codec.decode(codec.encode(checkpoint)) == checkpoint
        assert codec.format_version == 2

    def test_a_format_1_checkpoint_loads_with_zero_usage(self):
        codec = RecordCodec(WorkflowCheckpoint[MessagesState])
        stored = json.dumps(
            {
                "format_version": 1,
                "payload": {
                    "next_node": "step_2",
                    "state": {"messages": []},
                    "steps": 3,
                },
            }
        )

        checkpoint = codec.decode(stored)

        assert checkpoint.usage == Usage()
        assert checkpoint.steps == 3
