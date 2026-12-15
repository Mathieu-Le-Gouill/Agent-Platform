from __future__ import annotations

from pydantic import BaseModel

from agent_platform.core.schemas.message import (
    AssistantMessage,
    Message,
    ToolCall,
    ToolMessage,
)

__all__ = ["Approve", "Deny", "ApprovalDecision", "pending_tool_calls"]


class Approve(BaseModel, frozen=True):
    """Run the Pending Tool Call as the model asked."""


class Deny(BaseModel, frozen=True):
    """Do not run the Pending Tool Call; the model gets `reason` instead."""

    reason: str | None = None


ApprovalDecision = Approve | Deny


def pending_tool_calls(messages: list[Message]) -> list[ToolCall]:
    """The calls of the history's last request that have no result yet.

    Only a history that ends with an `AssistantMessage` followed by nothing
    but tool results can have any.
    """
    answered: set[str] = set()
    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            answered.add(message.result.tool_call_id)
            continue
        if isinstance(message, AssistantMessage):
            return [call for call in message.tool_calls if call.id not in answered]
        return []
    return []
