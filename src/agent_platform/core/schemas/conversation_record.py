from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel, Field

from agent_platform.core.schemas.message import Message
from agent_platform.core.schemas.token import TokenUsage


class ConversationRecord(BaseModel, frozen=True):
    """What a `ConversationAgent` persists after each turn: its history and the
    conversation's cumulative token usage."""

    FORMAT_VERSION: ClassVar[int] = 1

    messages: list[Message] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage.zero)
