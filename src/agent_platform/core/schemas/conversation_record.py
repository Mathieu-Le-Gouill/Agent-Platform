from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from agent_platform.core.codec import Upgrade
from agent_platform.core.schemas.message import Message
from agent_platform.core.schemas.usage import Usage


def _usage_from_tokens(payload: dict[str, Any]) -> dict[str, Any]:
    """Format 1 stored only the token count as `usage`; format 2 stores a `Usage`."""
    upgraded = dict(payload)
    tokens = upgraded.pop("usage", None)
    upgraded["usage"] = {"tokens": tokens} if tokens is not None else {}
    return upgraded


class ConversationRecord(BaseModel, frozen=True):
    """What a `ConversationAgent` persists after each turn: its history and the
    conversation's cumulative usage, which its conversation usage limits are
    checked against."""

    FORMAT_VERSION: ClassVar[int] = 2
    FORMAT_UPGRADES: ClassVar[Mapping[int, Upgrade]] = {1: _usage_from_tokens}

    messages: list[Message] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
