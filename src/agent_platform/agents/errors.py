from __future__ import annotations

from agent_platform.core.errors import PlatformError
from agent_platform.core.schemas.message import AssistantMessage, Message, ToolCall

__all__ = [
    "AgentError",
    "AgentThinkError",
    "AgentActError",
    "AgentMaxIterations",
    "AgentRecoveryExhausted",
    "AgentGuardrailError",
    "ToolApprovalRequired",
    "InvalidApprovalDecisions",
    "ConversationSaveError",
]


class AgentError(PlatformError):
    pass


class AgentThinkError(AgentError):
    pass


class AgentActError(AgentError):
    pass


class AgentMaxIterations(AgentError):
    """Raised when the loop used every iteration without a final answer."""

    def __init__(self, message: str = "") -> None:
        super().__init__(message, code="agent_max_iterations")


class AgentRecoveryExhausted(AgentError):
    """Raised when the corrective retry of a tool call or a schema still fails.

    Deliberately not a `RecoveryExhausted`: the executor catches that one to
    handle its own retry, and must not catch the agent's error.
    `last_message` is the last invalid answer, kept for diagnosis only.
    """

    def __init__(
        self, message: str = "", *, last_message: AssistantMessage | None = None
    ) -> None:
        super().__init__(message, code="agent_recovery_exhausted")
        self.last_message = last_message


class AgentGuardrailError(AgentError):
    pass


class ToolApprovalRequired(AgentError):
    """Raised when the model asked for a tool call that needs approval.

    The run stops before any gated call runs; calls of the same reply that
    need no approval have already run. `messages` is the history at the
    pause: it ends with the model's request and the results of those calls,
    and it is the whole paused state, to resume with decisions on `pending`.
    Like `UsageLimitExceeded`, it crosses every layer unchanged.
    """

    def __init__(
        self,
        message: str = "",
        *,
        pending: list[ToolCall],
        messages: list[Message],
    ) -> None:
        super().__init__(message, code="agent_tool_approval_required")
        self.pending = pending
        self.messages = messages


class InvalidApprovalDecisions(AgentError):
    """Raised when decisions don't match the history's Pending Tool Calls
    exactly: an extra or missing id, decisions with nothing pending, or
    pending calls without decisions. Nothing runs."""

    def __init__(self, message: str = "") -> None:
        super().__init__(message, code="agent_invalid_approval_decisions")


class ConversationSaveError(AgentError):
    """Raised when a `ConversationAgent` turn succeeded but saving it failed.

    The turn completed and stays in the agent's in-memory history, so it must
    not be sent again: the next successful save, which writes the whole
    record, persists it. `answer` is the turn's reply, kept as an attribute
    rather than in `context` so generic error logging never records it.
    """

    def __init__(self, message: str = "", *, answer: str) -> None:
        super().__init__(message, code="conversation_save_failed")
        self.answer = answer
