from __future__ import annotations

from typing import Any

from agent_platform.core.errors import ProviderError

__all__ = [
    "LLMError",
    "LLMGenerationError",
    "LLMTimeoutError",
    "LLMRateLimitError",
    "LLMContextWindowError",
    "LLMReplayMissError",
    "LLMServedModelMismatchError",
]


class LLMError(ProviderError):
    pass


class LLMGenerationError(LLMError):
    pass


class LLMTimeoutError(LLMError):
    pass


class LLMRateLimitError(LLMError):
    pass


class LLMContextWindowError(LLMError):
    pass


class LLMReplayMissError(LLMError):
    """A replayed call has no usable Call Record. Never retryable: asking
    again cannot make a missing or corrupt record appear."""

    def __init__(self, message: str = "", **kwargs: Any) -> None:
        kwargs["retryable"] = False
        super().__init__(message, **kwargs)


class LLMServedModelMismatchError(LLMError):
    """The vendor served a model other than the pinned one. Never retryable:
    asking again does not change which model answers."""

    def __init__(self, message: str = "", **kwargs: Any) -> None:
        kwargs["retryable"] = False
        super().__init__(message, **kwargs)
