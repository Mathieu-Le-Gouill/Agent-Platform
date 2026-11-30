from __future__ import annotations

from typing import Generic, Protocol, TypeVar

StateT = TypeVar("StateT")

__all__ = ["Checkpointer", "InMemoryCheckpointer"]


class Checkpointer(Protocol[StateT]):
    """Stores one whole record per key.

    Saves replace the whole record and the last writer wins: there is no
    revision check, so callers must keep a single writer per key (e.g. one
    `ConversationAgent` per conversation, one process per workflow run).
    """

    async def save(self, key: str, state: StateT) -> None: ...

    async def load(self, key: str) -> StateT | None: ...

    async def delete(self, key: str) -> None:
        """Remove the record saved under `key`; a missing key is not an error."""
        ...


class InMemoryCheckpointer(Generic[StateT]):
    def __init__(self) -> None:
        self._store: dict[str, StateT] = {}

    async def save(self, key: str, state: StateT) -> None:
        self._store[key] = state

    async def load(self, key: str) -> StateT | None:
        return self._store.get(key)

    async def delete(self, key: str) -> None:
        self._store.pop(key, None)
