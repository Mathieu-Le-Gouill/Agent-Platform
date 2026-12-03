from __future__ import annotations

import asyncio
import os
import sqlite3
import stat
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from typing import Generic, TypeVar
from urllib.request import pathname2url

from agent_platform.core.codec import RecordCodec
from agent_platform.core.errors import ConfigError, ProviderError, ValidationError

__all__ = ["SQLiteCheckpointer"]

RecordT = TypeVar("RecordT")

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS records (
    namespace TEXT NOT NULL,
    key TEXT NOT NULL,
    format_version INTEGER NOT NULL,
    payload TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (namespace, key)
)
"""

_UPSERT = """
INSERT INTO records (namespace, key, format_version, payload, updated_at)
VALUES (?, ?, ?, ?, ?)
ON CONFLICT (namespace, key) DO UPDATE SET
    format_version = excluded.format_version,
    payload = excluded.payload,
    updated_at = excluded.updated_at
"""

_SELECT = "SELECT format_version, payload FROM records WHERE namespace = ? AND key = ?"

_DELETE = "DELETE FROM records WHERE namespace = ? AND key = ?"

# Primary result codes of a write lock held by another connection: the same
# call can succeed once that connection commits.
_BUSY_CODES = frozenset({sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED})


class SQLiteCheckpointer(Generic[RecordT]):
    """A `Checkpointer` storing records in one SQLite file, for a single host.

    Records of one `record_type` live under `namespace`, so several stores
    (conversations, workflow runs) can share a file without key collisions.
    Each call opens its own connection in a worker thread. The file must not
    be shared between hosts.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        record_type: type[RecordT],
        *,
        namespace: str,
        timeout: float = 5.0,
    ) -> None:
        if not namespace:
            raise ConfigError("SQLiteCheckpointer namespace must not be empty")
        self._path = os.path.abspath(os.fspath(path))
        self._uri = f"file:{pathname2url(self._path)}?mode=rw"
        self._codec: RecordCodec[RecordT] = RecordCodec(record_type)
        self._namespace = namespace
        self._timeout = timeout
        self._table_ready = False

    async def save(self, key: str, state: RecordT) -> None:
        await asyncio.to_thread(self._save, key, state)

    async def load(self, key: str) -> RecordT | None:
        return await asyncio.to_thread(self._load, key)

    async def delete(self, key: str) -> None:
        await asyncio.to_thread(self._delete, key)

    def _save(self, key: str, state: RecordT) -> None:
        payload = self._codec.encode_payload(state)
        updated_at = datetime.now(UTC).isoformat()
        row = (self._namespace, key, self._codec.format_version, payload, updated_at)
        with _translated("save"), closing(self._connect()) as connection:
            with connection:
                connection.execute(_UPSERT, row)

    def _load(self, key: str) -> RecordT | None:
        with _translated("load"), closing(self._connect()) as connection:
            found = connection.execute(_SELECT, (self._namespace, key)).fetchone()
        if found is None:
            return None
        format_version, payload = found
        return self._codec.decode_payload(format_version, payload)

    def _delete(self, key: str) -> None:
        with _translated("delete"), closing(self._connect()) as connection:
            with connection:
                connection.execute(_DELETE, (self._namespace, key))
            # Copy the zeroed pages into the main file and empty the WAL, which
            # still holds the frames of every earlier save of this record. A
            # TRUNCATE checkpoint waits for readers through the connection's
            # busy handler, so it already retries for up to `timeout`.
            (busy, _, _) = connection.execute(
                "PRAGMA wal_checkpoint(TRUNCATE)"
            ).fetchone()
        if busy:
            raise ProviderError(
                "SQLite checkpointer deleted the record but could not purge it "
                "from the WAL while another connection was reading; retrying "
                "delete is safe",
                code="provider_unavailable",
                retryable=True,
            )

    def _connect(self) -> sqlite3.Connection:
        self._prepare_file()
        # mode=rw: SQLite opens the file `_prepare_file` vetted and never
        # creates one with umask permissions if it vanished in between.
        connection = sqlite3.connect(self._uri, uri=True, timeout=self._timeout)
        try:
            # Per connection: zero deleted and overwritten content instead of
            # leaving it readable in free pages.
            connection.execute("PRAGMA secure_delete=ON")
            if not self._table_ready:
                connection.execute("PRAGMA journal_mode=WAL")
                with connection:
                    connection.execute(_CREATE_TABLE)
                self._table_ready = True
        except BaseException:
            connection.close()
            raise
        return connection

    def _prepare_file(self) -> None:
        """Refuse a directory others can write to, create the database
        owner-only if it is missing, then refuse files others could read,
        all before SQLite opens anything. POSIX only for the checks."""
        posix = os.name == "posix"
        if posix:
            _check_directory(os.path.dirname(self._path))
        try:
            descriptor = os.open(self._path, _CREATE_FLAGS, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(descriptor)
            self._table_ready = False  # a new or recreated file has no table
        if posix:
            for suffix in _FILE_SUFFIXES:
                _check_private(self._path + suffix)


# O_EXCL never follows a symlink; O_NOFOLLOW states it where the OS has it.
_CREATE_FLAGS = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)

_FILE_SUFFIXES = ("", "-wal", "-shm", "-journal")


def _check_directory(path: str) -> None:
    # A symlinked directory is refused like a symlinked file rather than
    # resolved: whoever controls the link can retarget it after the check.
    # Pass the resolved path instead.
    info = os.lstat(path)
    if stat.S_ISLNK(info.st_mode):
        raise ConfigError(
            f"SQLite checkpointer refuses directory {path}: it is a symbolic "
            "link; pass the resolved path"
        )
    if info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise ConfigError(
            f"SQLite checkpointer refuses directory {path}: it must be owned by "
            "the current user and not writable by group or others "
            "(mode & 0o022 == 0)"
        )


def _check_private(path: str) -> None:
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(info.st_mode):
        raise ConfigError(
            f"SQLite checkpointer refuses {path}: it is a symbolic link; the "
            "database and its -wal/-shm/-journal files must not be symbolic links"
        )
    if info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ConfigError(
            f"SQLite checkpointer refuses {path}: it must be owned by the "
            "current user with mode & 0o077 == 0 (no group or other access)"
        )


@contextmanager
def _translated(operation: str) -> Iterator[None]:
    """Turn a `sqlite3.Error` into a `ProviderError`, retryable when another
    connection held the database lock."""
    try:
        yield
    except sqlite3.Error as exc:
        busy = (getattr(exc, "sqlite_errorcode", 0) & 0xFF) in _BUSY_CODES
        raise ProviderError(
            f"SQLite checkpointer could not {operation} a record: {exc}",
            code="provider_unavailable" if busy else None,
            retryable=busy,
        ) from exc
    except OSError as exc:
        # Creating the file before the first connection failed (missing
        # directory, no permission): SQLite would fail the same way.
        raise ProviderError(
            f"SQLite checkpointer could not {operation} a record: {exc}"
        ) from exc
    except UnicodeEncodeError as exc:
        # The payload is ASCII JSON; only a key or namespace holding a lone
        # surrogate cannot be bound as UTF-8.
        raise ValidationError(
            f"SQLite checkpointer could not {operation} a record: "
            f"{type(exc).__name__} binding the key or namespace"
        ) from exc
