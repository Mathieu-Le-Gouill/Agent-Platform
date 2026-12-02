import math
import os
import sqlite3
import stat
from contextlib import closing
from datetime import datetime, timedelta

import pytest

from agent_platform.core.errors import (
    ConfigError,
    ProviderError,
    RecordFormatError,
    UnsupportedFormatVersionError,
    ValidationError,
)
from agent_platform.core.schemas.conversation_record import ConversationRecord
from agent_platform.core.schemas.document import ImageDocument
from agent_platform.core.schemas.message import (
    AssistantMessage,
    ImageBlock,
    ToolCall,
    UserMessage,
)
from agent_platform.core.schemas.token import TokenUsage
from agent_platform.core.schemas.usage import Usage
from agent_platform.integrations.persistence import SQLiteCheckpointer


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "state.db"


def _store(db_path, namespace="conversations", **kwargs):
    return SQLiteCheckpointer(
        db_path, ConversationRecord, namespace=namespace, **kwargs
    )


def _record(text="Hi", input_tokens=10):
    return ConversationRecord(
        messages=[
            UserMessage(
                content=[ImageBlock(image=ImageDocument(content=b"\xff\xfe\x00"))]
            ),
            UserMessage(content=text),
        ],
        usage=Usage(tokens=TokenUsage(input_tokens=input_tokens, output_tokens=5)),
    )


def _rows(db_path):
    with closing(sqlite3.connect(db_path)) as connection:
        return connection.execute(
            "SELECT namespace, key, format_version, updated_at FROM records"
        ).fetchall()


class TestSaveLoadDelete:
    async def test_load_missing_key_returns_none(self, db_path):
        assert await _store(db_path).load("missing") is None

    async def test_saved_record_loads_equal(self, db_path):
        store = _store(db_path)
        record = _record()

        await store.save("conv-1", record)

        assert await store.load("conv-1") == record

    async def test_save_upserts_one_row_per_key(self, db_path):
        store = _store(db_path)

        await store.save("conv-1", _record("first", input_tokens=1))
        await store.save("conv-1", _record("second", input_tokens=2))

        loaded = await store.load("conv-1")
        assert loaded is not None
        assert loaded.messages[-1].text == "second"
        assert loaded.usage.tokens.input_tokens == 2
        assert len(_rows(db_path)) == 1

    async def test_row_carries_the_format_version_and_a_utc_update_time(self, db_path):
        await _store(db_path).save("conv-1", _record())

        ((namespace, key, format_version, updated_at),) = _rows(db_path)
        assert (namespace, key, format_version) == (
            "conversations",
            "conv-1",
            ConversationRecord.FORMAT_VERSION,
        )
        assert datetime.fromisoformat(updated_at).utcoffset() == timedelta(0)

    async def test_delete_removes_the_record(self, db_path):
        store = _store(db_path)
        await store.save("conv-1", _record())

        await store.delete("conv-1")

        assert await store.load("conv-1") is None

    async def test_delete_missing_key_is_a_no_op(self, db_path):
        store = _store(db_path)

        await store.delete("missing")

        assert await store.load("missing") is None


class TestIsolationAndDurability:
    async def test_namespaces_do_not_share_keys(self, db_path):
        first, second = _store(db_path, "tenant-a"), _store(db_path, "tenant-b")
        await first.save("conv-1", _record("from a"))

        assert await second.load("conv-1") is None
        await second.save("conv-1", _record("from b"))
        await second.delete("conv-1")

        loaded = await first.load("conv-1")
        assert loaded is not None
        assert loaded.messages[-1].text == "from a"

    async def test_database_uses_wal_journal_mode(self, db_path):
        await _store(db_path).save("conv-1", _record())

        with closing(sqlite3.connect(db_path)) as connection:
            (mode,) = connection.execute("PRAGMA journal_mode").fetchone()
        assert mode == "wal"

    async def test_non_finite_floats_in_tool_arguments_round_trip(self, db_path):
        store = _store(db_path)
        arguments = {"nan": math.nan, "inf": math.inf, "ninf": -math.inf}
        record = ConversationRecord(
            messages=[
                AssistantMessage(
                    tool_calls=[ToolCall(id="c1", name="echo", arguments=arguments)]
                )
            ]
        )

        await store.save("conv-1", record)
        loaded = await store.load("conv-1")

        assert loaded is not None
        got = loaded.messages[0].tool_calls[0].arguments
        assert math.isnan(got["nan"])
        assert (got["inf"], got["ninf"]) == (math.inf, -math.inf)

    async def test_a_lone_surrogate_round_trips(self, db_path):
        store = _store(db_path)
        record = ConversationRecord(
            messages=[
                UserMessage(content="\ud800"),
                AssistantMessage(
                    tool_calls=[
                        ToolCall(id="c1", name="echo", arguments={"t": "\udfff"})
                    ]
                ),
            ]
        )

        await store.save("conv-1", record)

        assert await store.load("conv-1") == record

    async def test_a_new_instance_on_the_same_file_loads_the_record(self, db_path):
        record = _record()
        await _store(db_path).save("conv-1", record)

        assert await _store(db_path).load("conv-1") == record

    def test_empty_namespace_is_rejected(self, db_path):
        with pytest.raises(ConfigError, match="namespace"):
            _store(db_path, namespace="")


def _raw_files(db_path) -> bytes:
    wal = db_path.with_name(db_path.name + "-wal")
    return db_path.read_bytes() + (wal.read_bytes() if wal.exists() else b"")


def _checkpoint(db_path) -> None:
    with closing(sqlite3.connect(db_path)) as connection:
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")


class TestSecureDelete:
    async def test_a_deleted_record_leaves_no_trace_in_the_files(self, db_path):
        marker = "MARKER-deleted-7f3a91"
        store = _store(db_path)
        await store.save("conv-1", _record(marker))
        await store.save("conv-2", _record("kept"))

        await store.delete("conv-1")

        assert marker.encode() not in _raw_files(db_path)
        assert await store.load("conv-2") is not None

    async def test_an_overwritten_record_is_gone_after_a_checkpoint(self, db_path):
        marker = "MARKER-overwritten-b2c4d6"
        store = _store(db_path)
        # Large enough to spill into overflow pages, freed by the overwrite.
        await store.save("conv-1", _record(marker * 2000))

        await store.save("conv-1", _record("replacement"))
        _checkpoint(db_path)

        assert marker.encode() not in _raw_files(db_path)


class TestWalPurge:
    async def test_a_delete_with_a_reader_open_raises_retryable_then_retry_purges(
        self, db_path
    ):
        marker = "MARKER-busy-e5f6a7"
        store = _store(db_path, timeout=0.05)
        await store.save("conv-1", _record(marker))
        await store.save("conv-2", _record("kept"))

        with closing(sqlite3.connect(db_path, isolation_level=None)) as reader:
            reader.execute("BEGIN")
            reader.execute("SELECT count(*) FROM records").fetchone()
            with pytest.raises(
                ProviderError, match="retrying delete is safe"
            ) as caught:
                await store.delete("conv-1")
            assert caught.value.retryable is True
            assert caught.value.code == "provider_unavailable"
            assert await store.load("conv-1") is None
            reader.execute("COMMIT")

            await store.delete("conv-1")

            assert marker.encode() not in _raw_files(db_path)


class TestFileMode:
    @pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX-only")
    async def test_a_new_database_and_its_wal_files_are_owner_only(self, db_path):
        store = _store(db_path)
        await store.save("conv-1", _record())

        with closing(sqlite3.connect(db_path)) as holder:
            holder.execute("SELECT count(*) FROM records").fetchone()
            await store.save("conv-2", _record())
            files = [
                db_path,
                db_path.with_name(db_path.name + "-wal"),
                db_path.with_name(db_path.name + "-shm"),
            ]
            modes = {f.name: stat.S_IMODE(f.stat().st_mode) for f in files}

        assert modes == {f.name: 0o600 for f in files}

    @pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX-only")
    async def test_an_existing_owner_only_database_is_used(self, db_path):
        db_path.touch()
        db_path.chmod(0o600)
        record = _record()

        await _store(db_path).save("conv-1", record)

        assert await _store(db_path).load("conv-1") == record
        assert stat.S_IMODE(db_path.stat().st_mode) == 0o600

    @pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX-only")
    @pytest.mark.parametrize("suffix", ["", "-wal", "-shm", "-journal"])
    async def test_a_file_readable_by_others_is_refused(self, db_path, suffix):
        target = db_path.with_name(db_path.name + suffix)
        target.touch()
        target.chmod(0o666 if suffix else 0o644)

        with pytest.raises(ConfigError, match="mode & 0o077 == 0") as caught:
            await _store(db_path).save("conv-1", _record("SECRET-MARKER-mode"))

        assert target.name in str(caught.value)
        assert "SECRET-MARKER" not in str(caught.value)
        assert caught.value.retryable is False

    @pytest.mark.skipif(os.name != "posix", reason="symlinks and modes are POSIX-only")
    async def test_a_symlink_at_the_database_path_is_refused_and_not_followed(
        self, db_path, tmp_path
    ):
        target = tmp_path / "elsewhere.db"
        db_path.symlink_to(target)

        with pytest.raises(ConfigError, match="symbolic link"):
            await _store(db_path).save("conv-1", _record())

        assert not target.exists()

    @pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX-only")
    async def test_a_database_removed_after_the_first_call_is_recreated_private(
        self, db_path
    ):
        store = _store(db_path)
        await store.save("conv-1", _record())
        db_path.unlink()
        record = _record("after removal")

        await store.save("conv-2", record)

        assert stat.S_IMODE(db_path.stat().st_mode) == 0o600
        assert await store.load("conv-2") == record


def _directory(tmp_path, name, mode):
    directory = tmp_path / name
    directory.mkdir()
    directory.chmod(mode)
    return directory


@pytest.mark.skipif(os.name != "posix", reason="ownership and modes are POSIX-only")
class TestDirectory:
    @pytest.mark.parametrize("mode", [0o700, 0o755])
    async def test_a_private_or_read_only_shared_directory_works(self, tmp_path, mode):
        db = _directory(tmp_path, "data", mode) / "state.db"
        record = _record()

        await _store(db).save("conv-1", record)

        assert await _store(db).load("conv-1") == record

    @pytest.mark.parametrize("mode", [0o770, 0o757, 0o777])
    async def test_a_directory_writable_by_others_is_refused(self, tmp_path, mode):
        directory = _directory(tmp_path, "shared", mode)
        db = directory / "state.db"

        with pytest.raises(ConfigError, match="mode & 0o022 == 0") as caught:
            await _store(db).save("conv-1", _record())

        assert str(directory) in str(caught.value)
        assert not db.exists()

    async def test_a_symlinked_directory_is_refused(self, tmp_path):
        real = _directory(tmp_path, "real", 0o700)
        link = tmp_path / "link"
        link.symlink_to(real)

        with pytest.raises(ConfigError, match="symbolic link"):
            await _store(link / "state.db").save("conv-1", _record())

        assert not (real / "state.db").exists()

    async def test_a_directory_owned_by_another_user_is_refused(
        self, db_path, monkeypatch
    ):
        await _store(db_path).save("conv-1", _record())
        real_euid = os.geteuid()
        monkeypatch.setattr(os, "geteuid", lambda: real_euid + 1)

        with pytest.raises(ConfigError, match="owned by the current user") as caught:
            await _store(db_path).load("conv-1")

        assert caught.value.args[0].startswith(
            f"SQLite checkpointer refuses directory {db_path.parent}:"
        )

    async def test_a_database_owned_by_another_user_is_refused(
        self, db_path, monkeypatch
    ):
        await _store(db_path).save("conv-1", _record())
        real_lstat = os.lstat

        def lstat_as_another_owner(path, *args, **kwargs):
            info = real_lstat(path, *args, **kwargs)
            if os.fspath(path) != str(db_path):
                return info
            fields = list(info[:10])
            fields[4] = info.st_uid + 1  # st_uid
            return os.stat_result(fields)

        monkeypatch.setattr(os, "lstat", lstat_as_another_owner)

        with pytest.raises(ConfigError, match="owned by the current user") as caught:
            await _store(db_path).load("conv-1")

        assert caught.value.args[0].startswith(
            f"SQLite checkpointer refuses {db_path}:"
        )

    async def test_a_path_with_spaces_and_uri_characters_works(self, tmp_path):
        db = _directory(tmp_path, "dir with space ?#", 0o700) / "state ?#%.db"
        record = _record()

        await _store(db).save("conv-1", record)

        assert await _store(db).load("conv-1") == record
        assert db.exists()

    async def test_a_database_removed_before_connecting_is_not_recreated(
        self, db_path, monkeypatch
    ):
        store = _store(db_path)
        prepare = store._prepare_file

        def prepare_then_remove() -> None:
            prepare()
            db_path.unlink()

        monkeypatch.setattr(store, "_prepare_file", prepare_then_remove)

        with pytest.raises(ProviderError, match="could not save"):
            await store.save("conv-1", _record())

        assert not db_path.exists()


class TestErrors:
    async def test_a_missing_directory_raises_a_non_retryable_provider_error(
        self, tmp_path
    ):
        store = _store(tmp_path / "missing" / "state.db")

        with pytest.raises(ProviderError, match="could not save") as caught:
            await store.save("conv-1", _record())

        assert caught.value.retryable is False

    async def test_an_unopenable_file_raises_a_non_retryable_provider_error(
        self, tmp_path
    ):
        store = _store(tmp_path)

        with pytest.raises(ProviderError, match="could not load") as caught:
            await store.load("conv-1")

        assert caught.value.retryable is False
        assert isinstance(caught.value.__cause__, sqlite3.Error)

    async def test_a_key_that_cannot_be_stored_raises_a_validation_error(self, db_path):
        with pytest.raises(ValidationError, match="could not save") as caught:
            await _store(db_path).save("\ud800", _record())

        assert "\ud800" not in str(caught.value)
        assert "ud800" not in str(caught.value)
        assert isinstance(caught.value.__cause__, UnicodeEncodeError)

    async def test_a_file_that_is_not_a_database_raises_a_provider_error(self, db_path):
        db_path.write_bytes(b"not a database, just text" * 100)
        db_path.chmod(0o600)  # pass the private-file check so SQLite reads it

        with pytest.raises(ProviderError, match="could not save") as caught:
            await _store(db_path).save("conv-1", _record())

        assert caught.value.retryable is False

    async def test_a_locked_database_raises_a_retryable_provider_error(self, db_path):
        store = _store(db_path, timeout=0.01)
        await store.save("conv-1", _record())

        with closing(sqlite3.connect(db_path, isolation_level=None)) as holder:
            holder.execute("BEGIN EXCLUSIVE")
            with pytest.raises(ProviderError, match="could not save") as caught:
                await store.save("conv-1", _record("blocked"))
            holder.execute("ROLLBACK")

        assert caught.value.retryable is True
        assert caught.value.code == "provider_unavailable"

    async def test_a_record_from_a_newer_release_is_rejected(self, db_path):
        store = _store(db_path)
        await store.save("conv-1", _record())
        with closing(sqlite3.connect(db_path)) as connection, connection:
            connection.execute("UPDATE records SET format_version = 99")

        with pytest.raises(UnsupportedFormatVersionError):
            await store.load("conv-1")

    async def test_a_corrupt_payload_raises_record_format_error(self, db_path):
        store = _store(db_path)
        await store.save("conv-1", _record())
        with closing(sqlite3.connect(db_path)) as connection, connection:
            connection.execute("UPDATE records SET payload = '{not json'")

        with pytest.raises(RecordFormatError):
            await store.load("conv-1")
