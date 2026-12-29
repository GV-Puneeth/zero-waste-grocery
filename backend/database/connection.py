"""SQLite connection lifecycle and Cloud-persistent storage transaction management."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_ALLOWED_JOURNAL_MODES = {"WAL", "DELETE", "TRUNCATE", "PERSIST", "MEMORY"}


class DatabaseConnection:
    """Manages SQLite connections compatible with local disks and Google Cloud persistent mounts."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    @contextmanager
    def connect(self, *, read_only: bool = False) -> Iterator[sqlite3.Connection]:
        """Open a SQLite connection.

        When `read_only=True`, enables `PRAGMA query_only = ON;` and skips journal-mode
        writes and commits so read queries never trigger unnecessary write transactions.
        """
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.db_path, timeout=10.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON;")
        connection.execute("PRAGMA busy_timeout = 5000;")

        if read_only:
            connection.execute("PRAGMA query_only = ON;")
            try:
                yield connection
            finally:
                connection.close()
            return

        requested_mode = os.getenv("SQLITE_JOURNAL_MODE", "WAL").strip().upper()
        journal_mode = requested_mode if requested_mode in _ALLOWED_JOURNAL_MODES else "WAL"
        try:
            connection.execute(f"PRAGMA journal_mode = {journal_mode};")
        except sqlite3.OperationalError:
            # Automatic fallback for network/GCS FUSE persistent volumes that do not support WAL shm
            connection.execute("PRAGMA journal_mode = DELETE;")

        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
