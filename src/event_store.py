"""Persist entry events and their evidence on the local filesystem."""
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import TypedDict
from uuid import uuid4

import cv2
import numpy as np
from numpy.typing import NDArray


class Event(TypedDict):
    run_id: str
    track_id: int
    frame: int
    video_seconds: float
    recorded_utc: str
    snapshot: str


class EventStore:
    """Use separate SQLite connections for independent processing runs."""

    def __init__(self, database: Path, evidence: Path) -> None:
        self.database = database
        self.evidence = evidence.resolve()
        database.parent.mkdir(parents=True, exist_ok=True)
        self.evidence.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY, run_id TEXT NOT NULL,
                    track_id INTEGER NOT NULL, frame INTEGER NOT NULL,
                    video_seconds REAL NOT NULL, recorded_utc TEXT NOT NULL,
                    snapshot TEXT NOT NULL,
                    UNIQUE (run_id, track_id, frame)
                )
            """)

    def record(
        self, run_id: str, track_id: int, frame: int,
        video_seconds: float, image: NDArray[np.uint8],
    ) -> None:
        """Save JPEG evidence and record the corresponding entry."""
        success, jpeg = cv2.imencode(".jpg", image)
        if not success:
            raise OSError("Could not encode evidence JPEG.")
        path = self.evidence / f"{uuid4().hex}.jpg"
        try:
            path.write_bytes(jpeg.tobytes())
            with closing(sqlite3.connect(self.database)) as connection, connection:
                result = connection.execute(
                    """INSERT INTO events
                       (run_id, track_id, frame, video_seconds, recorded_utc, snapshot)
                       VALUES (?, ?, ?, ?, ?, ?)
                       ON CONFLICT (run_id, track_id, frame) DO NOTHING""",
                    (run_id, track_id, frame, video_seconds,
                     datetime.now(timezone.utc).isoformat(timespec="seconds"), str(path)),
                )
            if result.rowcount == 0:
                path.unlink()
        except Exception:
            path.unlink(missing_ok=True)
            raise

    def list_events(self, run_id: str | None = None, limit: int = 500) -> list[Event]:
        """Return recent events, optionally scoped to a processing run."""
        if limit < 1:
            raise ValueError("Event limit must be positive.")
        query = """SELECT run_id, track_id, frame, video_seconds, recorded_utc, snapshot
                   FROM events"""
        args: tuple[str | int, ...] = (limit,)
        if run_id is not None:
            query += " WHERE run_id = ?"
            args = (run_id, limit)
        with closing(sqlite3.connect(self.database)) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(query + " ORDER BY id DESC LIMIT ?", args)
            return [Event(**dict(row)) for row in rows]
