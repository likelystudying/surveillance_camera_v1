"""Event and snapshot storage: PNG files on disk plus a SQLite index.

Layout under the storage root::

    index.sqlite3
    events/<event_id>/000000.png ...   frames of one motion event
    events/<event_id>/preview.png      contact sheet for the event list
    snapshots/<snapshot_id>.png        periodic or manual stills

Every file's SHA-256 is recorded so :meth:`EventStore.verify` can detect
truncated or edited files (an SD card that is wearing out, or tampering).
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import sqlite3
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from pisurveil.clock import iso
from pisurveil.storage.png import decode_png, encode_png

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY,
    started_at REAL NOT NULL,
    ended_at REAL,
    frames INTEGER NOT NULL DEFAULT 0,
    peak_score REAL NOT NULL DEFAULT 0,
    zones TEXT NOT NULL DEFAULT '[]',
    summary TEXT NOT NULL DEFAULT '{}',
    size_bytes INTEGER NOT NULL DEFAULT 0,
    kept INTEGER NOT NULL DEFAULT 0,
    reviewed INTEGER NOT NULL DEFAULT 0,
    note TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS events_started ON events(started_at);
CREATE TABLE IF NOT EXISTS frames (
    event_id TEXT NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    timestamp REAL NOT NULL,
    score REAL NOT NULL,
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    PRIMARY KEY (event_id, idx)
);
CREATE TABLE IF NOT EXISTS snapshots (
    id TEXT PRIMARY KEY,
    timestamp REAL NOT NULL,
    reason TEXT NOT NULL,
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL
);
"""


class StoreError(RuntimeError):
    """Raised for unknown ids and invalid store operations."""


def dumps(value: Any) -> str:
    """JSON encoder that also handles numpy scalars and arrays."""

    def default(obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (set, frozenset)):
            return sorted(obj)
        raise TypeError(f"not JSON serialisable: {type(obj).__name__}")

    return json.dumps(value, default=default, sort_keys=True)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class EventRecord:
    id: str
    started_at: float
    ended_at: float | None
    frames: int
    peak_score: float
    zones: list[str]
    summary: dict[str, Any]
    size_bytes: int
    kept: bool
    reviewed: bool
    note: str

    @property
    def open(self) -> bool:
        return self.ended_at is None

    @property
    def duration(self) -> float:
        return 0.0 if self.ended_at is None else self.ended_at - self.started_at

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "started_at": self.started_at,
            "started_iso": iso(self.started_at),
            "ended_at": self.ended_at,
            "duration_s": round(self.duration, 3),
            "frames": self.frames,
            "peak_score": round(self.peak_score, 5),
            "zones": self.zones,
            "summary": self.summary,
            "size_bytes": self.size_bytes,
            "kept": self.kept,
            "reviewed": self.reviewed,
            "note": self.note,
            "open": self.open,
        }


class EventStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        (self.root / "events").mkdir(parents=True, exist_ok=True)
        (self.root / "snapshots").mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.root / "index.sqlite3", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(SCHEMA)
        self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # Events ----------------------------------------------------------------

    def _new_id(self, prefix: str, timestamp: float, table: str) -> str:
        stem = f"{prefix}{iso(timestamp)[:19].replace('-', '').replace(':', '').replace('T', '-')}"
        n = 0
        while True:
            candidate = f"{stem}-{n:02d}"
            row = self._db.execute(f"SELECT 1 FROM {table} WHERE id = ?", (candidate,)).fetchone()
            if row is None:
                return candidate
            n += 1

    def create_event(self, started_at: float) -> str:
        with self._lock:
            event_id = self._new_id("evt-", started_at, "events")
            (self.root / "events" / event_id).mkdir(parents=True, exist_ok=False)
            self._db.execute("INSERT INTO events (id, started_at) VALUES (?, ?)", (event_id, started_at))
            self._db.commit()
            return event_id

    def add_frame(self, event_id: str, image: np.ndarray, timestamp: float, score: float) -> int:
        with self._lock:
            row = self._row(event_id)
            if row["ended_at"] is not None:
                raise StoreError(f"event {event_id} is already closed")
            idx = int(row["frames"])
            blob = encode_png(image, {"event": event_id, "timestamp": iso(timestamp)})
            rel = f"events/{event_id}/{idx:06d}.png"
            (self.root / rel).write_bytes(blob)
            self._db.execute(
                "INSERT INTO frames VALUES (?, ?, ?, ?, ?, ?, ?)",
                (event_id, idx, timestamp, score, rel, sha256(blob), len(blob)),
            )
            self._db.execute(
                "UPDATE events SET frames = frames + 1, size_bytes = size_bytes + ?,"
                " peak_score = MAX(peak_score, ?) WHERE id = ?",
                (len(blob), score, event_id),
            )
            self._db.commit()
            return idx

    def finish_event(
        self,
        event_id: str,
        ended_at: float,
        zones: list[str],
        summary: dict[str, Any],
        preview: np.ndarray | None = None,
    ) -> EventRecord:
        with self._lock:
            row = self._row(event_id)
            if row["ended_at"] is not None:
                raise StoreError(f"event {event_id} is already closed")
            extra = 0
            if preview is not None:
                blob = encode_png(preview)
                (self.root / "events" / event_id / "preview.png").write_bytes(blob)
                extra = len(blob)
            self._db.execute(
                "UPDATE events SET ended_at = ?, zones = ?, summary = ?, size_bytes = size_bytes + ?"
                " WHERE id = ?",
                (ended_at, dumps(sorted(set(zones))), dumps(summary), extra, event_id),
            )
            self._db.commit()
            return self.get_event(event_id)

    def _row(self, event_id: str) -> sqlite3.Row:
        row = self._db.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
        if row is None:
            raise StoreError(f"unknown event {event_id!r}")
        return row

    @staticmethod
    def _record(row: sqlite3.Row) -> EventRecord:
        return EventRecord(
            id=row["id"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            frames=row["frames"],
            peak_score=row["peak_score"],
            zones=json.loads(row["zones"]),
            summary=json.loads(row["summary"]),
            size_bytes=row["size_bytes"],
            kept=bool(row["kept"]),
            reviewed=bool(row["reviewed"]),
            note=row["note"],
        )

    def get_event(self, event_id: str) -> EventRecord:
        with self._lock:
            return self._record(self._row(event_id))

    def list_events(
        self,
        limit: int = 50,
        offset: int = 0,
        since: float | None = None,
        until: float | None = None,
        zone: str | None = None,
        kept: bool | None = None,
        reviewed: bool | None = None,
    ) -> list[EventRecord]:
        sql = "SELECT * FROM events WHERE 1=1"
        args: list[Any] = []
        if since is not None:
            sql += " AND started_at >= ?"
            args.append(since)
        if until is not None:
            sql += " AND started_at < ?"
            args.append(until)
        if kept is not None:
            sql += " AND kept = ?"
            args.append(int(kept))
        if reviewed is not None:
            sql += " AND reviewed = ?"
            args.append(int(reviewed))
        sql += " ORDER BY started_at DESC, id DESC"
        with self._lock:
            rows = [self._record(r) for r in self._db.execute(sql, args)]
        if zone is not None:
            rows = [r for r in rows if zone in r.zones]
        return rows[offset : offset + limit]

    def count_events(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COUNT(*) FROM events").fetchone()[0])

    def frames(self, event_id: str) -> list[dict[str, Any]]:
        with self._lock:
            self._row(event_id)
            rows = self._db.execute(
                "SELECT idx, timestamp, score, path, sha256, size_bytes FROM frames"
                " WHERE event_id = ? ORDER BY idx",
                (event_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def frame_bytes(self, event_id: str, idx: int) -> bytes:
        with self._lock:
            row = self._db.execute(
                "SELECT path FROM frames WHERE event_id = ? AND idx = ?", (event_id, idx)
            ).fetchone()
        if row is None:
            raise StoreError(f"event {event_id!r} has no frame {idx}")
        return (self.root / row["path"]).read_bytes()

    def read_frame(self, event_id: str, idx: int) -> np.ndarray:
        image, _ = decode_png(self.frame_bytes(event_id, idx))
        return image

    def preview_bytes(self, event_id: str) -> bytes:
        self.get_event(event_id)
        path = self.root / "events" / event_id / "preview.png"
        if not path.exists():
            raise StoreError(f"event {event_id!r} has no preview yet")
        return path.read_bytes()

    def set_flags(
        self, event_id: str, kept: bool | None = None, reviewed: bool | None = None, note: str | None = None
    ) -> EventRecord:
        with self._lock:
            self._row(event_id)
            if kept is not None:
                self._db.execute("UPDATE events SET kept = ? WHERE id = ?", (int(kept), event_id))
            if reviewed is not None:
                self._db.execute("UPDATE events SET reviewed = ? WHERE id = ?", (int(reviewed), event_id))
            if note is not None:
                self._db.execute("UPDATE events SET note = ? WHERE id = ?", (note[:500], event_id))
            self._db.commit()
            return self.get_event(event_id)

    def delete_event(self, event_id: str) -> None:
        with self._lock:
            row = self._row(event_id)
            if row["ended_at"] is None:
                raise StoreError(f"event {event_id} is still recording")
            self._db.execute("DELETE FROM frames WHERE event_id = ?", (event_id,))
            self._db.execute("DELETE FROM events WHERE id = ?", (event_id,))
            self._db.commit()
            shutil.rmtree(self.root / "events" / event_id, ignore_errors=True)

    def export_event(self, event_id: str) -> bytes:
        """Return a zip archive with the frames, preview and a JSON manifest."""
        record = self.get_event(event_id)
        frames = self.frames(event_id)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
            manifest = {"event": record.to_dict(), "frames": frames}
            zf.writestr(f"{event_id}/event.json", dumps(manifest))
            for frame in frames:
                zf.write(self.root / frame["path"], f"{event_id}/{Path(frame['path']).name}")
            preview = self.root / "events" / event_id / "preview.png"
            if preview.exists():
                zf.write(preview, f"{event_id}/preview.png")
        return buf.getvalue()

    # Snapshots -------------------------------------------------------------

    def save_snapshot(self, image: np.ndarray, timestamp: float, reason: str = "manual") -> str:
        with self._lock:
            snap_id = self._new_id("snap-", timestamp, "snapshots")
            blob = encode_png(image, {"timestamp": iso(timestamp), "reason": reason})
            rel = f"snapshots/{snap_id}.png"
            (self.root / rel).write_bytes(blob)
            self._db.execute(
                "INSERT INTO snapshots VALUES (?, ?, ?, ?, ?, ?)",
                (snap_id, timestamp, reason, rel, sha256(blob), len(blob)),
            )
            self._db.commit()
            return snap_id

    def list_snapshots(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, timestamp, reason, size_bytes FROM snapshots ORDER BY timestamp DESC, id DESC"
                " LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) | {"iso": iso(r["timestamp"])} for r in rows]

    def snapshot_bytes(self, snap_id: str) -> bytes:
        with self._lock:
            row = self._db.execute("SELECT path FROM snapshots WHERE id = ?", (snap_id,)).fetchone()
        if row is None:
            raise StoreError(f"unknown snapshot {snap_id!r}")
        return (self.root / row["path"]).read_bytes()

    def delete_snapshots_before(self, timestamp: float) -> int:
        with self._lock:
            rows = self._db.execute("SELECT id, path FROM snapshots WHERE timestamp < ?", (timestamp,)).fetchall()
            for row in rows:
                (self.root / row["path"]).unlink(missing_ok=True)
            self._db.execute("DELETE FROM snapshots WHERE timestamp < ?", (timestamp,))
            self._db.commit()
            return len(rows)

    # Maintenance -----------------------------------------------------------

    def total_bytes(self) -> int:
        with self._lock:
            events = self._db.execute("SELECT COALESCE(SUM(size_bytes), 0) FROM events").fetchone()[0]
            snaps = self._db.execute("SELECT COALESCE(SUM(size_bytes), 0) FROM snapshots").fetchone()[0]
        return int(events) + int(snaps)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            row = self._db.execute(
                "SELECT COUNT(*) AS n, COALESCE(SUM(frames), 0) AS frames, COALESCE(SUM(kept), 0) AS kept,"
                " COALESCE(SUM(reviewed), 0) AS reviewed, MIN(started_at) AS oldest, MAX(started_at) AS newest"
                " FROM events"
            ).fetchone()
            snaps = self._db.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
        return {
            "events": row["n"],
            "frames": row["frames"],
            "kept": row["kept"],
            "unreviewed": row["n"] - row["reviewed"],
            "snapshots": snaps,
            "bytes": self.total_bytes(),
            "oldest": row["oldest"],
            "newest": row["newest"],
        }

    def _iter_files(self) -> Iterator[tuple[str, str]]:
        with self._lock:
            rows = self._db.execute("SELECT path, sha256 FROM frames UNION ALL SELECT path, sha256 FROM snapshots")
            items = [(r["path"], r["sha256"]) for r in rows]
        yield from items

    def verify(self) -> dict[str, Any]:
        """Check every indexed file against its recorded hash."""
        missing, corrupt, ok = [], [], 0
        for rel, digest in self._iter_files():
            path = self.root / rel
            if not path.exists():
                missing.append(rel)
            elif sha256(path.read_bytes()) != digest:
                corrupt.append(rel)
            else:
                ok += 1
        return {"ok": ok, "missing": missing, "corrupt": corrupt, "passed": not missing and not corrupt}

    def purge(
        self,
        now: float,
        max_events: int,
        max_bytes: int,
        max_age_s: float,
        protect_kept: bool = True,
    ) -> list[str]:
        """Delete closed events, oldest first, until all limits hold.

        Kept events are skipped when ``protect_kept`` is set, so the limits
        can stay exceeded if everything left is kept. Returns deleted ids.
        """
        deleted: list[str] = []
        with self._lock:
            rows = self._db.execute(
                "SELECT id, started_at, size_bytes, kept FROM events WHERE ended_at IS NOT NULL"
                " ORDER BY started_at, id"
            ).fetchall()
            count = self.count_events()
            total = self.total_bytes()
            for row in rows:
                too_old = now - row["started_at"] > max_age_s
                if not (too_old or count > max_events or total > max_bytes):
                    break
                if protect_kept and row["kept"]:
                    continue
                self.delete_event(row["id"])
                deleted.append(row["id"])
                count -= 1
                total -= row["size_bytes"]
        return deleted
