"""System log of what the camera did: arming, events, faults, IR switching.

Entries are kept in memory (a bounded ring) and appended to a JSON-lines
file in the storage root, so the history survives a restart. Subscribers
are called synchronously for every entry; that is where a local buzzer or a
notification relay would hook in.
"""

from __future__ import annotations

import json
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from pisurveil.clock import Clock, iso

LEVELS = ("info", "warning", "alert")


@dataclass
class LogEntry:
    seq: int
    timestamp: float
    kind: str
    level: str
    message: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "timestamp": self.timestamp,
            "iso": iso(self.timestamp),
            "kind": self.kind,
            "level": self.level,
            "message": self.message,
            "data": self.data,
        }


Subscriber = Callable[[LogEntry], None]


class SystemLog:
    def __init__(self, clock: Clock, path: str | Path | None = None, capacity: int = 1000) -> None:
        self.clock = clock
        self.path = Path(path) if path else None
        self._entries: deque[LogEntry] = deque(maxlen=capacity)
        self._seq = 0
        self._lock = threading.Lock()
        self._subscribers: list[Subscriber] = []
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def subscribe(self, fn: Subscriber) -> Callable[[], None]:
        self._subscribers.append(fn)
        return lambda: self._subscribers.remove(fn)

    def add(self, kind: str, message: str, level: str = "info", **data: Any) -> LogEntry:
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}")
        with self._lock:
            self._seq += 1
            entry = LogEntry(self._seq, self.clock.now(), kind, level, message, data)
            self._entries.append(entry)
            if self.path is not None:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry.to_dict(), default=str) + "\n")
        for fn in list(self._subscribers):
            try:
                fn(entry)
            except Exception:  # noqa: BLE001 - a bad subscriber must not stop the camera
                pass
        return entry

    def entries(self, since: int = 0, kind: str | None = None, level: str | None = None) -> list[LogEntry]:
        with self._lock:
            items = list(self._entries)
        return [
            e
            for e in items
            if e.seq > since and (kind is None or e.kind == kind) and (level is None or e.level == level)
        ]

    @property
    def last_seq(self) -> int:
        return self._seq
