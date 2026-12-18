"""Turns per-frame motion results into recorded events.

State machine::

    IDLE --motion--> PENDING --trigger_frames in a row--> RECORDING
    PENDING --no motion--> IDLE
    RECORDING --no motion--> POST_ROLL --motion--> RECORDING
    POST_ROLL --post_roll_frames quiet--> COOLDOWN (event closed)
    RECORDING/POST_ROLL --max_event_frames--> COOLDOWN (event closed)
    COOLDOWN --cooldown_s elapsed--> IDLE

The last ``pre_roll_frames`` frames are always buffered so a clip starts a
moment before the motion was confirmed. Frames are stored after privacy
masking, optionally with motion boxes drawn on them.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import numpy as np

from pisurveil import imaging
from pisurveil.camera.base import Frame
from pisurveil.config import RecordingConfig
from pisurveil.detection.base import MotionResult
from pisurveil.detection.tracker import CentroidTracker
from pisurveil.storage.store import EventRecord, EventStore

PREVIEW_TILES = 8


class RecorderState(str, Enum):
    IDLE = "idle"
    PENDING = "pending"
    RECORDING = "recording"
    POST_ROLL = "post_roll"
    COOLDOWN = "cooldown"


@dataclass
class _Buffered:
    image: np.ndarray
    timestamp: float
    score: float


@dataclass
class _OpenEvent:
    event_id: str
    started_at: float
    frames_seen: int = 0
    frames_written: int = 0
    motion_frames: int = 0
    zones: set[str] = field(default_factory=set)
    preview: list[np.ndarray] = field(default_factory=list)
    pir_confirmed: bool = False


EventCallback = Callable[[str, dict[str, Any]], None]


class EventRecorder:
    def __init__(
        self,
        config: RecordingConfig,
        store: EventStore,
        on_event: EventCallback | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.on_event = on_event or (lambda kind, data: None)
        self.state = RecorderState.IDLE
        self.pre_roll: deque[_Buffered] = deque(maxlen=max(config.pre_roll_frames, 1))
        self.tracker = CentroidTracker()
        self.current: _OpenEvent | None = None
        self._streak = 0
        self._quiet = 0
        self._cooldown_until = 0.0
        self.events_closed = 0

    # Helpers ---------------------------------------------------------------

    def _annotate(self, frame_image: np.ndarray, result: MotionResult) -> np.ndarray:
        image = frame_image.copy()
        if self.config.draw_boxes:
            for box in result.boxes():
                imaging.draw_box(image, box)
        return image

    def _write(self, image: np.ndarray, timestamp: float, score: float) -> None:
        assert self.current is not None
        ev = self.current
        if ev.frames_seen % self.config.keep_every == 0:
            self.store.add_frame(ev.event_id, image, timestamp, score)
            ev.frames_written += 1
            if len(ev.preview) < PREVIEW_TILES * 4:
                ev.preview.append(image)
        ev.frames_seen += 1

    def _open(self, timestamp: float) -> None:
        start = self.pre_roll[0].timestamp if self.pre_roll and self.config.pre_roll_frames else timestamp
        event_id = self.store.create_event(start)
        self.current = _OpenEvent(event_id, start)
        self.tracker.reset()
        if self.config.pre_roll_frames:
            for item in list(self.pre_roll):
                self._write(item.image, item.timestamp, item.score)
        self.pre_roll.clear()
        self.state = RecorderState.RECORDING
        self.on_event("event_started", {"event_id": event_id, "started_at": start})

    def _close(self, timestamp: float, reason: str) -> EventRecord:
        assert self.current is not None
        ev = self.current
        tracks = [t.to_dict() for t in self.tracker.close_all() if len(t.points) >= 2]
        directions = sorted({t["direction"] for t in tracks})
        preview = None
        if ev.preview:
            step = max(1, len(ev.preview) // PREVIEW_TILES)
            preview = imaging.contact_sheet(ev.preview[::step][:PREVIEW_TILES], columns=4)
        summary = {
            "motion_frames": ev.motion_frames,
            "frames_seen": ev.frames_seen,
            "tracks": tracks,
            "directions": directions,
            "close_reason": reason,
            "pir_confirmed": ev.pir_confirmed,
        }
        record = self.store.finish_event(ev.event_id, timestamp, sorted(ev.zones), summary, preview)
        self.current = None
        self.events_closed += 1
        self.state = RecorderState.COOLDOWN
        self._cooldown_until = timestamp + self.config.cooldown_s
        self._streak = 0
        self._quiet = 0
        self.on_event("event_finished", record.to_dict())
        return record

    # Main entry point ------------------------------------------------------

    def update(
        self,
        frame: Frame,
        image: np.ndarray,
        result: MotionResult,
        armed: bool = True,
        pir: bool | None = None,
    ) -> EventRecord | None:
        """Feed one frame. ``image`` is the privacy-masked frame to store.

        Returns the event record when this frame closed an event.
        """
        ts = frame.timestamp
        annotated = self._annotate(image, result) if result.motion else image
        motion = result.motion and armed

        if self.state is RecorderState.COOLDOWN:
            if ts >= self._cooldown_until:
                self.state = RecorderState.IDLE
            else:
                self._buffer(image, ts, result.score)
                return None

        if self.state in (RecorderState.IDLE, RecorderState.PENDING):
            if motion:
                self._streak += 1
                self.state = RecorderState.PENDING
                if self._streak >= self.config.trigger_frames:
                    self._open(ts)
                    # fall through to record this frame below
                else:
                    self._buffer(annotated, ts, result.score)
                    return None
            else:
                self._streak = 0
                self.state = RecorderState.IDLE
                self._buffer(image, ts, result.score)
                return None

        if not armed:
            return self._close(ts, "disarmed")

        ev = self.current
        assert ev is not None
        self._write(annotated, ts, result.score)
        if pir:
            ev.pir_confirmed = True
        if result.motion:
            ev.motion_frames += 1
            ev.zones.update(result.zones)
            self.tracker.update([r.scaled(result.scale) for r in result.regions], ts)
            self._quiet = 0
            self.state = RecorderState.RECORDING
        else:
            self.tracker.update([], ts)
            self._quiet += 1
            self.state = RecorderState.POST_ROLL
            if self._quiet >= self.config.post_roll_frames:
                return self._close(ts, "quiet")
        if ev.frames_seen >= self.config.max_event_frames:
            return self._close(ts, "max_length")
        return None

    def _buffer(self, image: np.ndarray, ts: float, score: float) -> None:
        if self.config.pre_roll_frames:
            self.pre_roll.append(_Buffered(image, ts, score))

    def flush(self, timestamp: float) -> EventRecord | None:
        """Close an open event, for example on shutdown."""
        if self.current is None:
            return None
        return self._close(timestamp, "shutdown")

    def describe(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "current_event": self.current.event_id if self.current else None,
            "events_closed": self.events_closed,
            "pre_roll_buffered": len(self.pre_roll) if self.config.pre_roll_frames else 0,
        }
