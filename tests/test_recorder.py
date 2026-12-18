from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from pisurveil.camera.base import Frame
from pisurveil.config import RecordingConfig
from pisurveil.detection.base import MotionResult
from pisurveil.imaging import Region
from pisurveil.services.recorder import EventRecorder, RecorderState

from conftest import solid

CFG = RecordingConfig(pre_roll_frames=2, post_roll_frames=3, trigger_frames=2, cooldown_s=1.0, max_event_frames=50)


class Feeder:
    def __init__(self, recorder: EventRecorder) -> None:
        self.recorder = recorder
        self.t = 1_800_000_000.0
        self.index = 0
        self.closed = []

    def feed(self, motion: bool, x: float = 10.0, armed: bool = True, pir=None):
        regions = [Region(1, 40, int(x) - 3, 10, int(x) + 3, 20, x, 15.0)] if motion else []
        result = MotionResult(motion, 0.05 if motion else 0.0, regions, ["path"] if motion else [], scale=1)
        frame = Frame(solid(50 + self.index % 100), self.t, self.index)
        record = self.recorder.update(frame, frame.image, result, armed=armed, pir=pir)
        self.t += 0.2
        self.index += 1
        if record is not None:
            self.closed.append(record)
        return record


@pytest.fixture
def events(store):
    seen = []
    rec = EventRecorder(CFG, store, lambda kind, data: seen.append((kind, data)))
    return rec, Feeder(rec), seen


def test_single_motion_frame_does_not_open(events):
    rec, f, _ = events
    f.feed(True)
    assert rec.state is RecorderState.PENDING
    f.feed(False)
    assert rec.state is RecorderState.IDLE
    assert rec.current is None


def test_full_event_cycle(events, store):
    rec, f, seen = events
    for _ in range(3):
        f.feed(False)
    for i in range(5):
        f.feed(True, x=10 + i * 8)
    assert rec.state is RecorderState.RECORDING
    for _ in range(3):
        f.feed(False)
    assert rec.state is RecorderState.COOLDOWN
    assert len(f.closed) == 1
    record = f.closed[0]
    # pre-roll (2: one idle frame + the pending frame) + 4 recorded motion frames + 3 quiet
    assert record.frames == 2 + 4 + 3
    assert record.zones == ["path"]
    assert record.summary["close_reason"] == "quiet"
    assert record.summary["motion_frames"] == 4
    assert record.summary["directions"] == ["left_to_right"]
    assert [k for k, _ in seen] == ["event_started", "event_finished"]
    assert store.preview_bytes(record.id).startswith(b"\x89PNG")


def test_pre_roll_starts_event_early(events):
    rec, f, seen = events
    f.feed(False)
    f.feed(False)
    start_of_pending = f.t
    f.feed(True)
    f.feed(True)
    started = seen[0][1]["started_at"]
    assert started < start_of_pending


def test_motion_during_post_roll_continues_event(events):
    rec, f, _ = events
    f.feed(True)
    f.feed(True)
    f.feed(False)
    f.feed(False)
    assert rec.state is RecorderState.POST_ROLL
    f.feed(True)
    assert rec.state is RecorderState.RECORDING
    assert f.closed == []


def test_cooldown_blocks_new_event(events):
    rec, f, _ = events
    f.feed(True)
    f.feed(True)
    for _ in range(3):
        f.feed(False)
    assert rec.state is RecorderState.COOLDOWN
    f.feed(True)
    f.feed(True)
    assert rec.current is None
    for _ in range(4):
        f.feed(False)
    assert rec.state is RecorderState.IDLE
    f.feed(True)
    f.feed(True)
    assert rec.current is not None


def test_max_length_splits_event(store):
    rec = EventRecorder(replace(CFG, max_event_frames=5, cooldown_s=0.0), store)
    f = Feeder(rec)
    for i in range(12):
        f.feed(True, x=5 + i)
    assert f.closed[0].summary["close_reason"] == "max_length"
    assert f.closed[0].frames == 5


def test_disarm_closes_event(events):
    rec, f, _ = events
    f.feed(True)
    f.feed(True)
    f.feed(True, armed=False)
    assert f.closed[0].summary["close_reason"] == "disarmed"


def test_disarmed_motion_does_not_open(events):
    rec, f, _ = events
    for _ in range(5):
        f.feed(True, armed=False)
    assert rec.current is None
    assert rec.state is RecorderState.IDLE


def test_keep_every_thins_frames(store):
    rec = EventRecorder(replace(CFG, keep_every=2, pre_roll_frames=0), store)
    f = Feeder(rec)
    for _ in range(6):
        f.feed(True)
    for _ in range(3):
        f.feed(False)
    # 5 motion frames + 3 quiet frames seen while recording, every 2nd kept.
    assert f.closed[0].frames == 4
    assert f.closed[0].summary["frames_seen"] == 8


def test_no_pre_roll(store):
    rec = EventRecorder(replace(CFG, pre_roll_frames=0), store)
    f = Feeder(rec)
    f.feed(False)
    f.feed(True)
    f.feed(True)
    assert rec.describe()["pre_roll_buffered"] == 0
    assert store.get_event(rec.current.event_id).frames == 1


def test_boxes_are_drawn_on_motion_frames(store):
    rec = EventRecorder(replace(CFG, pre_roll_frames=0, trigger_frames=1), store)
    f = Feeder(rec)
    f.feed(True, x=20)
    img = store.read_frame(rec.current.event_id, 0)
    assert tuple(img[10, 20]) == (255, 64, 0)


def test_pir_confirmation_recorded(events):
    rec, f, _ = events
    f.feed(True)
    f.feed(True, pir=True)
    f.flush = rec.flush(f.t)
    assert f.flush.summary["pir_confirmed"] is True
    assert f.flush.summary["close_reason"] == "shutdown"


def test_flush_without_event(events):
    rec, f, _ = events
    assert rec.flush(f.t) is None


def test_describe(events):
    rec, f, _ = events
    f.feed(True)
    f.feed(True)
    d = rec.describe()
    assert d["state"] == "recording"
    assert d["current_event"].startswith("evt-")
