from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pisurveil.camera.simulated import SimulatedCamera
from pisurveil.clock import ManualClock
from pisurveil.config import CameraConfig, Config, DetectionConfig, RecordingConfig
from pisurveil.services.app import Application
from pisurveil.storage.store import EventStore

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


@pytest.fixture
def quiet_config(tmp_path: Path) -> Config:
    """Default config with no random objects, so motion only comes from the test."""
    return replace(
        Config(),
        camera=replace(CameraConfig(), objects=0),
        detection=replace(DetectionConfig(), warmup_frames=5),
        recording=replace(RecordingConfig(), pre_roll_frames=3, post_roll_frames=4, cooldown_s=0.5),
    ).validate()


@pytest.fixture
def camera(quiet_config: Config, clock: ManualClock) -> SimulatedCamera:
    cam = SimulatedCamera(quiet_config.camera, clock=clock)
    cam.start()
    return cam


@pytest.fixture
def store(tmp_path: Path) -> EventStore:
    s = EventStore(tmp_path / "store")
    yield s
    s.close()


@pytest.fixture
def app(quiet_config: Config, clock: ManualClock, tmp_path: Path) -> Application:
    a = Application(quiet_config, clock=clock, data_root=tmp_path / "data")
    yield a
    a.close()


def solid(value: int, width: int = 64, height: int = 48) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


def walk_object(app: Application, frames: int = 40, speed: float = 5.0) -> None:
    """Settle the background, then send one object left to right."""
    app.monitor.run_frames(app.config.detection.warmup_frames + 3)
    app.camera.add_object(0.0, app.config.camera.height * 0.6, speed, 0.0)
    app.monitor.run_frames(frames)
