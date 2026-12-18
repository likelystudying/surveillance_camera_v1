from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from pisurveil.camera import CameraError, SimulatedCamera, create_camera
from pisurveil.camera.simulated import render_background
from pisurveil.config import CameraConfig


def test_capture_requires_start(clock):
    cam = SimulatedCamera(CameraConfig(objects=0), clock=clock)
    with pytest.raises(CameraError, match="not started"):
        cam.capture()


def test_frame_shape_and_metadata(camera, clock):
    f = camera.capture()
    assert f.image.shape == (120, 160, 3)
    assert f.image.dtype == np.uint8
    assert f.width == 160 and f.height == 120
    assert f.timestamp == clock.now()
    assert f.index == 0
    assert camera.capture().index == 1
    assert f.metadata["night_mode"] is False
    assert f.truth == {"boxes": [], "shift": [0, 0]}


def test_context_manager(clock):
    with SimulatedCamera(CameraConfig(objects=0), clock=clock) as cam:
        assert cam.started
    assert not cam.started


def test_same_seed_same_frames(clock):
    a = SimulatedCamera(CameraConfig(objects=0, seed=3), clock=clock)
    b = SimulatedCamera(CameraConfig(objects=0, seed=3), clock=clock)
    a.start()
    b.start()
    assert np.array_equal(a.capture().image, b.capture().image)


def test_noise_makes_frames_differ(camera):
    a, b = camera.capture().image, camera.capture().image
    assert not np.array_equal(a, b)
    assert np.abs(a.astype(int) - b.astype(int)).mean() < 6


def test_background_values_in_range():
    bg = render_background(64, 48, np.random.default_rng(0))
    assert bg.shape == (48, 64, 3)
    assert bg.min() >= 0.0 and bg.max() <= 1.0


def test_scripted_object_moves_and_leaves(camera):
    camera.add_object(10, 60, 10, 0, size=(10, 10))
    boxes = []
    for _ in range(30):
        boxes.append(camera.capture().truth["boxes"])
    assert boxes[0] == [[15, 55, 25, 65]]
    assert boxes[1][0][0] == 25
    assert boxes[-1] == []
    assert camera._scripted == []


def test_object_pixels_are_drawn(camera):
    camera.add_object(80, 60, 0, 0, size=(20, 20), color=(1.0, 1.0, 1.0))
    f = camera.capture()
    x0, y0, x1, y1 = f.truth["boxes"][0]
    assert f.image[y0:y1, x0:x1].mean() > 230


def test_clear_objects(camera):
    camera.add_object(80, 60, 0, 0)
    camera.clear_objects()
    assert camera.capture().truth["boxes"] == []


def test_random_objects_appear(clock):
    cam = SimulatedCamera(CameraConfig(objects=2, activity=1.0), clock=clock)
    cam.start()
    seen = sum(bool(cam.capture().truth["boxes"]) for _ in range(20))
    assert seen > 5


def test_day_cycle(clock):
    cam = SimulatedCamera(CameraConfig(objects=0, day_length_s=100.0), clock=clock)
    clock.set(1_800_000_000.0 - (1_800_000_000.0 % 100))  # midnight phase
    night = cam.light_level()
    clock.advance(50)  # noon
    noon = cam.light_level()
    assert night == pytest.approx(0.05)
    assert noon == pytest.approx(1.0)


def test_light_override_and_brightness(camera):
    bright = camera.capture().image.mean()
    camera.light_override = 0.2
    dark = camera.capture().image.mean()
    assert dark < bright * 0.4


def test_night_mode_is_grey_and_ir_brightens(camera):
    camera.light_override = 0.1
    camera.set_night_mode(True)
    dark = camera.capture()
    assert dark.metadata["night_mode"] is True
    img = dark.image.astype(int)
    assert np.abs(img[..., 0] - img[..., 1]).mean() < 4
    camera.set_ir_level(1.0)
    lit = camera.capture().image
    assert lit.mean() > dark.image.mean() * 3
    camera.set_ir_level(5.0)
    assert camera.ir_level == 1.0


def test_shake_reports_shift(quiet_config, clock):
    cam = SimulatedCamera(replace(quiet_config.camera, shake_px=3.0), clock=clock)
    cam.start()
    shifts = [tuple(cam.capture().truth["shift"]) for _ in range(10)]
    assert any(s != (0, 0) for s in shifts)


def test_flicker_changes_light(quiet_config, clock):
    cam = SimulatedCamera(replace(quiet_config.camera, flicker=0.4, noise=0.0), clock=clock)
    cam.start()
    levels = {cam.capture().metadata["light_level"] for _ in range(5)}
    assert len(levels) > 1


def test_describe(camera):
    camera.capture()
    d = camera.describe()
    assert d["backend"] == "SimulatedCamera"
    assert d["frames"] == 1


def test_factory(clock):
    assert isinstance(create_camera(CameraConfig(), clock), SimulatedCamera)
    pi = create_camera(CameraConfig(backend="picamera2"), clock)
    with pytest.raises(CameraError, match="picamera2"):
        pi.start()
