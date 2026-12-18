from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from pisurveil.config import DetectionConfig, ZoneConfig
from pisurveil.detection import (
    CentroidTracker,
    MotionDetector,
    PrivacyMask,
    ZoneSet,
    available,
    create,
    register,
)
from pisurveil.config import MaskConfig
from pisurveil.imaging import Region, box_iou

METHODS = ["frame_diff", "running_average", "gaussian_background"]


def scene(value: int = 100, box: tuple[int, int, int, int] | None = None, noise: float = 0.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    img = np.full((60, 80, 3), value, dtype=np.float32)
    if noise:
        img += rng.normal(0, noise, size=img.shape)
    if box:
        x0, y0, x1, y1 = box
        img[y0:y1, x0:x1] = 230
    return np.clip(img, 0, 255).astype(np.uint8)


def settle(det: MotionDetector, frames: int = 8, **kwargs) -> None:
    for i in range(frames):
        det.process(scene(noise=2.0, seed=i, **kwargs))


def cfg(method: str, **kwargs) -> DetectionConfig:
    base = DetectionConfig(method=method, downscale=1, warmup_frames=3, min_area=4)
    return replace(base, **kwargs)


def test_registry_has_classical_methods():
    assert set(METHODS) <= set(available())
    with pytest.raises(ValueError, match="unknown detector"):
        create(replace(DetectionConfig(), method="nope"))


def test_register_requires_name():
    class Nameless(MotionDetector):
        def _reset(self):
            pass

        def _foreground(self, gray):
            return gray > 0

    with pytest.raises(ValueError):
        register(Nameless)


@pytest.mark.parametrize("method", METHODS)
def test_warmup_reports_no_motion(method):
    det = create(cfg(method, warmup_frames=4))
    results = [det.process(scene(box=(10, 10, 30, 30))) for _ in range(4)]
    assert all(r.warming_up and not r.motion for r in results)


@pytest.mark.parametrize("method", METHODS)
def test_static_noisy_scene_has_no_motion(method):
    det = create(cfg(method))
    settle(det)
    results = [det.process(scene(noise=2.0, seed=100 + i)) for i in range(10)]
    assert not any(r.motion for r in results)


@pytest.mark.parametrize("method", METHODS)
def test_moving_object_is_detected(method):
    det = create(cfg(method))
    settle(det)
    hits = 0
    for step in range(6):
        x = 5 + step * 8
        r = det.process(scene(box=(x, 20, x + 12, 40), noise=2.0, seed=50 + step))
        hits += r.motion
    assert hits >= 5


@pytest.mark.parametrize("method", ["running_average", "gaussian_background"])
def test_background_methods_box_the_whole_object(method):
    det = create(cfg(method))
    settle(det)
    r = det.process(scene(box=(30, 20, 50, 40), noise=2.0, seed=99))
    assert r.motion
    assert box_iou(r.boxes()[0], (30, 20, 50, 40)) > 0.6


def test_frame_diff_misses_a_stopped_object():
    det = create(cfg("frame_diff"))
    settle(det)
    assert det.process(scene(box=(30, 20, 50, 40))).motion
    assert not det.process(scene(box=(30, 20, 50, 40))).motion


def test_running_average_absorbs_stopped_object_eventually():
    det = create(cfg("running_average", adapt_rate=0.5))
    settle(det)
    results = [det.process(scene(box=(30, 20, 50, 40))) for _ in range(200)]
    assert results[0].motion
    assert not results[-1].motion
    assert det.background_image() is not None


def test_gaussian_background_image():
    det = create(cfg("gaussian_background"))
    assert det.background_image() is None
    settle(det)
    bg = det.background_image()
    assert bg.shape == (60, 80)
    assert abs(int(bg.mean()) - 100) <= 2


@pytest.mark.parametrize("method", METHODS)
def test_global_light_change_is_not_motion(method):
    det = create(cfg(method))
    settle(det)
    r = det.process(scene(value=220))
    assert r.global_change
    assert not r.motion
    # The detector re-settles afterwards.
    assert det.frames_seen == 0


def test_min_area_filters_small_changes():
    det = create(cfg("gaussian_background", min_area=50, morph_open=0))
    settle(det)
    r = det.process(scene(box=(10, 10, 14, 14)))
    assert not r.motion
    assert r.regions == []


def test_morph_open_removes_single_pixels():
    det = create(cfg("gaussian_background", min_area=1, morph_open=1, blur_sigma=0))
    settle(det)
    img = scene()
    img[30, 40] = 255
    assert not det.process(img).motion


def test_downscale_maps_boxes_back():
    det = create(cfg("running_average", downscale=2))
    settle(det)
    r = det.process(scene(box=(20, 20, 40, 40)))
    assert r.scale == 2
    x0, y0, x1, y1 = r.boxes()[0]
    assert 16 <= x0 <= 22 and 38 <= x1 <= 44


def test_result_to_dict():
    det = create(cfg("running_average"))
    settle(det)
    d = det.process(scene(box=(20, 20, 40, 40))).to_dict()
    assert d["motion"] is True
    assert d["regions"][0]["area"] > 100
    assert set(d) >= {"changed_fraction", "zones", "global_change"}


def test_reset_restarts_warmup():
    det = create(cfg("gaussian_background"))
    settle(det)
    det.reset()
    assert det.process(scene()).warming_up
    assert det.describe()["frames_seen"] == 1


# Zones -----------------------------------------------------------------------

LEFT = ZoneConfig("left", ((0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)))
RIGHT_EXCLUDE = ZoneConfig("right", ((0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)), kind="exclude")


def test_zone_set_active_area():
    zs = ZoneSet.from_config((LEFT,), 80, 60)
    assert zs.active_pixels == 40 * 60
    assert ZoneSet.from_config((), 80, 60).active_pixels == 80 * 60
    ex = ZoneSet.from_config((RIGHT_EXCLUDE,), 80, 60)
    assert ex.active_pixels == 40 * 60
    assert ex.describe()[0]["kind"] == "exclude"


def test_zone_fractions_and_triggers():
    zs = ZoneSet.from_config((LEFT,), 80, 60)
    motion = np.zeros((60, 80), dtype=bool)
    motion[0:6, 0:40] = True
    assert zs.fractions(motion)["left"] == pytest.approx(0.1)
    assert zs.triggered_zones(motion, 0.05) == ["left"]
    assert zs.triggered_zones(motion, 0.2) == []


def test_zone_sensitivity_override():
    door = ZoneConfig("door", LEFT.points, sensitivity=0.5)
    zs = ZoneSet.from_config((door,), 80, 60)
    motion = np.zeros((60, 80), dtype=bool)
    motion[0:20, 0:40] = True
    assert zs.triggered_zones(motion, 0.01) == []
    motion[:, 0:40] = True
    assert zs.triggered_zones(motion, 0.01) == ["door"]


def test_motion_outside_include_zone_is_ignored():
    det = create(cfg("running_average"), (LEFT,))
    settle(det)
    outside = det.process(scene(box=(55, 20, 75, 40)))
    assert not outside.motion
    inside = det.process(scene(box=(5, 20, 25, 40)))
    assert inside.motion
    assert inside.zones == ["left"]


def test_exclude_zone_suppresses_motion():
    det = create(cfg("running_average"), (RIGHT_EXCLUDE,))
    settle(det)
    assert not det.process(scene(box=(55, 20, 75, 40))).motion


def test_privacy_mask_blacks_out_area():
    mask = PrivacyMask((MaskConfig("m", ((0, 0), (0.5, 0), (0.5, 0.5), (0, 0.5))),), 80, 60)
    img = np.full((60, 80, 3), 200, dtype=np.uint8)
    out = mask.apply(img)
    assert out[5, 5].sum() == 0
    assert out[50, 70].sum() == 600
    assert img[5, 5].sum() == 600
    empty = PrivacyMask((), 80, 60)
    assert empty.empty and empty.apply(img) is img


# Tracking --------------------------------------------------------------------


def region(cx: float, cy: float, area: int = 50) -> Region:
    return Region(1, area, int(cx) - 3, int(cy) - 3, int(cx) + 3, int(cy) + 3, cx, cy)


def test_tracker_follows_one_object():
    t = CentroidTracker(max_distance=20)
    for i in range(5):
        t.update([region(10 + i * 10, 30)], float(i))
    tracks = t.close_all()
    assert len(tracks) == 1
    tr = tracks[0]
    assert tr.direction() == "left_to_right"
    assert tr.path_length == pytest.approx(40)
    assert tr.dwell == 4.0
    assert tr.to_dict()["frames"] == 5


def test_tracker_two_objects_keep_ids():
    t = CentroidTracker(max_distance=15)
    for i in range(4):
        t.update([region(10 + i * 5, 10), region(70 - i * 5, 50)], float(i))
    tracks = sorted(t.close_all(), key=lambda x: x.track_id)
    assert [tr.direction() for tr in tracks] == ["left_to_right", "right_to_left"]


def test_tracker_closes_lost_tracks_and_starts_new():
    t = CentroidTracker(max_distance=10, max_missed=1)
    t.update([region(10, 10)], 0.0)
    t.update([], 1.0)
    t.update([], 2.0)
    assert t.active == {}
    assert len(t.finished) == 1
    t.update([region(50, 50)], 3.0)
    assert list(t.active) == [2]


def test_tracker_gate_creates_new_track_for_jump():
    t = CentroidTracker(max_distance=10)
    t.update([region(10, 10)], 0.0)
    t.update([region(60, 60)], 1.0)
    assert len(t.active) == 2


@pytest.mark.parametrize(
    "points,expected",
    [
        ([(10, 10), (11, 11)], "stationary"),
        ([(10, 10), (10, 40)], "top_to_bottom"),
        ([(10, 40), (10, 10)], "bottom_to_top"),
        ([(40, 10), (10, 12)], "right_to_left"),
    ],
)
def test_track_direction(points, expected):
    t = CentroidTracker()
    for i, (x, y) in enumerate(points):
        t.update([region(x, y)], float(i))
    assert t.close_all()[0].direction() == expected


def test_tracker_validation_and_reset():
    with pytest.raises(ValueError):
        CentroidTracker(max_distance=0)
    t = CentroidTracker()
    t.update([region(1, 1)], 0.0)
    t.reset()
    assert t.active == {} and t.close_all() == []
