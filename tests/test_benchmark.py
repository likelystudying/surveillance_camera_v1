from __future__ import annotations

import pytest

from pisurveil.benchmark import BenchmarkResult, compare, run_benchmark, scenario_events
from pisurveil.config import Config


def test_scenario_scales_with_length():
    ev = scenario_events(100)
    assert sorted(ev) == [15, 40, 55, 80]
    assert "light" in ev[40]


def test_result_rates():
    r = BenchmarkResult("x", frames=10, hits=3, misses=1, false_alarms=2, iou_sum=1.5)
    assert r.hit_rate == 0.75
    assert r.false_alarm_rate == pytest.approx(2 / 6)
    assert r.box_overlap == 0.5
    empty = BenchmarkResult("y", frames=0)
    assert empty.hit_rate == 0.0 and empty.false_alarm_rate == 0.0 and empty.box_overlap == 0.0
    assert set(r.to_dict()) >= {"hit_rate", "false_alarm_rate", "box_overlap"}


def test_background_methods_beat_frame_diff():
    results = {r.detector: r for r in compare(Config(), ["frame_diff", "gaussian_background"], frames=200)}
    assert results["gaussian_background"].hit_rate > results["frame_diff"].hit_rate
    assert results["gaussian_background"].hit_rate > 0.9
    assert results["gaussian_background"].false_alarm_rate < 0.05


def test_lighting_step_is_flagged_as_global_change():
    r = run_benchmark(Config(), "running_average", frames=200)
    assert r.global_changes >= 1
    assert r.frames == 200
