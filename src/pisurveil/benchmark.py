"""Compare detectors on a scripted simulated scene with known answers.

The simulator knows where every object is, so for each frame we know
whether motion *should* be reported. A run counts:

* ``hits``: frames with an object in view where motion was reported;
* ``misses``: frames with an object in view and no motion reported;
* ``false_alarms``: frames with nothing in view where motion was reported;
* ``box_overlap``: mean IoU between the largest detected box and the
  nearest true box, over hit frames.

The scenario includes a lighting step and flicker so the numbers show how a
detector copes with the things that cause false alarms at home.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from pisurveil.camera.simulated import SimulatedCamera
from pisurveil.clock import ManualClock
from pisurveil.config import Config
from pisurveil.detection import create
from pisurveil.imaging import box_iou


@dataclass
class BenchmarkResult:
    detector: str
    frames: int
    hits: int = 0
    misses: int = 0
    false_alarms: int = 0
    global_changes: int = 0
    iou_sum: float = 0.0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    @property
    def false_alarm_rate(self) -> float:
        quiet = self.frames - self.hits - self.misses
        return self.false_alarms / quiet if quiet else 0.0

    @property
    def box_overlap(self) -> float:
        return self.iou_sum / self.hits if self.hits else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "detector": self.detector,
            "frames": self.frames,
            "hits": self.hits,
            "misses": self.misses,
            "false_alarms": self.false_alarms,
            "global_changes": self.global_changes,
            "hit_rate": round(self.hit_rate, 4),
            "false_alarm_rate": round(self.false_alarm_rate, 4),
            "box_overlap": round(self.box_overlap, 4),
        }


def scenario_events(frames: int) -> dict[int, dict[str, Any]]:
    """Frame index -> action for the standard scenario, scaled to ``frames``."""
    f = lambda frac: int(frames * frac)  # noqa: E731
    return {
        f(0.15): {"object": (0.0, 0.6, 4.0, 0.0)},
        f(0.40): {"light": 0.55},
        f(0.55): {"object": (1.0, 0.75, -5.0, -0.3)},
        f(0.80): {"object": (0.0, 0.5, 3.0, 0.5)},
    }


def run_benchmark(config: Config, method: str, frames: int = 200, warmup: int = 20) -> BenchmarkResult:
    cam_cfg = replace(config.camera, objects=0, flicker=max(config.camera.flicker, 0.02))
    det_cfg = replace(config.detection, method=method)
    camera = SimulatedCamera(cam_cfg, clock=ManualClock())
    camera.start()
    detector = create(det_cfg, config.zones)
    actions = scenario_events(frames)
    result = BenchmarkResult(method, frames)
    for _ in range(warmup):
        detector.process(camera.capture().image)
    for i in range(frames):
        action = actions.get(i, {})
        if "object" in action:
            x, y, vx, vy = action["object"]
            camera.add_object(x * cam_cfg.width, y * cam_cfg.height, vx, vy)
        if "light" in action:
            camera.light_override = action["light"]
        frame = camera.capture()
        out = detector.process(frame.image)
        truth = frame.truth["boxes"]
        if out.global_change:
            result.global_changes += 1
        if truth:
            if out.motion:
                result.hits += 1
                boxes = out.boxes()
                if boxes:
                    best = max(box_iou(boxes[0], tuple(t)) for t in truth)
                    result.iou_sum += best
            else:
                result.misses += 1
        elif out.motion:
            result.false_alarms += 1
    return result


def compare(config: Config, methods: list[str], frames: int = 200) -> list[BenchmarkResult]:
    return [run_benchmark(config, m, frames) for m in methods]
