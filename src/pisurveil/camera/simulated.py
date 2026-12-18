"""A simulated outdoor camera looking at a driveway or garden.

The scene is a fixed background (sky, wall, door, path, a few bushes) with
a configurable number of moving objects that cross the view now and then.
Objects are plain shapes of different sizes; the simulator does not know or
care what they represent.

Things that make motion detection hard on a real camera are simulated too:

* sensor noise, so a static scene never gives identical frames;
* a day/night lighting cycle and, at night, the IR illuminator;
* brightness flicker from mains lighting or passing clouds;
* small random camera shake from wind on the mount.

The ground truth (object boxes in pixel coordinates) is returned with each
frame so tests can check detections against known answers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from pisurveil.camera.base import CameraBackend
from pisurveil.clock import Clock
from pisurveil.config import CameraConfig


@dataclass
class MovingObject:
    """One object that crosses the scene along a straight line."""

    width: float
    height: float
    color: tuple[float, float, float]
    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    active: bool = False

    def box(self) -> tuple[int, int, int, int]:
        """Return ``(x0, y0, x1, y1)``, exclusive at the far edge."""
        return (
            int(round(self.x - self.width / 2)),
            int(round(self.y - self.height / 2)),
            int(round(self.x + self.width / 2)),
            int(round(self.y + self.height / 2)),
        )


def render_background(width: int, height: int, rng: np.random.Generator) -> np.ndarray:
    """Build a static RGB float image in [0, 1]."""
    img = np.zeros((height, width, 3), dtype=np.float32)
    horizon = int(height * 0.35)
    # Sky gradient.
    t = np.linspace(0.0, 1.0, max(horizon, 1), dtype=np.float32)[:, None]
    img[:horizon, :, 0] = 0.55 + 0.15 * t
    img[:horizon, :, 1] = 0.70 + 0.10 * t
    img[:horizon, :, 2] = 0.90 - 0.05 * t
    # Ground with gentle texture.
    ground = rng.normal(0.0, 0.03, size=(height - horizon, width)).astype(np.float32)
    img[horizon:, :, 0] = 0.30 + ground
    img[horizon:, :, 1] = 0.45 + ground
    img[horizon:, :, 2] = 0.25 + ground
    # A wall with a door on the left third.
    wx1 = int(width * 0.35)
    img[int(height * 0.15) : int(height * 0.7), :wx1] = (0.72, 0.66, 0.58)
    dx0, dx1 = int(width * 0.12), int(width * 0.22)
    img[int(height * 0.35) : int(height * 0.7), dx0:dx1] = (0.35, 0.22, 0.15)
    # A path running towards the camera.
    for y in range(int(height * 0.7), height):
        frac = (y - height * 0.7) / max(height * 0.3, 1)
        half = int(width * (0.06 + 0.12 * frac))
        cx = int(width * 0.17 + frac * width * 0.25)
        img[y, max(cx - half, 0) : min(cx + half, width)] = (0.62, 0.60, 0.56)
    # Bushes.
    yy, xx = np.mgrid[0:height, 0:width]
    for _ in range(3):
        cx = rng.uniform(0.5, 0.95) * width
        cy = rng.uniform(0.45, 0.65) * height
        r = rng.uniform(0.05, 0.09) * width
        mask = (xx - cx) ** 2 + ((yy - cy) * 1.3) ** 2 < r * r
        img[mask] = (0.12, 0.32, 0.10)
    return np.clip(img, 0.0, 1.0)


class SimulatedCamera(CameraBackend):
    """Numpy-only camera that renders the scene described above."""

    def __init__(self, config: CameraConfig, clock: Clock | None = None) -> None:
        super().__init__(config.width, config.height, clock)
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.background = render_background(config.width, config.height, self.rng)
        self.objects = [self._new_object() for _ in range(config.objects)]
        self.ir_level = 0.0
        # Fixed light level used when the day cycle is off; tests can override.
        self.light_override: float | None = None
        self._scripted: list[MovingObject] = []

    # Scene control -------------------------------------------------------

    def _new_object(self) -> MovingObject:
        scale = self.rng.uniform(0.08, 0.2)
        w = max(3.0, self.width * scale * self.rng.uniform(0.4, 0.8))
        h = max(3.0, self.height * scale * self.rng.uniform(0.8, 1.6))
        color = tuple(float(c) for c in self.rng.uniform(0.0, 1.0, size=3))
        return MovingObject(w, h, color)  # type: ignore[arg-type]

    def _launch(self, obj: MovingObject) -> None:
        from_left = self.rng.random() < 0.5
        obj.x = -obj.width / 2 if from_left else self.width + obj.width / 2
        obj.y = self.rng.uniform(0.45, 0.9) * self.height
        speed = self.config.object_speed * self.rng.uniform(0.7, 1.3)
        obj.vx = speed if from_left else -speed
        obj.vy = self.rng.uniform(-0.3, 0.3) * speed
        obj.active = True

    def add_object(
        self,
        x: float,
        y: float,
        vx: float,
        vy: float,
        size: tuple[float, float] = (12.0, 20.0),
        color: tuple[float, float, float] = (0.95, 0.92, 0.85),
    ) -> MovingObject:
        """Add an object with a scripted path; it stays until it leaves the view."""
        obj = MovingObject(size[0], size[1], color, x, y, vx, vy, True)
        self._scripted.append(obj)
        return obj

    def clear_objects(self) -> None:
        self._scripted.clear()
        for obj in self.objects:
            obj.active = False

    def set_ir_level(self, level: float) -> None:
        self.ir_level = float(min(max(level, 0.0), 1.0))

    def light_level(self) -> float:
        """Ambient light in [0.05, 1] from the configured day cycle."""
        if self.light_override is not None:
            return self.light_override
        if self.config.day_length_s <= 0:
            return 1.0
        phase = (self.clock.now() % self.config.day_length_s) / self.config.day_length_s
        # Peak at phase 0.5 (noon), darkest at 0 and 1 (midnight).
        return 0.05 + 0.95 * max(0.0, math.sin(math.pi * phase)) ** 0.7

    # Rendering -----------------------------------------------------------

    def _step_objects(self) -> list[MovingObject]:
        visible = []
        for obj in self.objects:
            if not obj.active and self.rng.random() < self.config.activity:
                self._launch(obj)
        for obj in self.objects + self._scripted:
            if not obj.active:
                continue
            obj.x += obj.vx
            obj.y += obj.vy
            margin = max(obj.width, obj.height)
            if (
                obj.x < -margin
                or obj.x > self.width + margin
                or obj.y < -margin
                or obj.y > self.height + margin
            ):
                obj.active = False
                continue
            visible.append(obj)
        self._scripted = [o for o in self._scripted if o.active]
        return visible

    def _capture(self) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
        cfg = self.config
        img = self.background.copy()
        boxes = []
        for obj in self._step_objects():
            x0, y0, x1, y1 = obj.box()
            cx0, cy0 = max(x0, 0), max(y0, 0)
            cx1, cy1 = min(x1, self.width), min(y1, self.height)
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            img[cy0:cy1, cx0:cx1] = obj.color
            boxes.append([cx0, cy0, cx1, cy1])

        light = self.light_level()
        if cfg.flicker:
            light *= 1.0 + self.rng.uniform(-cfg.flicker / 2, cfg.flicker / 2)
        ambient = light
        if self.night_mode:
            grey = img.mean(axis=2, keepdims=True)
            img = np.repeat(grey, 3, axis=2)
            light = min(1.0, light + 0.7 * self.ir_level)
        img = img * light
        if cfg.noise:
            # A monochrome IR image has one noise value per pixel, not per channel.
            shape = (self.height, self.width, 1) if self.night_mode else img.shape
            img = img + self.rng.normal(0.0, cfg.noise, size=shape).astype(np.float32)

        shift = (0, 0)
        if cfg.shake_px:
            shift = tuple(int(v) for v in np.round(self.rng.normal(0.0, cfg.shake_px, size=2)))
            img = np.roll(img, shift, axis=(0, 1))

        out = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        metadata = {
            "light_level": round(float(light), 4),
            "ambient_light": round(float(ambient), 4),
            "ir_level": self.ir_level,
        }
        truth = {"boxes": boxes, "shift": list(shift)}
        return out, metadata, truth
