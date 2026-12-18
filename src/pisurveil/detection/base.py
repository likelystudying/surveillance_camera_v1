"""Motion detector interface and the shared pre/post-processing.

Every detector follows the same steps:

1. convert the frame to grey, downscale it and blur it to suppress noise;
2. produce a per-pixel *foreground* mask (this is the only method-specific
   step, :meth:`MotionDetector._foreground`);
3. clean the mask with a morphological open and close;
4. drop pixels outside the active zones, find connected regions and drop
   regions smaller than ``min_area``;
5. decide whether the frame shows motion, or a global change such as a light
   switching on, which should not count.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from pisurveil.config import DetectionConfig, ZoneConfig
from pisurveil.detection.zones import ZoneSet
from pisurveil import imaging
from pisurveil.imaging import Region


@dataclass
class MotionResult:
    motion: bool
    changed_fraction: float
    regions: list[Region] = field(default_factory=list)
    zones: list[str] = field(default_factory=list)
    global_change: bool = False
    warming_up: bool = False
    # Foreground mask at detector resolution, after zones and cleaning.
    mask: np.ndarray | None = None
    # Factor that maps detector coordinates back to frame pixels.
    scale: int = 1

    @property
    def score(self) -> float:
        """A single number for ranking events: fraction of active area changed."""
        return self.changed_fraction

    def boxes(self) -> list[tuple[int, int, int, int]]:
        """Region boxes in full-frame pixel coordinates."""
        return [r.scaled(self.scale).box for r in self.regions]

    def to_dict(self) -> dict[str, Any]:
        return {
            "motion": self.motion,
            "changed_fraction": round(self.changed_fraction, 5),
            "regions": [r.scaled(self.scale).to_dict() for r in self.regions],
            "zones": list(self.zones),
            "global_change": self.global_change,
            "warming_up": self.warming_up,
        }


class MotionDetector(abc.ABC):
    name = "base"
    description = ""

    def __init__(self, config: DetectionConfig, zones: tuple[ZoneConfig, ...] = ()) -> None:
        self.config = config
        self._zone_configs = zones
        self.zones: ZoneSet | None = None
        self.frames_seen = 0

    def reset(self) -> None:
        """Forget the background; the next frames warm up again."""
        self.frames_seen = 0
        self._reset()

    @abc.abstractmethod
    def _reset(self) -> None: ...

    @abc.abstractmethod
    def _foreground(self, gray: np.ndarray) -> np.ndarray:
        """Return a boolean foreground mask and update internal state."""

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        gray = imaging.downscale(imaging.to_gray(image), self.config.downscale)
        return imaging.gaussian_blur(gray, self.config.blur_sigma)

    def _ensure_zones(self, shape: tuple[int, int]) -> ZoneSet:
        if self.zones is None or (self.zones.height, self.zones.width) != shape:
            self.zones = ZoneSet.from_config(self._zone_configs, shape[1], shape[0])
        return self.zones

    def process(self, image: np.ndarray) -> MotionResult:
        cfg = self.config
        gray = self.preprocess(image)
        zones = self._ensure_zones(gray.shape)
        raw = self._foreground(gray)
        self.frames_seen += 1
        if self.frames_seen <= cfg.warmup_frames:
            return MotionResult(False, 0.0, warming_up=True, scale=cfg.downscale)

        raw_fraction = float((raw & zones.active).sum()) / max(zones.active_pixels, 1)
        if raw_fraction > cfg.max_changed_fraction:
            # Lights switched, IR toggled or the camera was knocked: re-settle.
            self._on_global_change(gray)
            return MotionResult(False, raw_fraction, global_change=True, scale=cfg.downscale)

        mask = imaging.morph_open(raw, cfg.morph_open)
        mask = imaging.morph_close(mask, cfg.morph_close)
        mask &= zones.active
        found = imaging.regions(mask, cfg.min_area)
        kept = np.zeros_like(mask)
        if found:
            labels, _ = imaging.label_components(mask)
            big = {r.label for r in found}
            kept = np.isin(labels, list(big))
        fraction = float(kept.sum()) / max(zones.active_pixels, 1)
        if zones.include_zones():
            hit_zones = zones.triggered_zones(kept, cfg.min_changed_fraction)
            motion = bool(hit_zones)
        else:
            hit_zones = []
            motion = bool(found) and fraction >= cfg.min_changed_fraction
        return MotionResult(motion, fraction, found, hit_zones, mask=kept, scale=cfg.downscale)

    def _on_global_change(self, gray: np.ndarray) -> None:
        """Default: restart warm-up from the current frame."""
        self.reset()

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "frames_seen": self.frames_seen}


_REGISTRY: dict[str, type[MotionDetector]] = {}


def register(cls: type[MotionDetector]) -> type[MotionDetector]:
    if not cls.name or cls.name == "base":
        raise ValueError("detector classes need a unique name")
    _REGISTRY[cls.name] = cls
    return cls


def available() -> dict[str, type[MotionDetector]]:
    return dict(_REGISTRY)


def create(config: DetectionConfig, zones: tuple[ZoneConfig, ...] = ()) -> MotionDetector:
    try:
        cls = _REGISTRY[config.method]
    except KeyError:
        raise ValueError(f"unknown detector {config.method!r}; have {sorted(_REGISTRY)}") from None
    return cls(config, zones)


DetectorFactory = Callable[[DetectionConfig, tuple[ZoneConfig, ...]], MotionDetector]
