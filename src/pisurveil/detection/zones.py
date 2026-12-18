"""Detection zones and privacy masks.

Zones are polygons in normalised coordinates, so the same configuration
works at any resolution. ``include`` zones limit where motion counts (the
driveway, the front door); ``exclude`` zones remove areas that move on their
own (a tree, a busy road). With no include zone the whole frame counts.

Privacy masks are different: they are blacked out of every frame before it
is analysed, stored or served, for example a neighbour's window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pisurveil.config import MaskConfig, ZoneConfig
from pisurveil.imaging import polygon_mask


@dataclass
class Zone:
    name: str
    kind: str
    mask: np.ndarray
    sensitivity: float | None = None

    @property
    def pixels(self) -> int:
        return int(self.mask.sum())


class ZoneSet:
    """Zones rasterised at one resolution."""

    def __init__(self, zones: list[Zone], width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.zones = zones
        include = [z.mask for z in zones if z.kind == "include"]
        exclude = [z.mask for z in zones if z.kind == "exclude"]
        active = np.logical_or.reduce(include) if include else np.ones((height, width), dtype=bool)
        if exclude:
            active &= ~np.logical_or.reduce(exclude)
        self.active = active

    @classmethod
    def from_config(cls, zones: tuple[ZoneConfig, ...], width: int, height: int) -> "ZoneSet":
        built = [
            Zone(z.name, z.kind, polygon_mask(z.points, width, height), z.sensitivity) for z in zones
        ]
        return cls(built, width, height)

    @property
    def active_pixels(self) -> int:
        return int(self.active.sum())

    def include_zones(self) -> list[Zone]:
        return [z for z in self.zones if z.kind == "include"]

    def fractions(self, motion: np.ndarray) -> dict[str, float]:
        """Fraction of each include zone covered by ``motion``."""
        out = {}
        for zone in self.include_zones():
            pixels = zone.pixels
            if pixels == 0:
                out[zone.name] = 0.0
                continue
            hit = motion & zone.mask
            if exclude := [z.mask for z in self.zones if z.kind == "exclude"]:
                hit &= ~np.logical_or.reduce(exclude)
            out[zone.name] = float(hit.sum()) / pixels
        return out

    def triggered_zones(self, motion: np.ndarray, default_fraction: float) -> list[str]:
        """Names of include zones whose changed fraction meets their threshold."""
        hits = []
        for name, frac in self.fractions(motion).items():
            zone = next(z for z in self.zones if z.name == name)
            limit = default_fraction if zone.sensitivity is None else zone.sensitivity
            if frac > 0 and frac >= limit:
                hits.append(name)
        return hits

    def describe(self) -> list[dict[str, object]]:
        return [
            {"name": z.name, "kind": z.kind, "pixels": z.pixels, "sensitivity": z.sensitivity}
            for z in self.zones
        ]


class PrivacyMask:
    """Union of all privacy polygons at full frame resolution."""

    def __init__(self, masks: tuple[MaskConfig, ...], width: int, height: int) -> None:
        self.names = [m.name for m in masks]
        if masks:
            self.mask = np.logical_or.reduce([polygon_mask(m.points, width, height) for m in masks])
        else:
            self.mask = np.zeros((height, width), dtype=bool)

    @property
    def empty(self) -> bool:
        return not self.mask.any()

    def apply(self, image: np.ndarray) -> np.ndarray:
        if self.empty:
            return image
        out = image.copy()
        out[self.mask] = 0
        return out
