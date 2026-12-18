"""Nearest-centroid tracking of motion regions across frames.

Tracking turns per-frame regions into tracks with a stable id, which gives
an event a direction of travel ("left to right"), a path length and a dwell
time. Matching is greedy on centroid distance, gated by ``max_distance``;
tracks that go unmatched for ``max_missed`` frames are closed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from pisurveil.imaging import Region


@dataclass
class Track:
    track_id: int
    first_seen: float
    last_seen: float
    points: list[tuple[float, float]] = field(default_factory=list)
    boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    missed: int = 0
    max_area: int = 0

    @property
    def last(self) -> tuple[float, float]:
        return self.points[-1]

    @property
    def path_length(self) -> float:
        return sum(math.dist(a, b) for a, b in zip(self.points, self.points[1:]))

    @property
    def displacement(self) -> tuple[float, float]:
        (x0, y0), (x1, y1) = self.points[0], self.points[-1]
        return (x1 - x0, y1 - y0)

    @property
    def dwell(self) -> float:
        return self.last_seen - self.first_seen

    def direction(self, min_move: float = 5.0) -> str:
        dx, dy = self.displacement
        if math.hypot(dx, dy) < min_move:
            return "stationary"
        if abs(dx) >= abs(dy):
            return "left_to_right" if dx > 0 else "right_to_left"
        return "top_to_bottom" if dy > 0 else "bottom_to_top"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.track_id,
            "frames": len(self.points),
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "dwell_s": round(self.dwell, 3),
            "path_length": round(self.path_length, 2),
            "direction": self.direction(),
            "max_area": self.max_area,
            "start": [round(v, 1) for v in self.points[0]],
            "end": [round(v, 1) for v in self.points[-1]],
        }


class CentroidTracker:
    def __init__(self, max_distance: float = 40.0, max_missed: int = 3) -> None:
        if max_distance <= 0 or max_missed < 0:
            raise ValueError("max_distance must be positive and max_missed >= 0")
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.active: dict[int, Track] = {}
        self.finished: list[Track] = []
        self._next_id = 1

    def reset(self) -> None:
        self.active.clear()
        self.finished.clear()
        self._next_id = 1

    def update(self, found: list[Region], timestamp: float) -> list[Track]:
        """Match ``found`` (full-frame coordinates) to tracks; return active tracks."""
        pairs = []
        for tid, track in self.active.items():
            for i, region in enumerate(found):
                d = math.dist(track.last, (region.cx, region.cy))
                if d <= self.max_distance:
                    pairs.append((d, tid, i))
        pairs.sort()
        used_tracks: set[int] = set()
        used_regions: set[int] = set()
        for _, tid, i in pairs:
            if tid in used_tracks or i in used_regions:
                continue
            used_tracks.add(tid)
            used_regions.add(i)
            self._extend(self.active[tid], found[i], timestamp)
        for tid in list(self.active):
            if tid not in used_tracks:
                track = self.active[tid]
                track.missed += 1
                if track.missed > self.max_missed:
                    self.finished.append(self.active.pop(tid))
        for i, region in enumerate(found):
            if i not in used_regions:
                track = Track(self._next_id, timestamp, timestamp)
                self._next_id += 1
                self._extend(track, region, timestamp)
                self.active[track.track_id] = track
        return list(self.active.values())

    @staticmethod
    def _extend(track: Track, region: Region, timestamp: float) -> None:
        track.points.append((region.cx, region.cy))
        track.boxes.append(region.box)
        track.last_seen = timestamp
        track.missed = 0
        track.max_area = max(track.max_area, region.area)

    def close_all(self) -> list[Track]:
        """Finish every track and return all finished tracks since the last reset."""
        self.finished.extend(self.active.values())
        self.active.clear()
        return list(self.finished)
