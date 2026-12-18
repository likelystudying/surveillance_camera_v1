"""Classical motion detectors.

``frame_diff``
    Absolute difference between consecutive frames. No warm-up cost and
    instant reaction, but only the leading and trailing edges of a uniform
    object change, and a slow-moving object can vanish.

``running_average``
    Compares each frame with an exponentially weighted average of past
    frames. Detects whole objects, and slow lighting drift is absorbed by the
    average. Pixels flagged as foreground are updated more slowly so a
    stationary object fades in gradually instead of immediately.

``gaussian_background``
    Keeps a per-pixel mean and variance and flags pixels more than
    ``sigma_k`` standard deviations from the mean. Noisy areas such as
    foliage get a wider band automatically, which a single global threshold
    cannot do.
"""

from __future__ import annotations

import numpy as np

from pisurveil.detection.base import MotionDetector, register

# Floor on the per-pixel standard deviation so a perfectly flat region does
# not flag one-level changes.
MIN_STD = 2.0
# Foreground pixels adapt this many times more slowly than background ones.
FOREGROUND_SLOWDOWN = 10.0


@register
class FrameDifference(MotionDetector):
    name = "frame_diff"
    description = "Absolute difference between consecutive frames"

    def _reset(self) -> None:
        self.previous: np.ndarray | None = None

    def __init__(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
        super().__init__(*args, **kwargs)
        self._reset()

    def _foreground(self, gray: np.ndarray) -> np.ndarray:
        prev, self.previous = self.previous, gray
        if prev is None:
            return np.zeros(gray.shape, dtype=bool)
        return np.abs(gray - prev) > self.config.threshold


@register
class RunningAverage(MotionDetector):
    name = "running_average"
    description = "Difference from an exponentially weighted background average"

    def __init__(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
        super().__init__(*args, **kwargs)
        self._reset()

    def _reset(self) -> None:
        self.background: np.ndarray | None = None

    def _foreground(self, gray: np.ndarray) -> np.ndarray:
        if self.background is None:
            self.background = gray.copy()
            return np.zeros(gray.shape, dtype=bool)
        fg = np.abs(gray - self.background) > self.config.threshold
        rate = np.where(fg, self.config.adapt_rate / FOREGROUND_SLOWDOWN, self.config.adapt_rate)
        self.background += rate * (gray - self.background)
        return fg

    def background_image(self) -> np.ndarray | None:
        if self.background is None:
            return None
        return np.clip(self.background, 0, 255).astype(np.uint8)


@register
class GaussianBackground(MotionDetector):
    name = "gaussian_background"
    description = "Per-pixel mean and variance; flags pixels beyond sigma_k deviations"

    def __init__(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
        super().__init__(*args, **kwargs)
        self._reset()

    def _reset(self) -> None:
        self.mean: np.ndarray | None = None
        self.var: np.ndarray | None = None

    def _foreground(self, gray: np.ndarray) -> np.ndarray:
        if self.mean is None or self.var is None:
            self.mean = gray.copy()
            self.var = np.full(gray.shape, MIN_STD**2 * 4, dtype=np.float32)
            return np.zeros(gray.shape, dtype=bool)
        diff = gray - self.mean
        std = np.maximum(np.sqrt(self.var), MIN_STD)
        fg = np.abs(diff) > self.config.sigma_k * std
        a = np.where(fg, self.config.adapt_rate / FOREGROUND_SLOWDOWN, self.config.adapt_rate)
        self.mean += a * diff
        self.var += a * (diff * diff - self.var)
        return fg

    def background_image(self) -> np.ndarray | None:
        if self.mean is None:
            return None
        return np.clip(self.mean, 0, 255).astype(np.uint8)
