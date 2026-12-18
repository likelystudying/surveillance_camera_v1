"""Backend-independent camera interface.

The monitor only needs three things from a camera: start/stop, a way to
switch between colour and night (IR) mode, and ``capture`` returning an RGB
array with a timestamp. The simulator and the Picamera2 adapter both
implement this interface, so the rest of the stack never knows which one it
is talking to.
"""

from __future__ import annotations

import abc
import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pisurveil.clock import Clock


class CameraError(RuntimeError):
    """Raised when the camera is misused or a capture fails."""


@dataclass
class Frame:
    """One captured frame."""

    image: np.ndarray
    timestamp: float
    index: int
    metadata: dict[str, Any] = field(default_factory=dict)
    # Simulator ground truth, for example the boxes of moving objects. Empty
    # for real hardware. Never stored or shown in the UI.
    truth: dict[str, Any] = field(default_factory=dict)

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


class CameraBackend(abc.ABC):
    """Abstract camera; subclasses implement :meth:`_capture`."""

    def __init__(self, width: int, height: int, clock: Clock | None = None) -> None:
        self.width = width
        self.height = height
        self.clock = clock or Clock()
        self._started = False
        self._night_mode = False
        self._index = 0
        self._lock = threading.Lock()

    def start(self) -> None:
        self._started = True

    def stop(self) -> None:
        self._started = False

    @property
    def started(self) -> bool:
        return self._started

    @property
    def night_mode(self) -> bool:
        return self._night_mode

    def set_night_mode(self, enabled: bool) -> None:
        """Switch to monochrome IR mode (IR-cut filter out) or back."""
        self._night_mode = bool(enabled)

    def __enter__(self) -> "CameraBackend":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def capture(self) -> Frame:
        if not self._started:
            raise CameraError("camera is not started")
        with self._lock:
            image, metadata, truth = self._capture()
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise CameraError(f"backend returned invalid image {image.dtype} {image.shape}")
            frame = Frame(image, self.clock.now(), self._index, metadata, truth)
            frame.metadata.setdefault("night_mode", self._night_mode)
            self._index += 1
            return frame

    @abc.abstractmethod
    def _capture(self) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
        """Return ``(rgb_uint8, metadata, truth)``."""

    def describe(self) -> dict[str, Any]:
        return {
            "backend": type(self).__name__,
            "width": self.width,
            "height": self.height,
            "started": self._started,
            "night_mode": self._night_mode,
            "frames": self._index,
        }
