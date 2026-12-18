"""Adapter from :class:`CameraBackend` to Picamera2 on a real Raspberry Pi.

Picamera2 is imported lazily so the rest of the package works on machines
without it. Night mode on most Pi IR camera boards is a GPIO-driven IR-cut
filter; that pin belongs to the hardware layer, so here night mode only
switches the sensor to greyscale output.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pisurveil.camera.base import CameraBackend, CameraError
from pisurveil.clock import Clock
from pisurveil.config import CameraConfig


class Picamera2Camera(CameraBackend):
    def __init__(self, config: CameraConfig, clock: Clock | None = None) -> None:
        super().__init__(config.width, config.height, clock)
        self.config = config
        self._cam: Any = None

    def start(self) -> None:
        try:
            from picamera2 import Picamera2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise CameraError("picamera2 is not installed; use backend = 'simulated'") from exc
        self._cam = Picamera2()
        video = self._cam.create_video_configuration(
            main={"size": (self.width, self.height), "format": "RGB888"},
            controls={"FrameRate": self.config.fps},
        )
        self._cam.configure(video)
        self._cam.start()
        super().start()

    def stop(self) -> None:
        if self._cam is not None:
            self._cam.stop()
            self._cam.close()
            self._cam = None
        super().stop()

    def _capture(self) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
        if self._cam is None:
            raise CameraError("camera is not started")
        request = self._cam.capture_request()
        try:
            image = request.make_array("main")[:, :, ::-1].copy()  # BGR -> RGB
            metadata = dict(request.get_metadata())
        finally:
            request.release()
        if self.night_mode:
            grey = image.mean(axis=2, keepdims=True).astype(np.uint8)
            image = np.repeat(grey, 3, axis=2)
        return image, metadata, {}
