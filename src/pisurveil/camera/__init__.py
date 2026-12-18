"""Camera backends."""

from __future__ import annotations

from pisurveil.camera.base import CameraBackend, CameraError, Frame
from pisurveil.camera.simulated import SimulatedCamera
from pisurveil.clock import Clock
from pisurveil.config import CameraConfig

__all__ = ["CameraBackend", "CameraError", "Frame", "SimulatedCamera", "create_camera"]


def create_camera(config: CameraConfig, clock: Clock | None = None) -> CameraBackend:
    """Build the backend named in the config."""
    if config.backend == "simulated":
        return SimulatedCamera(config, clock=clock)
    if config.backend == "picamera2":
        from pisurveil.camera.picamera2_backend import Picamera2Camera

        return Picamera2Camera(config, clock=clock)
    raise CameraError(f"unknown backend {config.backend!r}")
