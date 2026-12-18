"""Peripherals around the camera: interfaces, mocks and the rig."""

from pisurveil.hardware.base import Device, DeviceState, HardwareError, SelfTestResult
from pisurveil.hardware.rig import Rig

__all__ = ["Device", "DeviceState", "HardwareError", "Rig", "SelfTestResult"]
