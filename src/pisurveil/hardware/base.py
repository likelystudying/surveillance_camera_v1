"""Interfaces for the peripherals around the camera.

A home surveillance build usually has more than the camera module: an IR
illuminator for night vision, a PIR motion sensor as a second opinion, a
status LED, a tamper switch on the enclosure and the SoC temperature sensor.
Each has an abstract interface here and a mock in
:mod:`pisurveil.hardware.mock`. Real GPIO implementations would subclass the
same interfaces.
"""

from __future__ import annotations

import abc
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class DeviceState(str, Enum):
    DISCONNECTED = "disconnected"
    READY = "ready"
    FAULT = "fault"


class HardwareError(RuntimeError):
    """Raised when a device is used in the wrong state or reports a fault."""


@dataclass
class SelfTestResult:
    device: str
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"device": self.device, "passed": self.passed, "details": self.details}


class Device(abc.ABC):
    """Common lifecycle: connect, disconnect, fault injection, self-test."""

    kind = "device"

    def __init__(self, name: str) -> None:
        self.name = name
        self._state = DeviceState.DISCONNECTED
        self._fault: str | None = None
        self._lock = threading.RLock()

    @property
    def state(self) -> DeviceState:
        return self._state

    @property
    def fault(self) -> str | None:
        return self._fault

    def connect(self) -> None:
        with self._lock:
            self._state = DeviceState.READY
            self._fault = None
            self._on_connect()

    def disconnect(self) -> None:
        with self._lock:
            self._on_disconnect()
            self._state = DeviceState.DISCONNECTED

    def inject_fault(self, reason: str) -> None:
        """Put the device in the fault state, as a broken wire would."""
        with self._lock:
            self._fault = reason
            self._state = DeviceState.FAULT

    def clear_fault(self) -> None:
        with self._lock:
            if self._state is DeviceState.FAULT:
                self._fault = None
                self._state = DeviceState.READY

    def _require_ready(self) -> None:
        if self._state is DeviceState.DISCONNECTED:
            raise HardwareError(f"{self.name} is not connected")
        if self._state is DeviceState.FAULT:
            raise HardwareError(f"{self.name} fault: {self._fault}")

    def _on_connect(self) -> None:
        """Hook for subclasses."""

    def _on_disconnect(self) -> None:
        """Hook for subclasses."""

    def self_test(self) -> SelfTestResult:
        with self._lock:
            if self._state is not DeviceState.READY:
                return SelfTestResult(self.name, False, {"state": self._state.value, "fault": self._fault})
            try:
                details = self._self_test()
            except HardwareError as exc:
                return SelfTestResult(self.name, False, {"error": str(exc)})
            return SelfTestResult(self.name, True, details)

    def _self_test(self) -> dict[str, Any]:
        return {}

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "state": self._state.value,
            "fault": self._fault,
            **self._status(),
        }

    def _status(self) -> dict[str, Any]:
        return {}


class Illuminator(Device):
    kind = "illuminator"

    @abc.abstractmethod
    def set_level(self, level: float) -> None: ...

    @property
    @abc.abstractmethod
    def level(self) -> float: ...


class MotionSensor(Device):
    kind = "motion_sensor"

    @abc.abstractmethod
    def triggered(self) -> bool:
        """True while the sensor output is high."""


class Indicator(Device):
    kind = "indicator"

    @abc.abstractmethod
    def set_pattern(self, pattern: str) -> None: ...


class Switch(Device):
    kind = "switch"

    @abc.abstractmethod
    def is_open(self) -> bool: ...


class TemperatureSensor(Device):
    kind = "temperature"

    @abc.abstractmethod
    def read_celsius(self) -> float: ...
