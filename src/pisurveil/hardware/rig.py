"""All peripherals of one camera unit, addressed by name."""

from __future__ import annotations

from typing import Any

from pisurveil.clock import Clock
from pisurveil.config import HardwareConfig
from pisurveil.hardware.base import Device, DeviceState, HardwareError, SelfTestResult
from pisurveil.hardware.mock import (
    MockIrIlluminator,
    MockPirSensor,
    MockStatusLed,
    MockTamperSwitch,
    MockThermometer,
)


class Rig:
    def __init__(self, config: HardwareConfig, clock: Clock) -> None:
        self.config = config
        self.ir = MockIrIlluminator()
        self.pir = MockPirSensor(clock, hold_s=config.pir_hold_s)
        self.led = MockStatusLed()
        self.tamper = MockTamperSwitch()
        self.thermometer = MockThermometer(ambient=config.ambient_celsius)
        self.devices: dict[str, Device] = {
            d.name: d for d in (self.ir, self.pir, self.led, self.tamper, self.thermometer)
        }
        if not config.pir_enabled:
            del self.devices[self.pir.name]

    def connect_all(self) -> None:
        for device in self.devices.values():
            device.connect()

    def disconnect_all(self) -> None:
        for device in self.devices.values():
            device.disconnect()

    def get(self, name: str) -> Device:
        try:
            return self.devices[name]
        except KeyError:
            raise HardwareError(f"unknown device {name!r}") from None

    def self_test(self) -> list[SelfTestResult]:
        return [device.self_test() for device in self.devices.values()]

    def healthy(self) -> bool:
        return all(d.state is DeviceState.READY for d in self.devices.values())

    def overheated(self) -> bool:
        try:
            return self.thermometer.read_celsius() >= self.config.max_safe_celsius
        except HardwareError:
            return False

    def describe(self) -> dict[str, Any]:
        return {name: device.describe() for name, device in self.devices.items()}
