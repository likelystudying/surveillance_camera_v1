"""Mock peripherals with the same behaviour as the real parts, minus GPIO."""

from __future__ import annotations

from typing import Any

from pisurveil.clock import Clock
from pisurveil.hardware.base import (
    HardwareError,
    Illuminator,
    Indicator,
    MotionSensor,
    Switch,
    TemperatureSensor,
)

LED_PATTERNS = ("off", "on", "slow_blink", "fast_blink")


class MockIrIlluminator(Illuminator):
    """850 nm LED ring driven by PWM; level is the duty cycle."""

    def __init__(self, name: str = "ir") -> None:
        super().__init__(name)
        self._level = 0.0
        self.switch_count = 0

    @property
    def level(self) -> float:
        return self._level

    def set_level(self, level: float) -> None:
        with self._lock:
            self._require_ready()
            if not 0.0 <= level <= 1.0:
                raise HardwareError(f"{self.name}: level must be in [0, 1], got {level}")
            if (level > 0) != (self._level > 0):
                self.switch_count += 1
            self._level = float(level)

    def _on_disconnect(self) -> None:
        self._level = 0.0

    def _self_test(self) -> dict[str, Any]:
        previous = self._level
        self.set_level(1.0)
        self.set_level(previous)
        return {"level": previous}

    def _status(self) -> dict[str, Any]:
        return {"level": self._level, "switch_count": self.switch_count}


class MockPirSensor(MotionSensor):
    """Passive infrared sensor whose output stays high for ``hold_s`` seconds.

    The simulator calls :meth:`stimulate` when something warm is in view;
    a real driver would set the same timestamp from a GPIO edge.
    """

    def __init__(self, clock: Clock, hold_s: float = 2.0, name: str = "pir") -> None:
        super().__init__(name)
        self.clock = clock
        self.hold_s = hold_s
        self._last: float | None = None
        self.trigger_count = 0

    def stimulate(self) -> None:
        with self._lock:
            if self.state.value != "ready":
                return
            now = self.clock.now()
            if self._last is None or now - self._last > self.hold_s:
                self.trigger_count += 1
            self._last = now

    def triggered(self) -> bool:
        with self._lock:
            self._require_ready()
            return self._last is not None and self.clock.now() - self._last <= self.hold_s

    def _status(self) -> dict[str, Any]:
        active = self.state.value == "ready" and self.triggered()
        return {"triggered": active, "trigger_count": self.trigger_count, "hold_s": self.hold_s}


class MockStatusLed(Indicator):
    def __init__(self, name: str = "led") -> None:
        super().__init__(name)
        self.pattern = "off"
        self.history: list[str] = []

    def set_pattern(self, pattern: str) -> None:
        with self._lock:
            self._require_ready()
            if pattern not in LED_PATTERNS:
                raise HardwareError(f"{self.name}: unknown pattern {pattern!r}")
            if pattern != self.pattern:
                self.history.append(pattern)
                del self.history[:-50]
            self.pattern = pattern

    def _on_disconnect(self) -> None:
        self.pattern = "off"

    def _status(self) -> dict[str, Any]:
        return {"pattern": self.pattern}


class MockTamperSwitch(Switch):
    """Enclosure lid switch; ``open`` means someone opened the case."""

    def __init__(self, name: str = "tamper") -> None:
        super().__init__(name)
        self._open = False

    def set_open(self, value: bool) -> None:
        self._open = bool(value)

    def is_open(self) -> bool:
        with self._lock:
            self._require_ready()
            return self._open

    def _status(self) -> dict[str, Any]:
        return {"open": self._open}


class MockThermometer(TemperatureSensor):
    """SoC temperature that rises with IR use and recording load."""

    def __init__(self, ambient: float = 35.0, name: str = "cpu_temp") -> None:
        super().__init__(name)
        self.ambient = ambient
        self.load = 0.0

    def set_load(self, load: float) -> None:
        self.load = min(max(load, 0.0), 1.0)

    def read_celsius(self) -> float:
        with self._lock:
            self._require_ready()
            return round(self.ambient + 30.0 * self.load, 2)

    def _self_test(self) -> dict[str, Any]:
        value = self.read_celsius()
        if not -20.0 < value < 110.0:
            raise HardwareError(f"implausible reading {value}")
        return {"celsius": value}

    def _status(self) -> dict[str, Any]:
        return {"load": self.load}
