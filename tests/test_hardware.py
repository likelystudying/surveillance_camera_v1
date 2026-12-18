from __future__ import annotations

import pytest

from pisurveil.config import HardwareConfig
from pisurveil.hardware import DeviceState, HardwareError, Rig
from pisurveil.hardware.mock import (
    MockIrIlluminator,
    MockPirSensor,
    MockStatusLed,
    MockTamperSwitch,
    MockThermometer,
)


@pytest.fixture
def rig(clock):
    r = Rig(HardwareConfig(), clock)
    r.connect_all()
    return r


def test_devices_start_disconnected():
    led = MockStatusLed()
    assert led.state is DeviceState.DISCONNECTED
    with pytest.raises(HardwareError, match="not connected"):
        led.set_pattern("on")


def test_fault_injection_and_clear():
    ir = MockIrIlluminator()
    ir.connect()
    ir.inject_fault("open circuit")
    assert ir.state is DeviceState.FAULT
    with pytest.raises(HardwareError, match="open circuit"):
        ir.set_level(1.0)
    assert not ir.self_test().passed
    ir.clear_fault()
    ir.set_level(0.5)
    assert ir.level == 0.5


def test_clear_fault_on_ready_device_is_noop():
    led = MockStatusLed()
    led.connect()
    led.clear_fault()
    assert led.state is DeviceState.READY


def test_ir_level_bounds_and_switch_count():
    ir = MockIrIlluminator()
    ir.connect()
    with pytest.raises(HardwareError):
        ir.set_level(1.5)
    ir.set_level(1.0)
    ir.set_level(0.8)
    ir.set_level(0.0)
    assert ir.switch_count == 2
    ir.set_level(1.0)
    ir.disconnect()
    assert ir.level == 0.0


def test_pir_hold_time(clock):
    pir = MockPirSensor(clock, hold_s=2.0)
    pir.connect()
    assert not pir.triggered()
    pir.stimulate()
    assert pir.triggered()
    clock.advance(1.5)
    pir.stimulate()
    clock.advance(1.9)
    assert pir.triggered()
    clock.advance(0.2)
    assert not pir.triggered()
    assert pir.trigger_count == 1
    pir.stimulate()
    assert pir.trigger_count == 2


def test_pir_ignores_stimulus_when_not_ready(clock):
    pir = MockPirSensor(clock)
    pir.stimulate()
    pir.connect()
    assert not pir.triggered()
    assert pir.describe()["triggered"] is False


def test_led_patterns():
    led = MockStatusLed()
    led.connect()
    led.set_pattern("on")
    led.set_pattern("on")
    led.set_pattern("fast_blink")
    assert led.history == ["on", "fast_blink"]
    with pytest.raises(HardwareError, match="unknown pattern"):
        led.set_pattern("disco")
    led.disconnect()
    assert led.pattern == "off"


def test_tamper_switch():
    sw = MockTamperSwitch()
    sw.connect()
    assert not sw.is_open()
    sw.set_open(True)
    assert sw.is_open()
    assert sw.describe()["open"] is True


def test_thermometer_load():
    t = MockThermometer(ambient=40.0)
    t.connect()
    assert t.read_celsius() == 40.0
    t.set_load(2.0)
    assert t.read_celsius() == 70.0
    assert t.self_test().passed


def test_rig_lookup_and_describe(rig):
    assert set(rig.devices) == {"ir", "pir", "led", "tamper", "cpu_temp"}
    assert rig.get("ir") is rig.ir
    with pytest.raises(HardwareError, match="unknown device"):
        rig.get("siren")
    desc = rig.describe()
    assert desc["led"]["state"] == "ready"
    assert desc["ir"]["kind"] == "illuminator"


def test_rig_without_pir(clock):
    r = Rig(HardwareConfig(pir_enabled=False), clock)
    assert "pir" not in r.devices


def test_rig_self_test_and_health(rig):
    assert all(r.passed for r in rig.self_test())
    assert rig.healthy()
    rig.led.inject_fault("burnt out")
    assert not rig.healthy()
    results = {r.device: r for r in rig.self_test()}
    assert not results["led"].passed
    assert results["led"].to_dict()["details"]["fault"] == "burnt out"


def test_rig_overheat(rig):
    assert not rig.overheated()
    rig.thermometer.ambient = 79.0
    rig.thermometer.set_load(0.1)
    assert rig.overheated()
    rig.thermometer.inject_fault("i2c error")
    assert not rig.overheated()


def test_disconnect_all(rig):
    rig.disconnect_all()
    assert all(d.state is DeviceState.DISCONNECTED for d in rig.devices.values())
