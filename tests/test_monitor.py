from __future__ import annotations

from dataclasses import replace

import pytest

from pisurveil.config import (
    DetectionConfig,
    MaskConfig,
    RecordingConfig,
    ScheduleConfig,
    ScheduleWindow,
    ZoneConfig,
)
from pisurveil.services.app import Application
from pisurveil.services.recorder import RecorderState

from conftest import walk_object


def build(quiet_config, clock, tmp_path, **sections):
    cfg = replace(quiet_config, **sections).validate()
    return Application(cfg, clock=clock, data_root=tmp_path / "data")


def test_quiet_scene_records_nothing(app):
    results = app.monitor.run_frames(40)
    assert not any(r.motion for r in results)
    assert app.store.count_events() == 0
    assert app.monitor.frames_processed == 40


def test_object_crossing_records_one_event(app):
    walk_object(app, frames=50)
    events = app.store.list_events()
    assert len(events) == 1
    ev = events[0]
    assert not ev.open
    assert ev.frames >= 20
    assert ev.summary["close_reason"] == "quiet"
    assert "left_to_right" in ev.summary["directions"]
    assert app.store.verify()["passed"]
    kinds = [e.kind for e in app.log.entries()]
    assert kinds.count("event_started") == 1 and kinds.count("event_finished") == 1


def test_detections_overlap_truth(app):
    app.monitor.run_frames(10)
    app.camera.add_object(0.0, 70.0, 4.0, 0.0, size=(14, 24))
    overlaps = []
    for _ in range(30):
        result = app.monitor.step()
        truth = app.monitor.latest.truth["boxes"]
        if truth and result.motion:
            from pisurveil.imaging import box_iou

            overlaps.append(max(box_iou(b, tuple(truth[0])) for b in result.boxes()))
    assert len(overlaps) > 15
    assert sum(overlaps) / len(overlaps) > 0.4


def test_two_crossings_make_two_events(app):
    walk_object(app, frames=50)
    app.camera.add_object(160.0, 60.0, -5.0, 0.0)
    app.monitor.run_frames(50)
    events = app.store.list_events()
    assert len(events) == 2
    assert "right_to_left" in events[0].summary["directions"]


def test_led_follows_state(app):
    app.monitor.run_frames(8)
    assert app.rig.led.pattern == "on"
    app.camera.add_object(0.0, 70.0, 5.0, 0.0)
    app.monitor.run_frames(6)
    assert app.monitor.recorder.state in (RecorderState.RECORDING, RecorderState.POST_ROLL)
    assert app.rig.led.pattern == "fast_blink"
    app.monitor.arm(False)
    app.monitor.run_frames(2)
    assert app.rig.led.pattern == "slow_blink"


def test_disarm_stops_recording(app):
    walk_object(app, frames=0)
    app.monitor.arm(False)
    app.monitor.run_frames(40)
    assert app.store.count_events() == 0
    assert not app.monitor.armed()
    assert [e.kind for e in app.log.entries(kind="disarmed")] == ["disarmed"]


def test_schedule_disarms_outside_window(quiet_config, clock, tmp_path):
    # ManualClock starts at 2027-01-15 08:00 UTC; this window is later.
    window = ScheduleWindow(start="20:00", end="21:00")
    a = build(quiet_config, clock, tmp_path, schedule=ScheduleConfig("windows", (window,)))
    try:
        if a.clock.datetime().hour in range(20, 21):
            pytest.skip("local timezone puts the clock inside the window")
        walk_object(a, frames=40)
        assert a.store.count_events() == 0
        a.monitor.arm(True)
        assert a.monitor.armed()
    finally:
        a.close()


def test_night_mode_switches_with_hysteresis(app):
    app.monitor.run_frames(3)
    assert not app.camera.night_mode
    app.camera.light_override = 0.1
    app.monitor.run_frames(3)
    assert app.camera.night_mode
    assert app.rig.ir.level == 1.0
    # IR light makes the frame bright, but that alone must not turn night mode off.
    app.monitor.run_frames(5)
    assert app.camera.night_mode
    app.camera.light_override = 1.0
    app.monitor.run_frames(3)
    assert not app.camera.night_mode
    assert app.rig.ir.level == 0.0
    kinds = [e.message for e in app.log.entries(kind="night_mode")]
    assert kinds == ["night mode on", "night mode off"]


def test_lights_on_is_not_an_event(app):
    app.monitor.run_frames(10)
    app.camera.light_override = 0.6
    results = app.monitor.run_frames(20)
    assert any(r.global_change for r in results)
    assert app.store.count_events() == 0


def test_ir_fault_is_logged_not_fatal(app):
    app.rig.ir.inject_fault("driver hot")
    app.camera.light_override = 0.05
    app.monitor.run_frames(3)
    assert app.camera.night_mode
    assert any("IR illuminator" in e.message for e in app.log.entries(kind="hardware"))


def test_pir_stimulated_by_objects(app):
    walk_object(app, frames=10)
    assert app.rig.pir.trigger_count >= 1


def test_require_pir_blocks_unconfirmed_motion(quiet_config, clock, tmp_path):
    det = replace(quiet_config.detection, require_pir=True)
    a = build(quiet_config, clock, tmp_path, detection=det)
    try:
        a.rig.pir.inject_fault("unplugged")  # fault -> no confirmation
        a.monitor.run_frames(8)
        a.rig.pir.clear_fault()
        a.rig.pir.hold_s = 0.0
        # Patch PIR so it never fires: simulate a cold object (e.g. a swaying branch).
        a.rig.pir.stimulate = lambda: None
        a.camera.add_object(0.0, 70.0, 5.0, 0.0)
        a.monitor.run_frames(40)
        assert a.store.count_events() == 0
    finally:
        a.close()


def test_zones_limit_events(quiet_config, clock, tmp_path):
    top = ZoneConfig("sky", ((0.0, 0.0), (1.0, 0.0), (1.0, 0.3), (0.0, 0.3)))
    a = build(quiet_config, clock, tmp_path, zones=(top,))
    try:
        walk_object(a, frames=40)  # object travels at y = 0.6, outside the zone
        assert a.store.count_events() == 0
    finally:
        a.close()


def test_events_carry_zone_names(quiet_config, clock, tmp_path):
    ground = ZoneConfig("ground", ((0.0, 0.4), (1.0, 0.4), (1.0, 1.0), (0.0, 1.0)))
    a = build(quiet_config, clock, tmp_path, zones=(ground,))
    try:
        walk_object(a, frames=45)
        assert a.store.list_events()[0].zones == ["ground"]
    finally:
        a.close()


def test_privacy_mask_applied_to_stored_frames(quiet_config, clock, tmp_path):
    mask = MaskConfig("corner", ((0.0, 0.0), (0.25, 0.0), (0.25, 0.25), (0.0, 0.25)))
    a = build(quiet_config, clock, tmp_path, privacy_masks=(mask,))
    try:
        walk_object(a, frames=45)
        ev = a.store.list_events()[0]
        img = a.store.read_frame(ev.id, 0)
        assert img[:30, :40].max() == 0
        assert a.monitor.latest_image[:30, :40].max() == 0
    finally:
        a.close()


def test_periodic_snapshots(quiet_config, clock, tmp_path):
    rec = replace(quiet_config.recording, snapshot_interval_s=1.0)
    a = build(quiet_config, clock, tmp_path, recording=rec)
    try:
        a.monitor.run_frames(16)  # 5 fps -> 3.2 s
        assert len(a.store.list_snapshots()) == 4
    finally:
        a.close()


def test_manual_snapshot_captures_if_needed(app):
    sid = app.monitor.snapshot()
    assert app.store.snapshot_bytes(sid).startswith(b"\x89PNG")


def test_tamper_logged_once(app):
    app.rig.tamper.set_open(True)
    app.monitor.run_frames(3)
    app.rig.tamper.set_open(False)
    app.monitor.run_frames(1)
    messages = [e.message for e in app.log.entries(kind="tamper")]
    assert messages == ["enclosure opened", "enclosure closed"]
    assert not app.health()["tamper_open"]


def test_overheat_warning(app):
    app.rig.thermometer.ambient = 79.5
    app.monitor.run_frames(2)
    assert len(app.log.entries(kind="temperature")) == 1


def test_status_snapshot(app):
    app.monitor.run_frames(2)
    st = app.monitor.status()
    assert st["frames_processed"] == 2
    assert st["armed"] is True
    assert st["recorder"]["state"] == "idle"
    assert st["detector"]["name"] == "gaussian_background"
    assert st["last_result"]["motion"] is False


def test_background_thread_runs_in_real_time(quiet_config, tmp_path):
    cfg = replace(quiet_config, camera=replace(quiet_config.camera, fps=50.0))
    a = Application(cfg, data_root=tmp_path / "rt")
    try:
        a.monitor.start()
        a.monitor.start()  # idempotent
        import time

        deadline = time.time() + 5
        while a.monitor.frames_processed < 5 and time.time() < deadline:
            time.sleep(0.02)
        assert a.monitor.running
        a.monitor.stop()
        assert not a.monitor.running
        assert a.monitor.frames_processed >= 5
        assert [e.message for e in a.log.entries(kind="monitor")] == ["monitor started", "monitor stopped"]
    finally:
        a.close()


def test_retention_applied(app, clock):
    walk_object(app, frames=45)
    assert app.store.count_events() == 1
    clock.advance(15 * 86400)
    assert len(app.apply_retention()) == 1
    assert app.log.entries(kind="retention")


@pytest.mark.parametrize("method", ["frame_diff", "running_average"])
def test_other_detectors_end_to_end(quiet_config, clock, tmp_path, method):
    det = replace(quiet_config.detection, method=method)
    a = build(quiet_config, clock, tmp_path, detection=det)
    try:
        walk_object(a, frames=50)
        assert a.store.count_events() >= 1
    finally:
        a.close()
