"""The monitoring loop: capture, mask, detect, record, repeat.

One call to :meth:`Monitor.step` handles one frame:

1. capture a frame from the camera;
2. black out privacy masks;
3. switch night mode and the IR illuminator with hysteresis on brightness;
4. read the PIR sensor (the simulator stimulates it when objects are in view);
5. run the motion detector;
6. pass the result to the recorder, which opens and closes events;
7. update the status LED, check the tamper switch and the temperature;
8. keep the latest frame for the live view and take periodic snapshots.

:meth:`Monitor.start` runs ``step`` in a background thread at the
configured frame rate; tests call ``step`` directly with a manual clock.
"""

from __future__ import annotations

import threading
from dataclasses import replace
from typing import Any

import numpy as np

from pisurveil import imaging
from pisurveil.camera.base import CameraBackend, CameraError, Frame
from pisurveil.camera.simulated import SimulatedCamera
from pisurveil.clock import Clock
from pisurveil.config import Config
from pisurveil.detection import MotionDetector, MotionResult, PrivacyMask, create
from pisurveil.hardware import HardwareError, Rig
from pisurveil.services.log import SystemLog
from pisurveil.services.recorder import EventRecorder, RecorderState
from pisurveil.services.schedule import ArmingSchedule
from pisurveil.storage.store import EventStore


class Monitor:
    def __init__(
        self,
        config: Config,
        camera: CameraBackend,
        rig: Rig,
        store: EventStore,
        log: SystemLog,
        clock: Clock,
    ) -> None:
        self.config = config
        self.camera = camera
        self.rig = rig
        self.store = store
        self.log = log
        self.clock = clock
        self.detector: MotionDetector = create(config.detection, config.zones)
        self.privacy = PrivacyMask(config.privacy_masks, config.camera.width, config.camera.height)
        self.schedule = ArmingSchedule(config.schedule)
        self.recorder = EventRecorder(config.recording, store, self._on_recorder_event)
        self.latest: Frame | None = None
        self.latest_image: np.ndarray | None = None
        self.latest_result: MotionResult | None = None
        self.frames_processed = 0
        self.errors = 0
        self._armed_state: bool | None = None
        self._tamper_reported = False
        self._overheat_reported = False
        self._last_snapshot = 0.0
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.RLock()

    # Recorder callback -------------------------------------------------------

    def _on_recorder_event(self, kind: str, data: dict[str, Any]) -> None:
        if kind == "event_started":
            self.log.add("event_started", f"motion event {data['event_id']} started", "alert", **data)
        elif kind == "event_finished":
            summary = data.get("summary", {})
            self.log.add(
                "event_finished",
                f"motion event {data['id']} finished after {data['frames']} frames",
                "info",
                event_id=data["id"],
                frames=data["frames"],
                zones=data["zones"],
                directions=summary.get("directions", []),
            )

    # Arming --------------------------------------------------------------------

    def armed(self) -> bool:
        return self.schedule.armed(self.clock.datetime())

    def arm(self, armed: bool) -> None:
        with self._lock:
            self.schedule.override(armed, self.clock.datetime())
            self._update_armed()

    def _update_armed(self) -> bool:
        armed = self.armed()
        if armed != self._armed_state:
            self._armed_state = armed
            self.log.add("armed" if armed else "disarmed", "camera armed" if armed else "camera disarmed")
            if not armed:
                self.detector.reset()
        return armed

    # Peripherals ---------------------------------------------------------------

    def _night_mode(self, frame: Frame, image: np.ndarray) -> None:
        hw = self.config.hardware
        brightness = imaging.mean_brightness(image)
        night = self.camera.night_mode
        if not night and brightness < hw.ir_on_below:
            self._set_night(True, brightness)
        elif night and self._ambient_brightness(frame, brightness) > hw.ir_off_above:
            self._set_night(False, brightness)

    @staticmethod
    def _ambient_brightness(frame: Frame, brightness: float) -> float:
        """Brightness the frame would have without the IR illuminator.

        In night mode the illuminator lights the scene, so the raw frame
        brightness would keep night mode on forever or flip it off at once.
        The simulator reports the ambient and total light levels; a real
        camera would use the ISP's lux estimate or a separate light sensor.
        Without either, the raw brightness is used.
        """
        ambient = frame.metadata.get("ambient_light")
        total = frame.metadata.get("light_level")
        if ambient is None or not total:
            return brightness
        return brightness * float(ambient) / float(total)

    def _set_night(self, enabled: bool, brightness: float) -> None:
        self.camera.set_night_mode(enabled)
        try:
            self.rig.ir.set_level(1.0 if enabled else 0.0)
        except HardwareError as exc:
            self.log.add("hardware", f"IR illuminator: {exc}", "warning")
        if isinstance(self.camera, SimulatedCamera):
            self.camera.set_ir_level(self.rig.ir.level)
        # The image changes completely when switching modes.
        self.detector.reset()
        self.log.add("night_mode", "night mode on" if enabled else "night mode off", brightness=round(brightness, 3))

    def _read_pir(self, frame: Frame) -> bool | None:
        if not self.config.hardware.pir_enabled:
            return None
        if frame.truth.get("boxes"):
            self.rig.pir.stimulate()
        try:
            return self.rig.pir.triggered()
        except HardwareError:
            return None

    def _check_tamper(self) -> None:
        try:
            opened = self.rig.tamper.is_open()
        except HardwareError:
            return
        if opened and not self._tamper_reported:
            self.log.add("tamper", "enclosure opened", "alert")
            self._tamper_reported = True
        elif not opened and self._tamper_reported:
            self.log.add("tamper", "enclosure closed")
            self._tamper_reported = False

    def _check_temperature(self) -> None:
        recording = self.recorder.state in (RecorderState.RECORDING, RecorderState.POST_ROLL)
        self.rig.thermometer.set_load(0.3 * self.rig.ir.level + (0.5 if recording else 0.1))
        hot = self.rig.overheated()
        if hot and not self._overheat_reported:
            self.log.add("temperature", "board temperature above limit", "warning")
        self._overheat_reported = hot

    def _update_led(self, armed: bool) -> None:
        if self.recorder.state in (RecorderState.RECORDING, RecorderState.POST_ROLL):
            pattern = "fast_blink"
        elif armed:
            pattern = "on"
        else:
            pattern = "slow_blink"
        try:
            self.rig.led.set_pattern(pattern)
        except HardwareError:
            pass

    # Main loop -----------------------------------------------------------------

    def step(self) -> MotionResult:
        with self._lock:
            frame = self.camera.capture()
            image = self.privacy.apply(frame.image)
            self._night_mode(frame, image)
            armed = self._update_armed()
            pir = self._read_pir(frame)
            result = self.detector.process(image)
            if (
                result.motion
                and self.config.detection.require_pir
                and pir is False
                and self.recorder.current is None
            ):
                result = replace(result, motion=False)
            self.recorder.update(frame, image, result, armed=armed, pir=pir)
            self._update_led(armed)
            self._check_tamper()
            self._check_temperature()
            self.latest, self.latest_image, self.latest_result = frame, image, result
            interval = self.config.recording.snapshot_interval_s
            if interval and frame.timestamp - self._last_snapshot >= interval:
                self.store.save_snapshot(image, frame.timestamp, "interval")
                self._last_snapshot = frame.timestamp
            self.frames_processed += 1
            return result

    def run_frames(self, count: int, advance: bool = True) -> list[MotionResult]:
        """Process ``count`` frames, advancing the clock by one frame period each."""
        period = 1.0 / self.config.camera.fps
        out = []
        for _ in range(count):
            out.append(self.step())
            if advance:
                self.clock.sleep(period)
        return out

    def _loop(self) -> None:
        period = 1.0 / self.config.camera.fps
        while not self._stop.is_set():
            started = self.clock.now()
            try:
                self.step()
            except (CameraError, HardwareError, OSError) as exc:
                self.errors += 1
                self.log.add("error", f"monitor step failed: {exc}", "warning")
            elapsed = self.clock.now() - started
            self._stop.wait(max(0.0, period - elapsed))

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        if not self.camera.started:
            self.camera.start()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="pisurveil-monitor", daemon=True)
        self._thread.start()
        self.log.add("monitor", "monitor started")

    def stop(self) -> None:
        if not self.running:
            return
        self._stop.set()
        assert self._thread is not None
        self._thread.join(5)
        self._thread = None
        with self._lock:
            self.recorder.flush(self.clock.now())
        self.log.add("monitor", "monitor stopped")

    def snapshot(self, reason: str = "manual") -> str:
        with self._lock:
            if self.latest_image is None:
                self.step()
            assert self.latest_image is not None and self.latest is not None
            return self.store.save_snapshot(self.latest_image, self.latest.timestamp, reason)

    def status(self) -> dict[str, Any]:
        result = self.latest_result
        return {
            "running": self.running,
            "armed": self.armed(),
            "frames_processed": self.frames_processed,
            "errors": self.errors,
            "night_mode": self.camera.night_mode,
            "detector": self.detector.describe(),
            "recorder": self.recorder.describe(),
            "last_result": result.to_dict() if result else None,
            "camera": self.camera.describe(),
        }
