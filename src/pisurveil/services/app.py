"""Wires configuration, camera, hardware, storage and the monitor together."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from pisurveil.camera import CameraBackend, create_camera
from pisurveil.clock import Clock
from pisurveil.config import Config
from pisurveil.hardware import Rig
from pisurveil.services.log import SystemLog
from pisurveil.services.monitor import Monitor
from pisurveil.storage.store import EventStore


class Application:
    def __init__(
        self,
        config: Config,
        clock: Clock | None = None,
        data_root: str | Path | None = None,
        camera: CameraBackend | None = None,
    ) -> None:
        if data_root is not None:
            config = replace(config, storage=replace(config.storage, root=str(data_root)))
        self.config = config
        self.clock = clock or Clock()
        self.root = Path(config.storage.root)
        self.store = EventStore(self.root)
        self.log = SystemLog(self.clock, self.root / "system.log.jsonl")
        self.rig = Rig(config.hardware, self.clock)
        self.rig.connect_all()
        self.camera = camera or create_camera(config.camera, self.clock)
        self.camera.start()
        self.monitor = Monitor(config, self.camera, self.rig, self.store, self.log, self.clock)
        self.log.add("startup", f"configuration {config.name!r} loaded", detector=config.detection.method)

    def apply_retention(self) -> list[str]:
        r = self.config.retention
        deleted = self.store.purge(
            now=self.clock.now(),
            max_events=r.max_events,
            max_bytes=int(r.max_megabytes * 1024 * 1024),
            max_age_s=r.max_age_days * 86400.0,
            protect_kept=r.protect_kept,
        )
        snaps = self.store.delete_snapshots_before(self.clock.now() - r.max_age_days * 86400.0)
        if deleted or snaps:
            self.log.add("retention", f"purged {len(deleted)} events and {snaps} snapshots", events=deleted)
        return deleted

    def health(self) -> dict[str, Any]:
        tamper = self.rig.tamper.describe().get("open", False)
        healthy = self.rig.healthy() and self.camera.started and not tamper
        return {
            "healthy": healthy,
            "camera": self.camera.started,
            "devices": {name: d.state.value for name, d in self.rig.devices.items()},
            "tamper_open": tamper,
            "overheated": self.rig.overheated(),
        }

    def close(self) -> None:
        self.monitor.stop()
        self.monitor.recorder.flush(self.clock.now())
        self.camera.stop()
        self.rig.disconnect_all()
        self.store.close()
