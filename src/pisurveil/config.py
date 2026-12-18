"""Configuration for the surveillance camera.

A configuration is a TOML file with these tables:

``[camera]``
    Backend and, for the simulator, the scene to render (resolution, frame
    rate, noise, lighting cycle, moving objects).

``[hardware]``
    Mock peripherals: IR illuminator, PIR sensor, status LED, tamper switch
    and the board thermometer.

``[detection]``
    Which motion detector to run and its thresholds.

``[recording]``, ``[storage]``, ``[retention]``
    Pre/post-roll, clip length, where clips are written and when old ones are
    removed.

``[schedule]``
    When the camera arms itself.

``[web]``
    The local HTTP server.

``[[zones]]`` and ``[[privacy_masks]]``
    Polygons in normalised image coordinates. Zones decide where motion
    counts; privacy masks are blacked out before anything is stored or shown.

Unknown keys are rejected so a typo in a threshold fails loudly instead of
silently falling back to the default.
"""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

SUPPORTED_BACKENDS = ("simulated", "picamera2")
SUPPORTED_DETECTORS = ("frame_diff", "running_average", "gaussian_background")
ZONE_KINDS = ("include", "exclude")
WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


class ConfigError(ValueError):
    """Raised for invalid or inconsistent configuration."""


@dataclass(frozen=True)
class CameraConfig:
    backend: str = "simulated"
    width: int = 160
    height: int = 120
    fps: float = 5.0
    seed: int = 7
    # Simulator only ------------------------------------------------------
    noise: float = 0.015
    # Number of moving objects that wander through the scene.
    objects: int = 1
    object_speed: float = 6.0
    # Probability per frame that an idle object starts crossing the view.
    activity: float = 0.05
    # Length of a simulated day in seconds; 0 keeps the lighting constant.
    day_length_s: float = 0.0
    # Peak-to-peak flicker of the global brightness (mains lighting, clouds).
    flicker: float = 0.0
    # Pixels of random camera shake per frame (wind on an outdoor mount).
    shake_px: float = 0.0

    def validate(self) -> None:
        if self.backend not in SUPPORTED_BACKENDS:
            raise ConfigError(f"unknown camera backend {self.backend!r}; expected one of {SUPPORTED_BACKENDS}")
        if self.width < 32 or self.height < 32:
            raise ConfigError("camera resolution must be at least 32x32")
        if self.width > 1920 or self.height > 1080:
            raise ConfigError("camera resolution must be at most 1920x1080")
        if not 0.1 <= self.fps <= 60:
            raise ConfigError("fps must be in [0.1, 60]")
        if self.noise < 0 or self.flicker < 0 or self.shake_px < 0:
            raise ConfigError("noise, flicker and shake_px must be non-negative")
        if self.objects < 0 or self.object_speed <= 0:
            raise ConfigError("objects must be >= 0 and object_speed positive")
        if not 0.0 <= self.activity <= 1.0:
            raise ConfigError("activity must be in [0, 1]")
        if self.day_length_s < 0:
            raise ConfigError("day_length_s must be non-negative")


@dataclass(frozen=True)
class HardwareConfig:
    pir_enabled: bool = True
    # Seconds the PIR output stays high after the last trigger.
    pir_hold_s: float = 2.0
    # Mean frame brightness (0..1) below which the IR illuminator turns on,
    # and the higher level at which it turns off again (hysteresis).
    ir_on_below: float = 0.18
    ir_off_above: float = 0.30
    ambient_celsius: float = 35.0
    max_safe_celsius: float = 80.0

    def validate(self) -> None:
        if self.pir_hold_s < 0:
            raise ConfigError("pir_hold_s must be non-negative")
        if not 0.0 <= self.ir_on_below < self.ir_off_above <= 1.0:
            raise ConfigError("need 0 <= ir_on_below < ir_off_above <= 1")
        if self.max_safe_celsius <= self.ambient_celsius:
            raise ConfigError("max_safe_celsius must be above ambient_celsius")


@dataclass(frozen=True)
class DetectionConfig:
    method: str = "gaussian_background"
    # Work on a downscaled grey frame; 2 halves each dimension.
    downscale: int = 2
    blur_sigma: float = 1.0
    # Absolute grey-level difference (0..255) for frame differencing and the
    # running average.
    threshold: int = 25
    # Deviation in standard deviations for the per-pixel Gaussian method.
    sigma_k: float = 3.0
    # How quickly the background estimate follows the scene (0..1 per frame).
    adapt_rate: float = 0.05
    # Frames used to settle the background before detection starts.
    warmup_frames: int = 10
    min_area: int = 12
    # Fraction of in-zone pixels that must change before a frame counts.
    min_changed_fraction: float = 0.002
    # A frame where more than this fraction changes is treated as a global
    # lighting change (lights on, IR switching) rather than motion.
    max_changed_fraction: float = 0.6
    morph_open: int = 1
    morph_close: int = 1
    # Require the PIR sensor to agree before an event opens.
    require_pir: bool = False

    def validate(self) -> None:
        if self.method not in SUPPORTED_DETECTORS:
            raise ConfigError(f"unknown detector {self.method!r}; expected one of {SUPPORTED_DETECTORS}")
        if self.downscale < 1 or self.downscale > 8:
            raise ConfigError("downscale must be in [1, 8]")
        if self.blur_sigma < 0:
            raise ConfigError("blur_sigma must be non-negative")
        if not 1 <= self.threshold <= 254:
            raise ConfigError("threshold must be in [1, 254]")
        if self.sigma_k <= 0:
            raise ConfigError("sigma_k must be positive")
        if not 0.0 < self.adapt_rate <= 1.0:
            raise ConfigError("adapt_rate must be in (0, 1]")
        if self.warmup_frames < 0 or self.min_area < 1:
            raise ConfigError("warmup_frames must be >= 0 and min_area >= 1")
        if not 0.0 <= self.min_changed_fraction < self.max_changed_fraction <= 1.0:
            raise ConfigError("need 0 <= min_changed_fraction < max_changed_fraction <= 1")
        if self.morph_open < 0 or self.morph_close < 0:
            raise ConfigError("morphology radii must be non-negative")


@dataclass(frozen=True)
class RecordingConfig:
    pre_roll_frames: int = 5
    post_roll_frames: int = 10
    # Consecutive motion frames needed to open an event (debounce).
    trigger_frames: int = 2
    max_event_frames: int = 300
    # Seconds after an event closes before a new one may open.
    cooldown_s: float = 2.0
    # Keep every Nth frame of a clip; 1 keeps all.
    keep_every: int = 1
    snapshot_interval_s: float = 0.0
    draw_boxes: bool = True

    def validate(self) -> None:
        if self.pre_roll_frames < 0 or self.post_roll_frames < 0:
            raise ConfigError("pre/post roll must be non-negative")
        if self.trigger_frames < 1:
            raise ConfigError("trigger_frames must be >= 1")
        if self.max_event_frames < self.trigger_frames:
            raise ConfigError("max_event_frames must be >= trigger_frames")
        if self.cooldown_s < 0 or self.snapshot_interval_s < 0:
            raise ConfigError("cooldown_s and snapshot_interval_s must be non-negative")
        if self.keep_every < 1:
            raise ConfigError("keep_every must be >= 1")


@dataclass(frozen=True)
class StorageConfig:
    root: str = "data"

    def validate(self) -> None:
        if not self.root:
            raise ConfigError("storage root must not be empty")


@dataclass(frozen=True)
class RetentionConfig:
    max_events: int = 500
    max_megabytes: float = 1024.0
    max_age_days: float = 14.0
    # Events marked as kept are never purged automatically.
    protect_kept: bool = True

    def validate(self) -> None:
        if self.max_events < 1:
            raise ConfigError("max_events must be >= 1")
        if self.max_megabytes <= 0 or self.max_age_days <= 0:
            raise ConfigError("max_megabytes and max_age_days must be positive")


@dataclass(frozen=True)
class ScheduleWindow:
    days: tuple[str, ...] = WEEKDAYS
    start: str = "00:00"
    end: str = "24:00"

    def validate(self) -> None:
        bad = [d for d in self.days if d not in WEEKDAYS]
        if bad or not self.days:
            raise ConfigError(f"schedule days must be a non-empty subset of {WEEKDAYS}, got {self.days}")
        start, end = parse_hhmm(self.start), parse_hhmm(self.end)
        if start == end:
            raise ConfigError("schedule window start and end must differ")


@dataclass(frozen=True)
class ScheduleConfig:
    # "always", "never" or "windows"; manual arm/disarm overrides until the
    # next window boundary.
    mode: str = "always"
    windows: tuple[ScheduleWindow, ...] = ()

    def validate(self) -> None:
        if self.mode not in ("always", "never", "windows"):
            raise ConfigError("schedule mode must be always, never or windows")
        if self.mode == "windows" and not self.windows:
            raise ConfigError("schedule mode 'windows' needs at least one window")
        for window in self.windows:
            window.validate()


@dataclass(frozen=True)
class WebConfig:
    host: str = "127.0.0.1"
    port: int = 8080
    max_body_bytes: int = 64 * 1024

    def validate(self) -> None:
        if not 0 <= self.port <= 65535:
            raise ConfigError("port must be in [0, 65535]")
        if self.max_body_bytes < 1024:
            raise ConfigError("max_body_bytes must be at least 1024")


@dataclass(frozen=True)
class ZoneConfig:
    name: str
    points: tuple[tuple[float, float], ...]
    kind: str = "include"
    # Per-zone override of the minimum changed fraction; None uses the global one.
    sensitivity: float | None = None

    def validate(self) -> None:
        if not self.name:
            raise ConfigError("zone name must not be empty")
        if self.kind not in ZONE_KINDS:
            raise ConfigError(f"zone kind must be one of {ZONE_KINDS}")
        validate_polygon(self.name, self.points)
        if self.sensitivity is not None and not 0.0 <= self.sensitivity <= 1.0:
            raise ConfigError(f"zone {self.name!r}: sensitivity must be in [0, 1]")


@dataclass(frozen=True)
class MaskConfig:
    name: str
    points: tuple[tuple[float, float], ...]

    def validate(self) -> None:
        validate_polygon(self.name, self.points)


@dataclass(frozen=True)
class Config:
    name: str = "default"
    camera: CameraConfig = field(default_factory=CameraConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    recording: RecordingConfig = field(default_factory=RecordingConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    retention: RetentionConfig = field(default_factory=RetentionConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    web: WebConfig = field(default_factory=WebConfig)
    zones: tuple[ZoneConfig, ...] = ()
    privacy_masks: tuple[MaskConfig, ...] = ()

    def validate(self) -> "Config":
        for section in (
            self.camera,
            self.hardware,
            self.detection,
            self.recording,
            self.storage,
            self.retention,
            self.schedule,
            self.web,
        ):
            section.validate()
        names = [z.name for z in self.zones]
        if len(names) != len(set(names)):
            raise ConfigError("zone names must be unique")
        for zone in self.zones:
            zone.validate()
        for mask in self.privacy_masks:
            mask.validate()
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_hhmm(text: str) -> int:
    """Return minutes since midnight for ``HH:MM``; ``24:00`` is allowed."""
    try:
        hh, mm = text.split(":")
        hours, minutes = int(hh), int(mm)
    except ValueError:
        raise ConfigError(f"time must be HH:MM, got {text!r}") from None
    if not (0 <= hours <= 24 and 0 <= minutes < 60) or (hours == 24 and minutes):
        raise ConfigError(f"time out of range: {text!r}")
    return hours * 60 + minutes


def validate_polygon(name: str, points: tuple[tuple[float, float], ...]) -> None:
    if len(points) < 3:
        raise ConfigError(f"polygon {name!r} needs at least 3 points")
    for point in points:
        if len(point) != 2 or not all(0.0 <= v <= 1.0 for v in point):
            raise ConfigError(f"polygon {name!r}: points must be (x, y) pairs in [0, 1]")


def _build(cls: type, data: dict[str, Any], where: str) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"[{where}] must be a table")
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ConfigError(f"unknown key(s) in [{where}]: {', '.join(unknown)}")
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        if isinstance(value, list):
            value = tuple(tuple(v) if isinstance(v, list) else v for v in value)
        kwargs[key] = value
    try:
        return cls(**kwargs)
    except TypeError as exc:
        raise ConfigError(f"[{where}]: {exc}") from exc


def from_dict(data: dict[str, Any]) -> Config:
    data = dict(data)
    sections = {
        "camera": CameraConfig,
        "hardware": HardwareConfig,
        "detection": DetectionConfig,
        "recording": RecordingConfig,
        "storage": StorageConfig,
        "retention": RetentionConfig,
        "web": WebConfig,
    }
    kwargs: dict[str, Any] = {}
    if "name" in data:
        kwargs["name"] = str(data.pop("name"))
    for key, cls in sections.items():
        if key in data:
            kwargs[key] = _build(cls, data.pop(key), key)
    if "schedule" in data:
        raw = dict(data.pop("schedule"))
        windows = tuple(_build(ScheduleWindow, w, "schedule.windows") for w in raw.pop("windows", []))
        kwargs["schedule"] = _build(ScheduleConfig, {**raw, "windows": windows}, "schedule")
    if "zones" in data:
        kwargs["zones"] = tuple(_build(ZoneConfig, z, "zones") for z in data.pop("zones"))
    if "privacy_masks" in data:
        kwargs["privacy_masks"] = tuple(_build(MaskConfig, m, "privacy_masks") for m in data.pop("privacy_masks"))
    if data:
        raise ConfigError(f"unknown top-level key(s): {', '.join(sorted(data))}")
    return Config(**kwargs).validate()


def load(path: str | Path | None) -> Config:
    """Load and validate a TOML file; ``None`` returns the defaults."""
    if path is None:
        return Config().validate()
    path = Path(path)
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {path}: {exc}") from exc
    return from_dict(data)
