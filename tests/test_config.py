from __future__ import annotations

from pathlib import Path

import pytest

from pisurveil.config import (
    CameraConfig,
    Config,
    ConfigError,
    DetectionConfig,
    RecordingConfig,
    ScheduleConfig,
    ScheduleWindow,
    ZoneConfig,
    from_dict,
    load,
    parse_hhmm,
)

from conftest import CONFIGS


def test_defaults_are_valid():
    cfg = load(None)
    assert cfg.camera.backend == "simulated"
    assert cfg.detection.method == "gaussian_background"


@pytest.mark.parametrize("name", ["default.toml", "front_door.toml"])
def test_example_configs_load(name):
    cfg = load(CONFIGS / name)
    assert cfg.name


def test_front_door_config_has_zones_and_mask():
    cfg = load(CONFIGS / "front_door.toml")
    assert [z.name for z in cfg.zones] == ["path", "door", "bushes"]
    assert cfg.zones[2].kind == "exclude"
    assert cfg.privacy_masks[0].name == "neighbour"
    assert cfg.schedule.mode == "windows"
    assert len(cfg.schedule.windows) == 2
    assert cfg.schedule.windows[1].start == "23:00"


def test_unknown_key_is_rejected():
    with pytest.raises(ConfigError, match="unknown key"):
        from_dict({"detection": {"treshold": 10}})


def test_unknown_top_level_key_is_rejected():
    with pytest.raises(ConfigError, match="top-level"):
        from_dict({"cameras": {}})


def test_section_must_be_table():
    with pytest.raises(ConfigError, match="must be a table"):
        from_dict({"camera": 3})


def test_missing_file(tmp_path: Path):
    with pytest.raises(ConfigError, match="not found"):
        load(tmp_path / "nope.toml")


def test_invalid_toml(tmp_path: Path):
    path = tmp_path / "bad.toml"
    path.write_text("[camera\nwidth = 3")
    with pytest.raises(ConfigError, match="invalid TOML"):
        load(path)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"backend": "webcam"},
        {"width": 8},
        {"width": 4000},
        {"fps": 0},
        {"noise": -1},
        {"activity": 2},
        {"object_speed": 0},
        {"day_length_s": -5},
    ],
)
def test_camera_validation(kwargs):
    with pytest.raises(ConfigError):
        CameraConfig(**kwargs).validate()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "magic"},
        {"downscale": 0},
        {"threshold": 0},
        {"sigma_k": 0},
        {"adapt_rate": 0},
        {"adapt_rate": 1.5},
        {"min_area": 0},
        {"min_changed_fraction": 0.7, "max_changed_fraction": 0.6},
        {"morph_open": -1},
    ],
)
def test_detection_validation(kwargs):
    with pytest.raises(ConfigError):
        DetectionConfig(**kwargs).validate()


@pytest.mark.parametrize(
    "kwargs",
    [{"pre_roll_frames": -1}, {"trigger_frames": 0}, {"max_event_frames": 1, "trigger_frames": 2}, {"keep_every": 0}],
)
def test_recording_validation(kwargs):
    with pytest.raises(ConfigError):
        RecordingConfig(**kwargs).validate()


def test_hardware_hysteresis_must_be_ordered():
    with pytest.raises(ConfigError, match="ir_on_below"):
        from_dict({"hardware": {"ir_on_below": 0.5, "ir_off_above": 0.3}})


def test_zone_validation():
    with pytest.raises(ConfigError, match="at least 3"):
        ZoneConfig("a", ((0, 0), (1, 1))).validate()
    with pytest.raises(ConfigError, match="in \\[0, 1\\]"):
        ZoneConfig("a", ((0, 0), (2, 0), (1, 1))).validate()
    with pytest.raises(ConfigError, match="kind"):
        ZoneConfig("a", ((0, 0), (1, 0), (1, 1)), kind="maybe").validate()
    with pytest.raises(ConfigError, match="sensitivity"):
        ZoneConfig("a", ((0, 0), (1, 0), (1, 1)), sensitivity=2.0).validate()


def test_duplicate_zone_names():
    zone = {"name": "a", "points": [[0, 0], [1, 0], [1, 1]]}
    with pytest.raises(ConfigError, match="unique"):
        from_dict({"zones": [zone, zone]})


def test_zone_points_become_tuples():
    cfg = from_dict({"zones": [{"name": "a", "points": [[0, 0], [1, 0], [1, 1]]}]})
    assert cfg.zones[0].points == ((0, 0), (1, 0), (1, 1))


def test_schedule_validation():
    with pytest.raises(ConfigError, match="mode"):
        ScheduleConfig(mode="sometimes").validate()
    with pytest.raises(ConfigError, match="at least one window"):
        ScheduleConfig(mode="windows").validate()
    with pytest.raises(ConfigError, match="days"):
        ScheduleWindow(days=("monday",)).validate()
    with pytest.raises(ConfigError, match="differ"):
        ScheduleWindow(start="08:00", end="08:00").validate()


@pytest.mark.parametrize("text,minutes", [("00:00", 0), ("08:30", 510), ("23:59", 1439), ("24:00", 1440)])
def test_parse_hhmm(text, minutes):
    assert parse_hhmm(text) == minutes


@pytest.mark.parametrize("text", ["8", "25:00", "24:01", "12:60", "ab:cd"])
def test_parse_hhmm_rejects(text):
    with pytest.raises(ConfigError):
        parse_hhmm(text)


def test_to_dict_round_trip():
    cfg = load(CONFIGS / "front_door.toml")
    data = cfg.to_dict()
    assert data["camera"]["width"] == 160
    assert data["zones"][0]["name"] == "path"
    assert isinstance(Config().to_dict()["detection"], dict)
