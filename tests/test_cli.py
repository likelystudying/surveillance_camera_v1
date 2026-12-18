from __future__ import annotations

import json
import zipfile

import pytest

from pisurveil.cli import build_parser, main

from conftest import CONFIGS


@pytest.fixture
def data(tmp_path):
    return str(tmp_path / "data")


def run_demo(data, capsys, config="default.toml"):
    assert main(["-c", str(CONFIGS / config), "--data", data, "run", "--demo", "-n", "60"]) == 0
    return json.loads(capsys.readouterr().out)


def test_parser_requires_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_run_demo_records_event(data, capsys):
    out = run_demo(data, capsys)
    assert out["frames"] > 60
    assert len(out["events"]) >= 1


def test_run_front_door_records_zone_names(data, capsys):
    out = run_demo(data, capsys, "front_door.toml")
    zones = {z for e in out["events"] for z in e["zones"]}
    assert zones <= {"path", "door"}
    assert zones


def test_events_show_export_delete(data, capsys, tmp_path):
    event_id = run_demo(data, capsys)["events"][0]["id"]
    assert main(["--data", data, "events"]) == 0
    assert event_id in capsys.readouterr().out
    assert main(["--data", data, "show", event_id]) == 0
    assert json.loads(capsys.readouterr().out)["id"] == event_id
    out_zip = tmp_path / "e.zip"
    assert main(["--data", data, "export", event_id, "-o", str(out_zip)]) == 0
    assert zipfile.is_zipfile(out_zip)
    capsys.readouterr()
    assert main(["--data", data, "delete", event_id]) == 0
    assert main(["--data", data, "show", event_id]) == 2
    assert "unknown event" in capsys.readouterr().err


def test_verify_and_purge(data, capsys):
    run_demo(data, capsys)
    assert main(["--data", data, "verify"]) == 0
    assert json.loads(capsys.readouterr().out)["passed"]
    assert main(["--data", data, "purge"]) == 0
    assert "purged 0" in capsys.readouterr().out


def test_selftest(data, capsys):
    assert main(["--data", data, "selftest"]) == 0
    assert all(r["passed"] for r in json.loads(capsys.readouterr().out))


def test_config_command(capsys):
    assert main(["-c", str(CONFIGS / "front_door.toml"), "config"]) == 0
    assert json.loads(capsys.readouterr().out)["name"] == "front-door"


def test_bad_config_is_error(tmp_path, capsys):
    bad = tmp_path / "bad.toml"
    bad.write_text("[detection]\nmethod = 'magic'\n")
    assert main(["-c", str(bad), "config"]) == 2
    assert "unknown detector" in capsys.readouterr().err


def test_benchmark_command(capsys):
    assert main(["benchmark", "-m", "running_average", "-n", "60"]) == 0
    out = capsys.readouterr().out
    assert "running_average" in out and "hit rate" in out
