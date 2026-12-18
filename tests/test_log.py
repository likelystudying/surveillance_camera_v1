from __future__ import annotations

import json

import pytest

from pisurveil.clock import ManualClock, iso
from pisurveil.services.log import SystemLog


def test_entries_and_filters(clock):
    log = SystemLog(clock)
    log.add("armed", "camera armed")
    clock.advance(1)
    log.add("event_started", "motion", "alert", event_id="e1")
    log.add("tamper", "lid open", "alert")
    assert [e.seq for e in log.entries()] == [1, 2, 3]
    assert [e.kind for e in log.entries(since=1)] == ["event_started", "tamper"]
    assert [e.seq for e in log.entries(kind="tamper")] == [3]
    assert len(log.entries(level="alert")) == 2
    assert log.last_seq == 3
    d = log.entries(kind="event_started")[0].to_dict()
    assert d["data"] == {"event_id": "e1"}
    assert d["iso"] == iso(clock.now())


def test_invalid_level(clock):
    with pytest.raises(ValueError):
        SystemLog(clock).add("x", "y", "panic")


def test_capacity(clock):
    log = SystemLog(clock, capacity=3)
    for i in range(5):
        log.add("x", str(i))
    assert [e.message for e in log.entries()] == ["2", "3", "4"]


def test_file_output(tmp_path, clock):
    path = tmp_path / "sub" / "log.jsonl"
    log = SystemLog(clock, path)
    log.add("a", "first")
    log.add("b", "second", value=2)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["kind"] for line in lines] == ["a", "b"]
    assert lines[1]["data"] == {"value": 2}


def test_subscribers_and_unsubscribe(clock):
    log = SystemLog(clock)
    got = []
    unsubscribe = log.subscribe(lambda e: got.append(e.kind))
    log.subscribe(lambda e: 1 / 0)  # a failing subscriber is ignored
    log.add("a", "x")
    unsubscribe()
    log.add("b", "y")
    assert got == ["a"]


def test_manual_clock():
    c = ManualClock(100.0)
    c.sleep(2.5)
    assert c.now() == 102.5
    c.set(10)
    assert c.now() == 10
    with pytest.raises(ValueError):
        c.advance(-1)
    assert iso(0.0) == "1970-01-01T00:00:00.000Z"
