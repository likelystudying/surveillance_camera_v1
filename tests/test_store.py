from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pytest

from pisurveil.storage import EventStore, StoreError, dumps

from conftest import solid

T0 = 1_800_000_000.0


def make_event(store: EventStore, start: float = T0, frames: int = 3, kept: bool = False) -> str:
    eid = store.create_event(start)
    for i in range(frames):
        store.add_frame(eid, solid(10 * i), start + i * 0.2, 0.01 * (i + 1))
    store.finish_event(eid, start + frames * 0.2, ["path", "door", "path"], {"motion_frames": frames})
    if kept:
        store.set_flags(eid, kept=True)
    return eid


def test_create_event_ids_are_unique_and_sortable(store):
    a = store.create_event(T0)
    b = store.create_event(T0)
    assert a != b
    assert a.startswith("evt-2027")
    assert a < b


def test_add_frames_and_finish(store):
    eid = make_event(store, frames=4)
    rec = store.get_event(eid)
    assert rec.frames == 4
    assert rec.peak_score == pytest.approx(0.04)
    assert rec.zones == ["door", "path"]
    assert rec.summary == {"motion_frames": 4}
    assert rec.duration == pytest.approx(0.8)
    assert not rec.open
    assert rec.size_bytes > 0
    d = rec.to_dict()
    assert d["started_iso"].endswith("Z")
    assert d["open"] is False


def test_open_event_has_no_end(store):
    eid = store.create_event(T0)
    rec = store.get_event(eid)
    assert rec.open and rec.duration == 0.0


def test_cannot_add_to_closed_event(store):
    eid = make_event(store)
    with pytest.raises(StoreError, match="closed"):
        store.add_frame(eid, solid(1), T0, 0.0)
    with pytest.raises(StoreError, match="closed"):
        store.finish_event(eid, T0 + 1, [], {})


def test_unknown_event(store):
    with pytest.raises(StoreError, match="unknown"):
        store.get_event("evt-nope")
    with pytest.raises(StoreError, match="has no frame"):
        store.frame_bytes(make_event(store), 99)


def test_frames_round_trip(store):
    eid = make_event(store, frames=2)
    frames = store.frames(eid)
    assert [f["idx"] for f in frames] == [0, 1]
    assert np.array_equal(store.read_frame(eid, 1), solid(10))


def test_preview(store):
    eid = store.create_event(T0)
    store.add_frame(eid, solid(5), T0, 0.1)
    with pytest.raises(StoreError, match="has no preview"):
        store.preview_bytes(eid)
    store.finish_event(eid, T0 + 1, [], {}, preview=solid(50, 32, 16))
    assert store.preview_bytes(eid).startswith(b"\x89PNG")


def test_list_and_filters(store):
    a = make_event(store, T0)
    b = make_event(store, T0 + 100, kept=True)
    c = make_event(store, T0 + 200)
    store.set_flags(c, reviewed=True)
    assert [e.id for e in store.list_events()] == [c, b, a]
    assert [e.id for e in store.list_events(limit=1, offset=1)] == [b]
    assert [e.id for e in store.list_events(since=T0 + 50)] == [c, b]
    assert [e.id for e in store.list_events(until=T0 + 150)] == [b, a]
    assert [e.id for e in store.list_events(kept=True)] == [b]
    assert [e.id for e in store.list_events(reviewed=False)] == [b, a]
    assert len(store.list_events(zone="door")) == 3
    assert store.list_events(zone="garage") == []
    assert store.count_events() == 3


def test_set_flags_and_note(store):
    eid = make_event(store)
    rec = store.set_flags(eid, kept=True, reviewed=True, note="the cat" * 200)
    assert rec.kept and rec.reviewed
    assert len(rec.note) == 500


def test_delete_event_removes_files(store):
    eid = make_event(store)
    folder = store.root / "events" / eid
    assert folder.exists()
    store.delete_event(eid)
    assert not folder.exists()
    with pytest.raises(StoreError):
        store.get_event(eid)


def test_cannot_delete_open_event(store):
    eid = store.create_event(T0)
    with pytest.raises(StoreError, match="still recording"):
        store.delete_event(eid)


def test_export_zip(store):
    eid = store.create_event(T0)
    store.add_frame(eid, solid(1), T0, 0.1)
    store.finish_event(eid, T0 + 1, ["path"], {"x": 1}, preview=solid(2))
    with zipfile.ZipFile(io.BytesIO(store.export_event(eid))) as zf:
        names = sorted(zf.namelist())
        manifest = json.loads(zf.read(f"{eid}/event.json"))
    assert names == [f"{eid}/000000.png", f"{eid}/event.json", f"{eid}/preview.png"]
    assert manifest["event"]["zones"] == ["path"]
    assert len(manifest["frames"]) == 1


def test_snapshots(store):
    sid = store.save_snapshot(solid(3), T0, "interval")
    store.save_snapshot(solid(4), T0 + 10)
    snaps = store.list_snapshots()
    assert len(snaps) == 2
    assert snaps[1]["id"] == sid and snaps[1]["reason"] == "interval"
    assert store.snapshot_bytes(sid).startswith(b"\x89PNG")
    with pytest.raises(StoreError):
        store.snapshot_bytes("snap-x")
    assert store.delete_snapshots_before(T0 + 5) == 1
    assert len(store.list_snapshots()) == 1


def test_stats(store):
    make_event(store, frames=2, kept=True)
    make_event(store, T0 + 10, frames=3)
    store.save_snapshot(solid(1), T0)
    s = store.stats()
    assert s["events"] == 2
    assert s["frames"] == 5
    assert s["kept"] == 1
    assert s["unreviewed"] == 2
    assert s["snapshots"] == 1
    assert s["bytes"] == store.total_bytes() > 0
    assert s["oldest"] == T0


def test_verify_detects_missing_and_corrupt(store):
    eid = make_event(store, frames=3)
    assert store.verify()["passed"]
    frames = store.frames(eid)
    (store.root / frames[0]["path"]).unlink()
    (store.root / frames[1]["path"]).write_bytes(b"tampered")
    report = store.verify()
    assert not report["passed"]
    assert report["missing"] == [frames[0]["path"]]
    assert report["corrupt"] == [frames[1]["path"]]
    assert report["ok"] == 1


def test_purge_by_count_age_and_size(store):
    ids = [make_event(store, T0 + i * 100) for i in range(5)]
    assert store.purge(T0 + 500, max_events=3, max_bytes=10**9, max_age_s=10**9) == ids[:2]
    assert store.purge(T0 + 500, max_events=10, max_bytes=10**9, max_age_s=250) == [ids[2]]
    remaining = store.total_bytes()
    assert store.purge(T0 + 500, max_events=10, max_bytes=remaining - 1, max_age_s=10**9) == [ids[3]]


def test_purge_protects_kept_events(store):
    old = make_event(store, T0, kept=True)
    new = make_event(store, T0 + 100)
    deleted = store.purge(T0 + 10_000, max_events=10, max_bytes=10**9, max_age_s=1)
    assert deleted == [new]
    assert store.get_event(old).kept
    assert store.purge(T0 + 10_000, 10, 10**9, 1, protect_kept=False) == [old]


def test_purge_skips_open_events(store):
    eid = store.create_event(T0)
    assert store.purge(T0 + 10**6, 1, 1, 1) == []
    assert store.get_event(eid).open


def test_store_reopens_existing_index(tmp_path):
    s = EventStore(tmp_path)
    eid = make_event(s)
    s.close()
    s2 = EventStore(tmp_path)
    assert s2.get_event(eid).frames == 3
    s2.close()


def test_dumps_handles_numpy():
    out = json.loads(dumps({"a": np.int64(3), "b": np.float32(0.5), "c": np.array([1, 2]), "d": np.bool_(True), "e": {2, 1}}))
    assert out == {"a": 3, "b": 0.5, "c": [1, 2], "d": True, "e": [1, 2]}
    with pytest.raises(TypeError):
        dumps({"x": object()})
