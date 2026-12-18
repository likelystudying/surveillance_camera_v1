"""End-to-end tests against a real HTTP server on a free port."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
import zipfile

import pytest

from pisurveil.services.app import Application
from pisurveil.storage.png import decode_png
from pisurveil.web.server import WebServer


@pytest.fixture
def server(app: Application):
    srv = WebServer(app, host="127.0.0.1", port=0)
    srv.start_background()
    yield srv
    srv.shutdown()


def call(server, method, path, body=None, raw=False):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(server.url + path, data=data, method=method)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            payload = resp.read()
            status, ctype, headers = resp.status, resp.headers.get("Content-Type"), resp.headers
    except urllib.error.HTTPError as exc:
        payload, status, ctype, headers = exc.read(), exc.code, exc.headers.get("Content-Type"), exc.headers
    if raw:
        return status, payload, ctype, headers
    return status, json.loads(payload) if payload else None


def record_event(server):
    call(server, "POST", "/api/monitor/step", {"frames": 10})
    call(server, "POST", "/api/sim/object", {"x": 0, "y": 72, "vx": 5})
    call(server, "POST", "/api/monitor/step", {"frames": 50})
    status, data = call(server, "GET", "/api/events")
    assert status == 200 and data["events"]
    return data["events"][0]["id"]


def test_index_and_static(server):
    status, body, ctype, _ = call(server, "GET", "/", raw=True)
    assert status == 200 and b"Pi surveillance camera" in body and ctype.startswith("text/html")
    for name, kind in (("app.js", "text/javascript"), ("style.css", "text/css")):
        status, _, ctype, _ = call(server, "GET", f"/static/{name}", raw=True)
        assert status == 200 and ctype == kind
    assert call(server, "GET", "/static/secret.py", raw=True)[0] == 404
    assert call(server, "GET", "/static/missing.js", raw=True)[0] == 404


def test_unknown_route_and_method(server):
    assert call(server, "GET", "/api/nope")[0] == 404
    status, data = call(server, "PUT", "/api/arm", {})
    assert status == 405 and "not allowed" in data["error"]


def test_health_reflects_faults(server, app):
    status, data = call(server, "GET", "/api/health")
    assert status == 200 and data["healthy"]
    call(server, "POST", "/api/hardware/led/fault", {"reason": "burnt"})
    status, data = call(server, "GET", "/api/health")
    assert status == 503 and data["devices"]["led"] == "fault"
    status, data = call(server, "DELETE", "/api/hardware/led/fault")
    assert data["state"] == "ready"
    assert call(server, "POST", "/api/hardware/siren/fault", {})[0] == 404


def test_hardware_and_selftest(server):
    status, data = call(server, "GET", "/api/hardware")
    assert set(data["devices"]) == {"ir", "pir", "led", "tamper", "cpu_temp"}
    status, data = call(server, "POST", "/api/hardware/selftest")
    assert data["passed"] and len(data["results"]) == 5


def test_tamper_endpoint(server):
    assert call(server, "POST", "/api/hardware/tamper", {"open": "yes"})[0] == 400
    status, data = call(server, "POST", "/api/hardware/tamper", {"open": True})
    assert data["open"] is True
    assert call(server, "GET", "/api/health")[0] == 503


def test_arm_disarm_and_schedule(server):
    assert call(server, "POST", "/api/disarm")[1] == {"armed": False}
    status, data = call(server, "GET", "/api/schedule")
    assert data["overridden"] and data["mode"] == "always"
    status, data = call(server, "DELETE", "/api/schedule/override")
    assert data["armed"] and not data["overridden"]
    assert call(server, "POST", "/api/arm")[1] == {"armed": True}


def test_step_validation(server):
    assert call(server, "POST", "/api/monitor/step", {"frames": 0})[0] == 400
    assert call(server, "POST", "/api/monitor/step", {"frames": "ten"})[0] == 400
    assert call(server, "POST", "/api/monitor/step", b"{not json")[0] == 400
    assert call(server, "POST", "/api/monitor/step", [1, 2])[0] == 400


def test_live_view(server):
    assert call(server, "GET", "/api/live.png")[0] == 404
    call(server, "POST", "/api/monitor/step", {"frames": 2})
    status, body, ctype, headers = call(server, "GET", "/api/live.png?boxes=1", raw=True)
    assert status == 200 and ctype == "image/png"
    assert headers["Cache-Control"] == "no-store"
    image, _ = decode_png(body)
    assert image.shape == (120, 160, 3)
    assert call(server, "GET", "/api/live.png?boxes=maybe")[0] == 400


def test_full_event_flow(server):
    event_id = record_event(server)
    status, ev = call(server, "GET", f"/api/events/{event_id}")
    assert status == 200
    assert ev["frames"] == len(ev["frame_list"]) > 10
    assert "left_to_right" in ev["summary"]["directions"]

    status, body, ctype, _ = call(server, "GET", f"/api/events/{event_id}/preview.png", raw=True)
    assert status == 200 and body.startswith(b"\x89PNG")
    status, body, _, _ = call(server, "GET", f"/api/events/{event_id}/frames/0.png", raw=True)
    assert status == 200 and body.startswith(b"\x89PNG")
    assert call(server, "GET", f"/api/events/{event_id}/frames/999.png")[0] == 404

    status, body, ctype, headers = call(server, "GET", f"/api/events/{event_id}/export.zip", raw=True)
    assert ctype == "application/zip"
    assert event_id in headers["Content-Disposition"]
    with zipfile.ZipFile(io.BytesIO(body)) as zf:
        assert f"{event_id}/event.json" in zf.namelist()

    status, ev = call(server, "POST", f"/api/events/{event_id}", {"kept": True, "note": "delivery"})
    assert ev["kept"] and ev["note"] == "delivery"
    status, data = call(server, "GET", "/api/events?kept=true")
    assert [e["id"] for e in data["events"]] == [event_id]
    assert call(server, "GET", "/api/events?kept=perhaps")[0] == 400
    assert call(server, "GET", "/api/events?since=abc")[0] == 400
    assert call(server, "GET", "/api/events?limit=0")[0] == 400

    status, data = call(server, "DELETE", f"/api/events/{event_id}")
    assert data == {"deleted": event_id}
    assert call(server, "GET", f"/api/events/{event_id}")[0] == 404


def test_event_update_validation(server):
    event_id = record_event(server)
    assert call(server, "POST", f"/api/events/{event_id}", {"colour": "red"})[0] == 400
    assert call(server, "POST", f"/api/events/{event_id}", {"kept": "yes"})[0] == 400
    assert call(server, "POST", f"/api/events/{event_id}", {"note": 5})[0] == 400
    assert call(server, "POST", "/api/events/evt-missing", {"kept": True})[0] == 404


def test_snapshots_endpoints(server):
    status, data = call(server, "POST", "/api/snapshots")
    assert status == 201
    snap = data["id"]
    status, data = call(server, "GET", "/api/snapshots")
    assert data["snapshots"][0]["id"] == snap
    status, body, ctype, _ = call(server, "GET", f"/api/snapshots/{snap}.png", raw=True)
    assert ctype == "image/png"
    assert call(server, "GET", "/api/snapshots/snap-x.png")[0] == 404


def test_log_stats_verify_purge(server):
    record_event(server)
    status, data = call(server, "GET", "/api/log?kind=event_finished")
    assert len(data["entries"]) == 1
    last = data["last_seq"]
    assert call(server, "GET", f"/api/log?since={last}")[1]["entries"] == []
    assert call(server, "GET", "/api/stats")[1]["events"] == 1
    assert call(server, "GET", "/api/verify")[1]["passed"]
    assert call(server, "POST", "/api/retention/purge")[1] == {"deleted": []}


def test_detectors_and_zones(server):
    status, data = call(server, "GET", "/api/detectors")
    assert data["active"] == "gaussian_background"
    assert {d["name"] for d in data["detectors"]} >= {"frame_diff", "running_average", "gaussian_background"}
    status, data = call(server, "GET", "/api/zones")
    assert data["zones"] == [] and data["privacy_masks"] == []


def test_sim_light(server):
    status, data = call(server, "POST", "/api/sim/light", {"level": 0.3})
    assert data["light_level"] == 0.3
    assert call(server, "POST", "/api/sim/light", {"level": 3})[0] == 400
    status, data = call(server, "POST", "/api/sim/light", {"level": None})
    assert data["light_level"] == 1.0
    assert call(server, "POST", "/api/sim/object", {"x": "left"})[0] == 400


def test_monitor_start_stop_and_step_conflict(server):
    status, data = call(server, "POST", "/api/monitor/start")
    assert data["running"]
    assert call(server, "POST", "/api/monitor/step", {"frames": 1})[0] == 409
    status, data = call(server, "POST", "/api/monitor/stop")
    assert not data["running"]


def test_body_too_large(server, app):
    big = b"x" * (app.config.web.max_body_bytes + 1)
    assert call(server, "POST", "/api/arm", big)[0] == 413


def test_store_conflict_maps_to_409(server, app):
    event_id = app.store.create_event(app.clock.now())
    status, data = call(server, "DELETE", f"/api/events/{event_id}")
    assert status == 409 and "still recording" in data["error"]
