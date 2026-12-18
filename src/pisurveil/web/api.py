"""JSON API handlers. Each handler takes a :class:`Request` and returns a :class:`Response`."""

from __future__ import annotations

from importlib import resources
from typing import Any

from pisurveil.camera.base import CameraError
from pisurveil.camera.simulated import SimulatedCamera
from pisurveil.detection import available
from pisurveil.hardware.base import Device, HardwareError
from pisurveil.services.app import Application
from pisurveil.storage.png import encode_png
from pisurveil.storage.store import StoreError
from pisurveil.web.router import HttpError, Request, Response, Router

STATIC_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css"}
PNG = "image/png"
MAX_STEP_FRAMES = 500


def _static(name: str) -> bytes:
    try:
        return resources.files("pisurveil.web").joinpath("static", name).read_bytes()
    except (FileNotFoundError, IsADirectoryError):
        raise HttpError(404, f"no static file {name!r}") from None


def _object(req: Request) -> dict[str, Any]:
    body = req.json()
    if not isinstance(body, dict):
        raise HttpError(400, "request body must be a JSON object")
    return body


def _bool_arg(req: Request, name: str) -> bool | None:
    raw = req.arg(name)
    if raw is None:
        return None
    if raw.lower() in ("1", "true", "yes"):
        return True
    if raw.lower() in ("0", "false", "no"):
        return False
    raise HttpError(400, f"query parameter {name!r} must be true or false")


def _float_arg(req: Request, name: str) -> float | None:
    raw = req.arg(name)
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError:
        raise HttpError(400, f"query parameter {name!r} must be a number") from None


def _number(body: dict[str, Any], key: str, default: float | None = None) -> float:
    value = body.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HttpError(400, f"{key!r} must be a number")
    return float(value)


def build_router(app: Application) -> Router:
    r = Router()
    monitor = app.monitor

    # Static UI ---------------------------------------------------------------

    @r.route("GET", "/")
    def index(req: Request) -> Response:
        return Response(200, _static("index.html"), STATIC_TYPES[".html"])

    @r.route("GET", "/static/{name}")
    def static(req: Request, name: str) -> Response:
        suffix = name[name.rfind(".") :] if "." in name else ""
        if suffix not in STATIC_TYPES or ".." in name:
            raise HttpError(404, "not found")
        return Response(200, _static(name), STATIC_TYPES[suffix])

    # Status and hardware -------------------------------------------------------

    @r.route("GET", "/api/health")
    def health(req: Request) -> Response:
        data = app.health()
        return Response.json(data, 200 if data["healthy"] else 503)

    @r.route("GET", "/api/status")
    def status(req: Request) -> Response:
        return Response.json(monitor.status())

    @r.route("GET", "/api/hardware")
    def hardware(req: Request) -> Response:
        return Response.json({"devices": app.rig.describe()})

    @r.route("POST", "/api/hardware/selftest")
    def selftest(req: Request) -> Response:
        results = [res.to_dict() for res in app.rig.self_test()]
        return Response.json({"passed": all(x["passed"] for x in results), "results": results})

    @r.route("POST", "/api/hardware/{name}/fault")
    def inject_fault(req: Request, name: str) -> Response:
        body = _object(req)
        device = _device(name)
        device.inject_fault(str(body.get("reason", "simulated fault")))
        app.log.add("hardware", f"{name} fault injected", "warning")
        return Response.json(device.describe())

    @r.route("DELETE", "/api/hardware/{name}/fault")
    def clear_fault(req: Request, name: str) -> Response:
        device = _device(name)
        device.clear_fault()
        app.log.add("hardware", f"{name} fault cleared")
        return Response.json(device.describe())

    @r.route("POST", "/api/hardware/tamper")
    def tamper(req: Request) -> Response:
        body = _object(req)
        if not isinstance(body.get("open"), bool):
            raise HttpError(400, "'open' must be true or false")
        app.rig.tamper.set_open(body["open"])
        return Response.json(app.rig.tamper.describe())

    # Arming and the monitor ----------------------------------------------------

    @r.route("POST", "/api/arm")
    def arm(req: Request) -> Response:
        monitor.arm(True)
        return Response.json({"armed": monitor.armed()})

    @r.route("POST", "/api/disarm")
    def disarm(req: Request) -> Response:
        monitor.arm(False)
        return Response.json({"armed": monitor.armed()})

    @r.route("GET", "/api/schedule")
    def schedule(req: Request) -> Response:
        return Response.json(monitor.schedule.describe(app.clock.datetime()))

    @r.route("DELETE", "/api/schedule/override")
    def clear_override(req: Request) -> Response:
        monitor.schedule.clear_override()
        return Response.json(monitor.schedule.describe(app.clock.datetime()))

    @r.route("POST", "/api/monitor/start")
    def start(req: Request) -> Response:
        monitor.start()
        return Response.json(monitor.status())

    @r.route("POST", "/api/monitor/stop")
    def stop(req: Request) -> Response:
        monitor.stop()
        return Response.json(monitor.status())

    @r.route("POST", "/api/monitor/step")
    def step(req: Request) -> Response:
        """Process frames synchronously; used by tests and the demo button."""
        if monitor.running:
            raise HttpError(409, "monitor is running; stop it before stepping")
        body = _object(req)
        frames = int(_number(body, "frames", 1))
        if not 1 <= frames <= MAX_STEP_FRAMES:
            raise HttpError(400, f"'frames' must be in [1, {MAX_STEP_FRAMES}]")
        results = monitor.run_frames(frames)
        return Response.json(
            {"frames": frames, "motion_frames": sum(1 for x in results if x.motion), "status": monitor.status()}
        )

    @r.route("GET", "/api/live.png")
    def live(req: Request) -> Response:
        if monitor.latest_image is None:
            raise HttpError(404, "no frame captured yet")
        image = monitor.latest_image
        if _bool_arg(req, "boxes") and monitor.latest_result is not None:
            from pisurveil.imaging import draw_box

            image = image.copy()
            for box in monitor.latest_result.boxes():
                draw_box(image, box)
        return Response(200, encode_png(image), PNG, {"Cache-Control": "no-store"})

    @r.route("GET", "/api/detectors")
    def detectors(req: Request) -> Response:
        items = [{"name": n, "description": c.description} for n, c in sorted(available().items())]
        return Response.json({"active": app.config.detection.method, "detectors": items})

    @r.route("GET", "/api/zones")
    def zones(req: Request) -> Response:
        zs = monitor.detector.zones
        return Response.json(
            {
                "zones": [
                    {"name": z.name, "kind": z.kind, "points": [list(p) for p in z.points], "sensitivity": z.sensitivity}
                    for z in app.config.zones
                ],
                "active_pixels": zs.active_pixels if zs else None,
                "privacy_masks": [m.name for m in app.config.privacy_masks],
            }
        )

    # Events ------------------------------------------------------------------

    @r.route("GET", "/api/events")
    def events(req: Request) -> Response:
        items = app.store.list_events(
            limit=req.int_arg("limit", 50, 1, 500),
            offset=req.int_arg("offset", 0, 0, 10**9),
            since=_float_arg(req, "since"),
            until=_float_arg(req, "until"),
            zone=req.arg("zone"),
            kept=_bool_arg(req, "kept"),
            reviewed=_bool_arg(req, "reviewed"),
        )
        return Response.json({"events": [e.to_dict() for e in items], "total": app.store.count_events()})

    @r.route("GET", "/api/events/{event_id}")
    def event(req: Request, event_id: str) -> Response:
        record = app.store.get_event(event_id).to_dict()
        record["frame_list"] = [
            {k: f[k] for k in ("idx", "timestamp", "score", "size_bytes")} for f in app.store.frames(event_id)
        ]
        return Response.json(record)

    @r.route("GET", "/api/events/{event_id}/preview.png")
    def preview(req: Request, event_id: str) -> Response:
        return Response(200, app.store.preview_bytes(event_id), PNG)

    @r.route("GET", "/api/events/{event_id}/frames/{idx}.png")
    def frame(req: Request, event_id: str, idx: str) -> Response:
        if not idx.isdigit():
            raise HttpError(400, "frame index must be a non-negative integer")
        return Response(200, app.store.frame_bytes(event_id, int(idx)), PNG)

    @r.route("GET", "/api/events/{event_id}/export.zip")
    def export(req: Request, event_id: str) -> Response:
        blob = app.store.export_event(event_id)
        headers = {"Content-Disposition": f'attachment; filename="{event_id}.zip"'}
        return Response(200, blob, "application/zip", headers)

    @r.route("POST", "/api/events/{event_id}")
    def update_event(req: Request, event_id: str) -> Response:
        body = _object(req)
        unknown = set(body) - {"kept", "reviewed", "note"}
        if unknown:
            raise HttpError(400, f"unknown field(s): {', '.join(sorted(unknown))}")
        for key in ("kept", "reviewed"):
            if key in body and not isinstance(body[key], bool):
                raise HttpError(400, f"{key!r} must be true or false")
        if "note" in body and not isinstance(body["note"], str):
            raise HttpError(400, "'note' must be a string")
        record = app.store.set_flags(event_id, body.get("kept"), body.get("reviewed"), body.get("note"))
        return Response.json(record.to_dict())

    @r.route("DELETE", "/api/events/{event_id}")
    def delete_event(req: Request, event_id: str) -> Response:
        app.store.delete_event(event_id)
        app.log.add("event_deleted", f"event {event_id} deleted", event_id=event_id)
        return Response.json({"deleted": event_id})

    # Snapshots, log, maintenance ----------------------------------------------

    @r.route("POST", "/api/snapshots")
    def take_snapshot(req: Request) -> Response:
        snap_id = monitor.snapshot("manual")
        return Response.json({"id": snap_id}, 201)

    @r.route("GET", "/api/snapshots")
    def snapshots(req: Request) -> Response:
        return Response.json({"snapshots": app.store.list_snapshots(req.int_arg("limit", 50, 1, 500))})

    @r.route("GET", "/api/snapshots/{snap_id}.png")
    def snapshot_png(req: Request, snap_id: str) -> Response:
        return Response(200, app.store.snapshot_bytes(snap_id), PNG)

    @r.route("GET", "/api/log")
    def log(req: Request) -> Response:
        since = req.int_arg("since", 0, 0, 10**12)
        entries = app.log.entries(since, kind=req.arg("kind"), level=req.arg("level"))
        return Response.json({"entries": [e.to_dict() for e in entries], "last_seq": app.log.last_seq})

    @r.route("GET", "/api/stats")
    def stats(req: Request) -> Response:
        return Response.json(app.store.stats())

    @r.route("GET", "/api/verify")
    def verify(req: Request) -> Response:
        return Response.json(app.store.verify())

    @r.route("POST", "/api/retention/purge")
    def purge(req: Request) -> Response:
        return Response.json({"deleted": app.apply_retention()})

    # Simulator controls --------------------------------------------------------

    @r.route("POST", "/api/sim/object")
    def sim_object(req: Request) -> Response:
        cam = _sim()
        body = _object(req)
        obj = cam.add_object(
            _number(body, "x"),
            _number(body, "y"),
            _number(body, "vx", 0.0),
            _number(body, "vy", 0.0),
            (_number(body, "width", 12.0), _number(body, "height", 20.0)),
        )
        return Response.json({"box": list(obj.box())}, 201)

    @r.route("POST", "/api/sim/light")
    def sim_light(req: Request) -> Response:
        cam = _sim()
        body = _object(req)
        if body.get("level") is None:
            cam.light_override = None
        else:
            level = _number(body, "level")
            if not 0.0 <= level <= 1.0:
                raise HttpError(400, "'level' must be in [0, 1]")
            cam.light_override = level
        return Response.json({"light_level": cam.light_level()})

    # Helpers -----------------------------------------------------------------

    def _device(name: str) -> Device:
        try:
            return app.rig.get(name)
        except HardwareError as exc:
            raise HttpError(404, str(exc)) from exc

    def _sim() -> SimulatedCamera:
        if not isinstance(app.camera, SimulatedCamera):
            raise HttpError(409, "simulator controls need backend = 'simulated'")
        return app.camera

    return r


def handle(router: Router, request: Request) -> Response:
    """Dispatch and map domain errors to HTTP status codes."""
    try:
        return router.dispatch(request)
    except HttpError as exc:
        return Response.error(exc.status, exc.message)
    except StoreError as exc:
        message = str(exc)
        status = 404 if ("unknown" in message or "has no" in message) else 409
        return Response.error(status, message)
    except HardwareError as exc:
        return Response.error(409, str(exc))
    except CameraError as exc:
        return Response.error(503, str(exc))
