"""Command-line interface: ``pisurveil <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

from pisurveil import __version__
from pisurveil.clock import Clock, ManualClock
from pisurveil.config import SUPPORTED_DETECTORS, ConfigError, load
from pisurveil.storage.store import EventStore, StoreError, dumps


def _print(data: Any) -> None:
    print(json.dumps(json.loads(dumps(data)), indent=2))


def _store(args: argparse.Namespace) -> EventStore:
    config = load(args.config)
    return EventStore(args.data or config.storage.root)


def _app(args: argparse.Namespace, simulated_time: bool = False):  # type: ignore[no-untyped-def]
    from pisurveil.services.app import Application

    config = load(args.config)
    clock: Clock = ManualClock() if simulated_time else Clock()
    return Application(config, clock=clock, data_root=args.data)


def cmd_serve(args: argparse.Namespace) -> int:
    from pisurveil.web.server import WebServer

    app = _app(args)
    server = WebServer(app, host=args.host, port=args.port)
    if not args.no_monitor:
        app.monitor.start()
    print(f"serving on {server.url} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        app.close()
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Run the monitor headless for a number of frames in simulated time."""
    app = _app(args, simulated_time=True)
    try:
        if args.arm or args.demo:
            app.monitor.arm(True)
        if args.demo:
            cam = app.camera
            width, height = app.config.camera.width, app.config.camera.height
            app.monitor.run_frames(app.config.detection.warmup_frames + 5)
            cam.add_object(0.0, height * 0.6, max(width / 40.0, 2.0), 0.0)  # type: ignore[attr-defined]
        app.monitor.run_frames(args.frames)
        app.monitor.recorder.flush(app.clock.now())
        events = app.store.list_events(limit=args.frames)
        _print(
            {
                "frames": app.monitor.frames_processed,
                "events": [
                    {k: e.to_dict()[k] for k in ("id", "started_iso", "frames", "zones", "peak_score")}
                    for e in events
                ],
            }
        )
    finally:
        app.close()
    return 0


def cmd_events(args: argparse.Namespace) -> int:
    store = _store(args)
    try:
        items = store.list_events(limit=args.limit, zone=args.zone, kept=True if args.kept else None)
        for e in items:
            flags = ("K" if e.kept else "-") + ("R" if e.reviewed else "-")
            zones = ",".join(e.zones) or "-"
            print(f"{e.id}  {flags}  {e.frames:4d} frames  {e.duration:7.1f} s  zones={zones}")
        print(f"{len(items)} event(s)")
    finally:
        store.close()
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    store = _store(args)
    try:
        record = store.get_event(args.event_id).to_dict()
        record["frame_count"] = len(store.frames(args.event_id))
        _print(record)
    finally:
        store.close()
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    store = _store(args)
    try:
        blob = store.export_event(args.event_id)
    finally:
        store.close()
    out = Path(args.output or f"{args.event_id}.zip")
    out.write_bytes(blob)
    print(f"wrote {out} ({len(blob)} bytes)")
    return 0


def cmd_delete(args: argparse.Namespace) -> int:
    store = _store(args)
    try:
        store.delete_event(args.event_id)
    finally:
        store.close()
    print(f"deleted {args.event_id}")
    return 0


def cmd_purge(args: argparse.Namespace) -> int:
    app = _app(args)
    try:
        deleted = app.apply_retention()
    finally:
        app.close()
    print(f"purged {len(deleted)} event(s)")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    store = _store(args)
    try:
        report = store.verify()
    finally:
        store.close()
    _print(report)
    return 0 if report["passed"] else 1


def cmd_selftest(args: argparse.Namespace) -> int:
    app = _app(args, simulated_time=True)
    try:
        results = [r.to_dict() for r in app.rig.self_test()]
    finally:
        app.close()
    _print(results)
    return 0 if all(r["passed"] for r in results) else 1


def cmd_benchmark(args: argparse.Namespace) -> int:
    from pisurveil.benchmark import compare

    config = load(args.config)
    methods = args.method or list(SUPPORTED_DETECTORS)
    results = compare(config, methods, frames=args.frames)
    print(f"{'detector':22s} {'hit rate':>9s} {'false alarm':>12s} {'box IoU':>8s}")
    for r in results:
        print(f"{r.detector:22s} {r.hit_rate:9.3f} {r.false_alarm_rate:12.3f} {r.box_overlap:8.3f}")
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    _print(load(args.config).to_dict())
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pisurveil", description="Raspberry Pi surveillance camera")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("-c", "--config", help="TOML configuration file")
    p.add_argument("--data", help="storage directory (overrides the config)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("serve", help="run the monitor and the web UI")
    s.add_argument("--host")
    s.add_argument("--port", type=int)
    s.add_argument("--no-monitor", action="store_true", help="start with the monitor stopped")
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("run", help="process frames headless in simulated time")
    s.add_argument("-n", "--frames", type=int, default=100)
    s.add_argument("--demo", action="store_true", help="arm and send one object across the view")
    s.add_argument("--arm", action="store_true", help="arm regardless of the schedule")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("events", help="list recorded events")
    s.add_argument("--limit", type=int, default=50)
    s.add_argument("--zone")
    s.add_argument("--kept", action="store_true")
    s.set_defaults(func=cmd_events)

    for name, func, helptext in (
        ("show", cmd_show, "print one event"),
        ("delete", cmd_delete, "delete one event"),
    ):
        s = sub.add_parser(name, help=helptext)
        s.add_argument("event_id")
        s.set_defaults(func=func)

    s = sub.add_parser("export", help="write one event as a zip archive")
    s.add_argument("event_id")
    s.add_argument("-o", "--output")
    s.set_defaults(func=cmd_export)

    sub.add_parser("purge", help="apply the retention policy").set_defaults(func=cmd_purge)
    sub.add_parser("verify", help="check stored files against their hashes").set_defaults(func=cmd_verify)
    sub.add_parser("selftest", help="self-test the peripherals").set_defaults(func=cmd_selftest)
    sub.add_parser("config", help="print the effective configuration").set_defaults(func=cmd_config)

    s = sub.add_parser("benchmark", help="compare detectors on a scripted scene")
    s.add_argument("-m", "--method", action="append", choices=SUPPORTED_DETECTORS)
    s.add_argument("-n", "--frames", type=int, default=200)
    s.set_defaults(func=cmd_benchmark)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    try:
        return int(args.func(args))
    except (ConfigError, StoreError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
