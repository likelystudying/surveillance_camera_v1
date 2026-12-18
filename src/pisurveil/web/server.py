"""HTTP server built on :mod:`http.server`; no third-party web framework needed."""

from __future__ import annotations

import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from pisurveil.services.app import Application
from pisurveil.web.api import build_router, handle
from pisurveil.web.router import Request, Response, Router, parse_query

log = logging.getLogger("pisurveil.web")


def make_handler(router: Router, max_body: int) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "pisurveil/0.1"

        def log_message(self, fmt: str, *args: object) -> None:
            log.info("%s - %s", self.address_string(), fmt % args)

        def _serve(self) -> None:
            parts = urlsplit(self.path)
            length = int(self.headers.get("Content-Length") or 0)
            if length > max_body:
                self._send(Response.error(413, "request body too large"))
                return
            body = self.rfile.read(length) if length else b""
            request = Request(
                method=self.command,
                path=parts.path,
                query=parse_query(parts.query),
                headers={k.lower(): v for k, v in self.headers.items()},
                body=body,
            )
            try:
                response = handle(router, request)
            except Exception:  # noqa: BLE001 - never leak a traceback to the client
                log.exception("unhandled error for %s %s", self.command, self.path)
                response = Response.error(500, "internal server error")
            self._send(response)

        def _send(self, response: Response) -> None:
            self.send_response(response.status)
            self.send_header("Content-Type", response.content_type)
            self.send_header("Content-Length", str(len(response.body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for key, value in response.headers.items():
                self.send_header(key, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(response.body)

        do_GET = _serve
        do_POST = _serve
        do_DELETE = _serve
        do_PUT = _serve

    return Handler


class WebServer:
    """Owns the HTTP server and can run it in the foreground or a thread."""

    def __init__(self, app: Application, host: str | None = None, port: int | None = None) -> None:
        self.app = app
        cfg = app.config.web
        self.router = build_router(app)
        handler = make_handler(self.router, cfg.max_body_bytes)
        self.httpd = ThreadingHTTPServer((host or cfg.host, cfg.port if port is None else port), handler)
        self.httpd.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def address(self) -> tuple[str, int]:
        host, port = self.httpd.server_address[:2]
        return str(host), int(port)

    @property
    def url(self) -> str:
        host, port = self.address
        return f"http://{host}:{port}"

    def start_background(self) -> None:
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="pisurveil-web", daemon=True)
        self._thread.start()

    def serve_forever(self) -> None:
        log.info("serving on %s", self.url)
        self.httpd.serve_forever()

    def shutdown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        if self._thread is not None:
            self._thread.join(5)
