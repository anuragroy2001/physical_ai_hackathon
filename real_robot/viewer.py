"""Read-only browser viewer for a RUA station: arm pose, joint traces and camera streams.

The station sends no CORS headers, so a page cannot read it directly. This serves the
page and forwards three station GET routes from the same origin. It forwards nothing
that can move the arm.
"""

import http.client
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Annotated
from urllib.parse import quote, unquote, urlsplit

from cyclopts import App, Parameter

from hebbian_rua.client.environment import load_environment

command_line = App(
    help="Serve a live view of the station's arms and cameras on localhost.",
    version_flags=(),
)

DEFAULT_STATION = "http://127.0.0.1:8792"
PAGE = Path(__file__).with_name("viewer.html")
STATION_TIMEOUT_SECONDS = 5.0
CAMERA_NAME = re.compile(r"[A-Za-z0-9_.-]+")
# Response headers worth passing on. The capture time lets the page show frame age.
FORWARDED_HEADERS = ("content-type", "x-captured-at-unix-ns")


class Viewer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], station: str) -> None:
        parts = urlsplit(station)
        if parts.scheme != "http" or not parts.hostname:
            raise ValueError(f"Station URL must look like http://host:port, got {station!r}")
        self.station = station
        self.station_host = parts.hostname
        self.station_port = parts.port or 80
        self.connections = threading.local()
        super().__init__(address, Handler)

    def fetch(self, path: str) -> tuple[int, list[tuple[str, str]], bytes]:
        """GET a station path over this thread's kept-alive connection."""
        for attempt in range(2):
            connection = getattr(self.connections, "station", None)
            if connection is None:
                connection = http.client.HTTPConnection(
                    self.station_host, self.station_port, timeout=STATION_TIMEOUT_SECONDS
                )
                self.connections.station = connection
            try:
                connection.request("GET", path)
                response = connection.getresponse()
                body = response.read()
            except (OSError, http.client.HTTPException):
                connection.close()
                self.connections.station = None
                # WHY: the station closes idle connections, so the first failure on a
                # reused connection is usually stale keep-alive. Retry once on a new one.
                if attempt == 1:
                    raise
                continue
            headers = [
                (name, value)
                for name in FORWARDED_HEADERS
                if (value := response.getheader(name)) is not None
            ]
            return response.status, headers, body
        raise AssertionError("unreachable")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive: the page polls many times a second
    server: Viewer

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            # Read on every request so edits to the page show up on refresh.
            self.reply(200, [("content-type", "text/html; charset=utf-8")], PAGE.read_bytes())
        elif path == "/api/info":
            self.reply_json(200, {"station": self.server.station})
        elif path == "/api/state":
            self.forward("/state")
        elif path == "/api/cameras":
            self.forward("/cameras")
        elif path.startswith("/api/cameras/"):
            name = unquote(path.removeprefix("/api/cameras/"))
            if CAMERA_NAME.fullmatch(name):
                self.forward(f"/cameras/{quote(name)}")
            else:
                self.reply_json(400, {"error": "Invalid camera name"})
        else:
            self.reply_json(404, {"error": "Not found"})

    def forward(self, station_path: str) -> None:
        try:
            status, headers, body = self.server.fetch(station_path)
        except (OSError, http.client.HTTPException) as error:
            self.reply_json(502, {"error": f"Station unreachable: {error}"})
            return
        self.reply(status, headers, body)

    def reply_json(self, status: int, payload: dict[str, str]) -> None:
        self.reply(status, [("content-type", "application/json")], json.dumps(payload).encode())

    def reply(self, status: int, headers: list[tuple[str, str]], body: bytes) -> None:
        try:
            self.send_response(status)
            for name, value in headers:
                self.send_header(name, value)
            self.send_header("content-length", str(len(body)))
            self.send_header("cache-control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True  # the browser dropped a request it no longer needs

    def log_message(self, format: str, *args: object) -> None:
        pass  # polling would print dozens of lines a second


@command_line.default
def main(
    *,
    station: Annotated[
        str | None,
        Parameter(help=f"Station URL. Defaults to HEBBIAN_STATION_URL, then {DEFAULT_STATION}."),
    ] = None,
    host: Annotated[
        str, Parameter(help="Address to listen on. 0.0.0.0 lets teammates on the network watch.")
    ] = "127.0.0.1",
    port: Annotated[int, Parameter(help="Port to listen on.")] = 8790,
) -> None:
    load_environment()
    station = (station or os.environ.get("HEBBIAN_STATION_URL") or DEFAULT_STATION).rstrip("/")
    try:
        viewer = Viewer((host, port), station)
    except OSError as error:
        # Usually the port is taken because a viewer is already running.
        raise SystemExit(f"Cannot listen on {host}:{port}: {error.strerror}. Try another --port.")
    print(f"Viewer:  http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}", flush=True)
    print(f"Station: {station}", flush=True)
    try:
        viewer.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        viewer.server_close()


if __name__ == "__main__":
    command_line()
