"""Live browser preview of a local camera, no RUA station needed (for positioning cameras).

  uv run python scripts/camera_preview.py            # OpenCV camera 0, http://127.0.0.1:8765
  uv run python scripts/camera_preview.py --camera 1 --grid
  uv run python scripts/camera_preview.py --station overhead --station wrist --grid   # via a running RUA station

OpenCV camera numbers can differ from `rua camera-devices`; try 0, 1, 2.
--grid overlays thirds and a centre cross to help aim an overhead camera straight down.
"""

import argparse
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import urllib.request

import cv2
import numpy as np

PAGE = b"""<!doctype html><meta charset=utf-8><title>Camera preview</title>
<style>body{margin:0;background:#111;color:#ddd;font:14px system-ui;text-align:center}
img{max-width:100vw;max-height:92vh}</style>
<p>Camera preview: aim straight down, fit the arm base, bowls and landing area.</p>
{images}"""


class Camera:
    def __init__(self, index: int, grid: bool) -> None:
        self.capture = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if not self.capture.isOpened():
            raise SystemExit(f"Could not open OpenCV camera {index}")
        self.grid = grid
        self.jpeg = b""
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while True:
            ok, frame = self.capture.read()
            if not ok:
                time.sleep(0.1)
                continue
            self._publish(frame)

    def _publish(self, frame) -> None:
        if self.grid:
            h, w = frame.shape[:2]
            for i in (1, 2):
                cv2.line(frame, (w * i // 3, 0), (w * i // 3, h), (0, 255, 255), 1)
                cv2.line(frame, (0, h * i // 3), (w, h * i // 3), (0, 255, 255), 1)
            cv2.drawMarker(frame, (w // 2, h // 2), (0, 0, 255), cv2.MARKER_CROSS, 40, 2)
        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self.lock:
                self.jpeg = buffer.tobytes()


class StationCamera(Camera):
    """Polls a running RUA station's JPEG snapshot endpoint instead of opening the device."""

    def __init__(self, name: str, grid: bool, station: str) -> None:
        self.url = f"{station}/cameras/{name}"
        self.grid = grid
        self.jpeg = b""
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while True:
            try:
                data = urllib.request.urlopen(self.url, timeout=3).read()
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            except Exception:
                time.sleep(0.5)
                continue
            self._publish(frame)
            time.sleep(1 / 10)


def handler_for(cameras: "list[Camera]") -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def do_GET(self) -> None:
            if self.path.startswith("/stream"):
                camera = cameras[int(self.path.removeprefix("/stream") or 0)]
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with camera.lock:
                            jpeg = camera.jpeg
                        if jpeg:
                            self.wfile.write(
                                b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                            )
                        time.sleep(1 / 15)
                except (BrokenPipeError, ConnectionResetError):
                    return
            else:
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                images = "".join(
                    f'<img src=/stream{i} style="max-width:{100 // len(cameras)}vw">'
                    for i in range(len(cameras))
                )
                self.wfile.write(PAGE.replace(b"{images}", images.encode()))

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--grid", action="store_true", help="overlay an aiming grid")
    parser.add_argument(
        "--station-camera", "--station", dest="station_cameras", action="append", default=[],
        help="station camera name to show (repeatable); reads from --station-url",
    )
    parser.add_argument("--station-url", default="http://127.0.0.1:8792")
    args = parser.parse_args()
    if args.station_cameras:
        cameras: list[Camera] = [
            StationCamera(name, args.grid, args.station_url) for name in args.station_cameras
        ]
        what = "station cameras " + ", ".join(args.station_cameras)
    else:
        cameras = [Camera(args.camera, args.grid)]
        what = f"camera {args.camera}"
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(cameras))
    print(f"Preview of {what}: http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
