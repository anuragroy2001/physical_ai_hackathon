"""Calibrate the scene camera to the table so pixels become metres from the arm.

Mark four or more points on the table whose position you know relative to the arm's
shoulder pan axis (the vertical axis the whole arm turns about), then click them in a
camera frame. The default points are the corners of an A4 sheet laid lengthwise in
front of the arm: centred on the arm's forward axis, near edge 0.30 m from the pan
axis. Click them in this order: near-left, near-right, far-right, far-left.

    uv run python calibrate_table.py --camera overhead
    uv run python calibrate_table.py --camera overhead --points "0.25,0.15 0.25,-0.15 0.70,-0.15 0.70,0.15"

Points are "forward,left" in metres. Redo this whenever the camera or the arm moves.
The tool also writes calibration-check.jpg: a 10 cm grid drawn back onto the frame,
which should sit flat on the table with its origin on the pan axis.
"""

import asyncio
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from cyclopts import App, Parameter

from gap.vision import TableCalibration
from hebbian_rua import StationClient
from hebbian_rua.client.environment import load_environment

command_line = App(help=__doc__, version_flags=())

# An A4 sheet (210 x 297 mm), long side forward, near edge 0.30 m from the pan axis.
A4_POINTS = "0.30,0.105 0.30,-0.105 0.597,-0.105 0.597,0.105"


def parse_points(text: str) -> list[tuple[float, float]]:
    points = []
    for item in text.split():
        first, second = item.split(",")
        points.append((float(first), float(second)))
    return points


def click_points(frame: np.ndarray, table_points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Collect one click per table point. u undoes, Enter accepts, Esc aborts."""
    clicks: list[tuple[float, float]] = []
    window = "calibrate: click each point"

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < len(table_points):
            clicks.append((float(x), float(y)))

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)
    while True:
        canvas = frame.copy()
        for index, (x, y) in enumerate(clicks, start=1):
            cv2.circle(canvas, (round(x), round(y)), 6, (0, 220, 0), 2)
            cv2.putText(canvas, str(index), (round(x) + 8, round(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2)
        if len(clicks) < len(table_points):
            forward, left = table_points[len(clicks)]
            prompt = f"Click point {len(clicks) + 1}/{len(table_points)}: {forward:.3f} m forward, {left:+.3f} m left"
        else:
            prompt = "Enter to accept, u to undo"
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(canvas, prompt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
        cv2.imshow(window, canvas)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("u") and clicks:
            clicks.pop()
        elif key in (13, 10) and len(clicks) == len(table_points):
            break
        elif key == 27:
            raise SystemExit("Calibration aborted")
    cv2.destroyWindow(window)
    return clicks


def draw_check(frame: np.ndarray, calibration: TableCalibration) -> np.ndarray:
    """Draw a 10 cm table grid and the pan axis back onto the frame."""
    canvas = frame.copy()

    def pixel(forward: float, left: float) -> tuple[int, int]:
        u, v = calibration.to_pixel((forward, left))
        return round(u), round(v)

    for tenth in range(0, 10):
        forward = tenth / 10
        cv2.line(canvas, pixel(forward, -0.4), pixel(forward, 0.4), (0, 200, 255), 1)
        cv2.putText(canvas, f"{forward:.1f}", pixel(forward, -0.4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)
    for tenth in range(-4, 5):
        cv2.line(canvas, pixel(0.0, tenth / 10), pixel(0.9, tenth / 10), (0, 200, 255), 1)
    cv2.circle(canvas, pixel(0.0, 0.0), 8, (0, 0, 255), 2)
    cv2.putText(canvas, "pan axis", pixel(0.0, 0.0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return canvas


@command_line.default
async def main(
    *,
    camera: Annotated[str | None, Parameter(help="Scene camera name.")] = None,
    image: Annotated[Path | None, Parameter(help="Use this saved frame instead.")] = None,
    points: Annotated[
        str, Parameter(help='Table points as "forward,left" pairs in metres.')
    ] = A4_POINTS,
    pixels: Annotated[
        str | None, Parameter(help='Pixel positions as "u,v" pairs, to skip clicking.')
    ] = None,
    out: Annotated[Path, Parameter(help="Where to save the calibration.")] = Path("calibration.json"),
    server: Annotated[str | None, Parameter(help="Station URL.")] = None,
) -> int | None:
    load_environment()
    table_points = parse_points(points)
    if image is not None:
        frame = cv2.imread(str(image))
        if frame is None:
            command_line.error_console.print(f"Could not read {image}", markup=False)
            return 2
    elif camera is not None:
        async with StationClient(server) as station:
            jpeg = (await station.camera_jpeg(camera)).jpeg
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    else:
        command_line.error_console.print("Pass --camera or --image")
        return 2

    if pixels is not None:
        clicked = parse_points(pixels)
    else:
        print(__doc__.split("\n\n")[1])
        clicked = await asyncio.to_thread(click_points, frame, table_points)
    height, width = frame.shape[:2]
    calibration = TableCalibration.from_points(clicked, table_points, (width, height))
    calibration.save(out, camera=camera, pixels=clicked, table_points=table_points)
    check = out.with_name(out.stem + "-check.jpg")
    cv2.imwrite(str(check), draw_check(frame, calibration))
    residuals = [
        float(np.hypot(*np.subtract(calibration.to_table(pixel, (width, height)), point)))
        for pixel, point in zip(clicked, table_points, strict=True)
    ]
    print(f"Saved {out} from {len(clicked)} points (max residual {max(residuals) * 100:.1f} cm).")
    print(f"Open {check} and confirm the grid lies flat on the table with its origin on the pan axis.")
    return None


if __name__ == "__main__":
    command_line()
