"""Calibrate the overhead camera to the table from an A4 sheet, found automatically.

Lay an A4 sheet (210 x 297 mm) flat in front of the arm, long side pointing forward
(away from the base), centred on the arm's forward line (shoulder pan at 0). Measure from
the pan axis (the vertical axis the whole arm turns about, in the middle of the round
base) to the sheet's near edge. Then:

    uv run python calibrate_a4.py --near-cm 15
    uv run python calibrate_a4.py --near-cm 15 --arm-side right --image frame.jpg

The script finds the sheet's four corners in the overhead frame, works out which is
near-left, near-right, far-right and far-left from which side of the image the arm is
on, and saves calibration.json for sort_table.py and throw_gap.py. It also writes
calibration-check.jpg: a 10 cm table grid drawn back onto the frame. If the corners are
not found, pass them yourself as --pixels "u,v u,v u,v u,v" (near-left, near-right,
far-right, far-left), reading them from the saved frame.

"Left" is the arm's left, looking out from the base. Remove the sheet after calibrating,
and redo this whenever the camera or the arm base moves.
"""

import math
from pathlib import Path
from typing import Annotated, Literal

import cv2
import numpy as np
from cyclopts import App, Parameter

from gap.vision import TableCalibration
from hebbian_rua import StationClient
from hebbian_rua.client.environment import load_environment

command_line = App(help=__doc__, version_flags=())

A4_LONG = 0.297
A4_SHORT = 0.210

# Forward direction in the image (pixel x right, y down) for each side the arm is on.
FORWARD = {"right": (-1.0, 0.0), "left": (1.0, 0.0), "bottom": (0.0, -1.0), "top": (0.0, 1.0)}
ArmSide = Literal["right", "left", "bottom", "top"]


def sheet_table_points(
    near: float, left_offset: float, landscape: bool, long: float = A4_LONG, short: float = A4_SHORT
) -> list[tuple[float, float]]:
    """Near-left, near-right, far-right, far-left as (forward, left) in metres."""
    depth, width = (short, long) if landscape else (long, short)
    half = width / 2
    return [
        (near, left_offset + half),
        (near, left_offset - half),
        (near + depth, left_offset - half),
        (near + depth, left_offset + half),
    ]


def quadrilateral(contour: np.ndarray) -> np.ndarray | None:
    """Four convex corners approximating the contour's hull, or None."""
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    for epsilon in (0.02, 0.03, 0.04, 0.06):
        approx = cv2.approxPolyDP(hull, epsilon * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx
    return None


def find_sheet(frame: np.ndarray) -> np.ndarray | None:
    """The four corners of the largest bright, paper-shaped quadrilateral, or None."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Paper: bright and nearly colourless. Otsu on brightness adapts to the lighting.
    value = hsv[:, :, 2]
    _, bright = cv2.threshold(value, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    pale = (hsv[:, :, 1] < 40).astype(np.uint8) * 255
    mask = cv2.bitwise_and(bright, pale)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    # A wide opening cuts thin bridges to other pale things (a bowl rim, a tissue).
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((25, 25), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_area = frame.shape[0] * frame.shape[1]
    best, best_area = None, 0.0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 0.01 * image_area:
            continue
        approx = quadrilateral(contour)
        if approx is None:
            continue
        # The quadrilateral must be mostly paper: a bump of another object would not be.
        if area < 0.85 * cv2.contourArea(approx):
            continue
        sides = [np.linalg.norm(approx[i][0] - approx[(i + 1) % 4][0]) for i in range(4)]
        long_side = (sides[0] + sides[2]) / 2
        short_side = (sides[1] + sides[3]) / 2
        ratio = max(long_side, short_side) / max(1.0, min(long_side, short_side))
        if not 1.05 < ratio < 2.2:  # A4 is 1.414, a notebook page up to ~1.6; allow for perspective
            continue
        if area > best_area:
            best, best_area = approx.reshape(4, 2).astype(np.float64), area
    if best is None:
        return None
    # Refine to sub-pixel corners on the grey image.
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners = best.astype(np.float32).reshape(-1, 1, 2)
    cv2.cornerSubPix(
        grey, corners, (5, 5), (-1, -1),
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01),
    )
    return corners.reshape(4, 2).astype(np.float64)


def order_corners(corners: np.ndarray, arm_side: ArmSide) -> list[tuple[float, float]]:
    """Near-left, near-right, far-right, far-left in the arm's terms.

    Seen from above with the image not mirrored, the arm's left is the forward
    direction turned a quarter turn: (fx, fy) -> (fy, -fx) in pixel coordinates.
    """
    fx, fy = FORWARD[arm_side]
    lx, ly = fy, -fx
    forwardness = corners @ np.array([fx, fy])
    leftness = corners @ np.array([lx, ly])
    by_forward = np.argsort(forwardness)
    near, far = by_forward[:2], by_forward[2:]
    near_left, near_right = sorted(near, key=lambda i: -leftness[i])
    far_left, far_right = sorted(far, key=lambda i: -leftness[i])
    return [tuple(corners[i]) for i in (near_left, near_right, far_right, far_left)]


def parse_pairs(text: str) -> list[tuple[float, float]]:
    return [tuple(float(v) for v in pair.split(",")) for pair in text.split()]  # type: ignore[misc]


def draw_check(
    frame: np.ndarray,
    calibration: TableCalibration,
    corners: list[tuple[float, float]],
) -> np.ndarray:
    out = frame.copy()
    for forward in np.arange(0.0, 0.61, 0.10):
        for left in np.arange(-0.30, 0.31, 0.10):
            for a, b in (((forward, left), (forward + 0.1, left)), ((forward, left), (forward, left + 0.1))):
                pa = tuple(int(v) for v in calibration.to_pixel(a))
                pb = tuple(int(v) for v in calibration.to_pixel(b))
                cv2.line(out, pa, pb, (0, 255, 255), 1)
    origin = tuple(int(v) for v in calibration.to_pixel((0.0, 0.0)))
    cv2.drawMarker(out, origin, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 36, 3)
    cv2.putText(out, "pan axis", (origin[0] + 10, origin[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    ahead = tuple(int(v) for v in calibration.to_pixel((0.15, 0.0)))
    left = tuple(int(v) for v in calibration.to_pixel((0.0, 0.15)))
    cv2.arrowedLine(out, origin, ahead, (0, 0, 255), 3, tipLength=0.2)
    cv2.putText(out, "forward", ahead, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.arrowedLine(out, origin, left, (255, 0, 0), 3, tipLength=0.2)
    cv2.putText(out, "arm's left", left, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    for name, corner in zip(("NL", "NR", "FR", "FL"), corners, strict=True):
        point = tuple(int(v) for v in corner)
        cv2.circle(out, point, 9, (0, 255, 0), 3)
        cv2.putText(out, name, (point[0] + 10, point[1] + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    return out


@command_line.default
async def main(
    *,
    near_cm: Annotated[
        float, Parameter(help="Pan axis to the sheet's near edge, in cm (measure it).")
    ],
    left_cm: Annotated[
        float, Parameter(help="Sheet centre's offset to the arm's left, in cm (0 = centred).")
    ] = 0.0,
    landscape: Annotated[
        bool, Parameter(help="Long side across instead of pointing forward.", negative=False)
    ] = False,
    long_cm: Annotated[float, Parameter(help="Sheet's long side, cm (A4: 29.7).")] = 29.7,
    short_cm: Annotated[float, Parameter(help="Sheet's short side, cm (A4: 21.0).")] = 21.0,
    arm_side: Annotated[
        ArmSide, Parameter(help="Which edge of the overhead image the arm's base is on.")
    ] = "right",
    camera: Annotated[str, Parameter(help="Overhead camera name on the station.")] = "overhead",
    image: Annotated[Path | None, Parameter(help="Use this saved frame instead of the camera.")] = None,
    pixels: Annotated[
        str | None, Parameter(help='Corners yourself: "u,v" x4, near-left, near-right, far-right, far-left.')
    ] = None,
    out: Annotated[Path, Parameter(help="Where to save the calibration.")] = Path("calibration.json"),
    server: Annotated[str | None, Parameter(help="Station URL.")] = None,
) -> int | None:
    load_environment()
    if image is not None:
        frame = cv2.imread(str(image))
        if frame is None:
            command_line.error_console.print(f"Could not read {image}", markup=False)
            return 2
    else:
        async with StationClient(server) as station:
            jpeg = (await station.camera_jpeg(camera)).jpeg
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        cv2.imwrite(str(out.with_name(out.stem + "-frame.jpg")), frame)

    if pixels is not None:
        corners = parse_pairs(pixels)
        how = "given"
    else:
        found = find_sheet(frame)
        if found is None:
            command_line.error_console.print(
                "No A4 sheet found. Check it is fully in view, flat and well lit, or pass "
                f"--pixels from {out.stem}-frame.jpg.",
                markup=False,
            )
            return 1
        corners = order_corners(found, arm_side)
        how = "found automatically"

    table_points = sheet_table_points(
        near_cm / 100, left_cm / 100, landscape, long_cm / 100, short_cm / 100
    )
    height, width = frame.shape[:2]
    calibration = TableCalibration.from_points(corners, table_points, (width, height))
    calibration.save(
        out, camera=camera, pixels=corners, table_points=table_points,
        method=f"A4 sheet, corners {how}", arm_side=arm_side,
    )
    check = out.with_name(out.stem + "-check.jpg")
    cv2.imwrite(str(check), draw_check(frame, calibration, corners))

    # How far the sheet's corners are from a true 210 x 297 mm rectangle in the image's
    # own perspective, as a sanity check on the corner detection.
    sides_px = [math.dist(corners[i], corners[(i + 1) % 4]) for i in range(4)]
    print(f"Corners {how} (NL, NR, FR, FL): " + ", ".join(f"({u:.0f},{v:.0f})" for u, v in corners))
    print(f"Sheet sides in pixels: {', '.join(f'{s:.0f}' for s in sides_px)}")
    origin = calibration.to_pixel((0.0, 0.0))
    print(f"Pan axis appears at pixel ({origin[0]:.0f}, {origin[1]:.0f}).")
    print(
        f"Saved {out}. Open {check}: the red pan-axis cross should sit in the middle of the "
        "arm's base, the red arrow should point where the arm faces at pan 0, the blue "
        "arrow to the arm's left, and the yellow 10 cm grid should lie flat on the table."
    )
    return None


if __name__ == "__main__":
    command_line()
