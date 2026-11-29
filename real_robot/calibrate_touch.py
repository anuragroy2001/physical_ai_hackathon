"""Calibrate the overhead camera from touch points: the arm is the ruler.

For each point, place a wooden block, hold the open gripper around it with torque off
(jaw straddling the block, tips near the table) and run `arm`; then fold the arm back
to rest without moving the block and run `camera`. After 6-9 points spread over the pick
area, `fit` writes calibration.json directly from the pairs (no A4 sheet, no measuring).

    uv run python calibrate_touch.py new        # start a fresh set (keeps a backup)
    uv run python calibrate_touch.py arm        # gripper around the block: record its position
    uv run python calibrate_touch.py camera     # arm at rest: find the block in the overhead view
    uv run python calibrate_touch.py fit        # fit and save calibration.json
    uv run python calibrate_touch.py status

Redo it whenever the overhead camera or the arm's base moves. Then re-teach the bins
(sort_table.py --teach-bin ... and --learn-bin-offsets).
"""

import json
import math
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

POINTS = Path("touch_points.json")
CALIBRATION = Path("calibration.json")


def load() -> list[dict]:
    return json.loads(POINTS.read_text()) if POINTS.is_file() else []


def save(points: list[dict]) -> None:
    POINTS.write_text(json.dumps(points, indent=2))


async def arm(server: str | None = None) -> None:
    from hebbian_rua import StationClient

    async with StationClient(server) as station:
        state = (await station.state()).arms[0]
    tool, axis = state.tool.position, state.shoulder_pan_axis_position_meters
    actual = [tool[0] - axis[0], tool[1] - axis[1]]
    points = load()
    if points and points[-1].get("pixel") is None:
        print("The last point has no camera reading yet; replacing it.")
        points.pop()
    points.append({"actual": actual, "pixel": None, "tool_z": tool[2]})
    save(points)
    if tool[2] > 0.03:
        print(f"Warning: the jaw tips are {tool[2] * 100:.1f} cm up; hold them near the table.")
    print(f"point {len(points)}: arm says {actual[0] * 100:.1f} cm out, {actual[1] * 100:+.1f} cm left. "
          "Now fold the arm back to rest without moving the block, then run `camera`.")


async def camera(server: str | None = None, prompt: str = "wooden block") -> None:
    from gap.vision import Sam3Detector, decode
    from hebbian_rua import StationClient

    points = load()
    if not points or points[-1].get("pixel") is not None:
        print("Record the arm first (`arm`).")
        return
    async with StationClient(server) as station:
        jpeg = (await station.camera_jpeg("overhead")).jpeg
    image = decode(jpeg)
    found = Sam3Detector().detect(image, prompt, 0.6)
    if not found:
        print(f"No '{prompt}' in the overhead view.")
        return
    actual = points[-1]["actual"]
    if len(found) > 1 and CALIBRATION.is_file():
        from gap.vision import TableCalibration

        guess = TableCalibration.load(CALIBRATION)
        block = min(found, key=lambda d: math.dist(guess.to_table(d.centroid, image.size), actual))
        print(f"({len(found)} blocks seen; using the one nearest the arm's position by the old calibration)")
    elif len(found) > 1:
        print(f"{len(found)} blocks seen: leave only the calibration block in view and run `camera` again.")
        return
    else:
        block = found[0]
    points[-1]["pixel"] = list(block.centroid)
    points[-1]["image_size"] = list(image.size)
    save(points)
    print(f"point {len(points)}: block at pixel ({block.centroid[0]:.0f}, {block.centroid[1]:.0f}). "
          f"{len(points)} point(s) recorded.")


BASE = Path("calibration-before-touch.json")


def similarity(raw: np.ndarray, table: np.ndarray) -> np.ndarray:
    """3x3 matrix (scale, turn, shift) taking raw table points to measured ones."""
    zr = raw[:, 0] + 1j * raw[:, 1]
    zt = table[:, 0] + 1j * table[:, 1]
    (a, b), *_ = np.linalg.lstsq(np.column_stack([zr, np.ones(len(zr))]), zt, rcond=None)
    return np.array([[a.real, -a.imag, b.real], [a.imag, a.real, b.imag], [0, 0, 1]])


def fit() -> None:
    """With an A4 calibration (BASE) present: keep its perspective and fit only a
    scale/turn/shift on top, which needs few points and extrapolates calmly. Without
    one: a full homography from the points, which needs 6+ well-spread points."""
    from gap.vision import TableCalibration

    points = [p for p in load() if p.get("pixel") is not None]
    if len(points) < 3:
        print(f"Need at least 3 complete points; have {len(points)}.")
        return
    size = tuple(points[0]["image_size"])
    pixels = np.float64([p["pixel"] for p in points])
    table = np.float64([p["actual"] for p in points])
    candidates = []
    if BASE.is_file():
        base = TableCalibration.load(BASE)
        raw = np.array([base.to_table(tuple(px), size) for px in pixels])

        def make_similarity(keep: np.ndarray) -> np.ndarray:
            return similarity(raw[keep], table[keep]) @ base.homography

        def make_affine(keep: np.ndarray) -> np.ndarray:
            X = np.column_stack([raw[keep], np.ones(int(keep.sum()))])
            solution, *_ = np.linalg.lstsq(X, table[keep], rcond=None)
            return np.vstack([solution.T, [0, 0, 1]]) @ base.homography

        candidates.append(("A4 calibration + touch-point scale/turn/shift", make_similarity, 3))
        candidates.append(("A4 calibration + touch-point affine", make_affine, 4))

    def make_homography(keep: np.ndarray) -> np.ndarray:
        return cv2.findHomography(pixels[keep], table[keep], 0)[0]

    candidates.append(("touch points, full homography", make_homography, 5))

    def loo_errors(make) -> list[float]:
        errors = []
        for i in range(len(points)):
            keep = np.arange(len(points)) != i
            calibration = TableCalibration(make(keep), size)  # type: ignore[arg-type]
            errors.append(math.dist(calibration.to_table(tuple(pixels[i]), size), table[i]))
        return errors

    # Pick the model that best predicts points it was not fitted on.
    scored = [(np.mean(loo_errors(make)), name, make) for name, make, need in candidates if len(points) > need]
    if not scored:
        print("Not enough points for any model.")
        return
    for score, name, _ in sorted(scored):
        print(f"  {name}: leave-one-out mean {score * 100:.1f} cm")
    _, method, make = min(scored)
    everything = np.ones(len(points), bool)
    calibration = TableCalibration(make(everything), size)  # type: ignore[arg-type]
    errors = [math.dist(calibration.to_table(tuple(px), size), t) for px, t in zip(pixels, table)]
    loo = loo_errors(make)
    print(f"Method: {method}.")
    if CALIBRATION.is_file():
        shutil.copy(CALIBRATION, CALIBRATION.with_name(f"calibration-{time.strftime('%H%M%S')}.json"))
    calibration.save(CALIBRATION, method=method, points=points, fit_error_m=errors, loo_error_m=loo)
    for p, e, l in zip(points, errors, loo or [None] * len(points)):
        a = p["actual"]
        extra = f", predicted without it: {l * 100:.1f} cm" if l is not None else ""
        print(f"  {a[0] * 100:5.1f} cm out, {a[1] * 100:+5.1f} cm left: fit error {e * 100:.1f} cm{extra}")
    summary = f"mean {np.mean(errors) * 100:.1f} cm, worst {max(errors) * 100:.1f} cm"
    if loo:
        summary += f"; leave-one-out mean {np.mean(loo) * 100:.1f} cm, worst {max(loo) * 100:.1f} cm"
    print(f"Saved {CALIBRATION} from {len(points)} points: {summary}.")
    print("Now re-teach the bins: sort_table.py --teach-bin useful|rubbish, then --learn-bin-offsets.")


def main() -> None:
    import asyncio

    command = sys.argv[1] if len(sys.argv) > 1 else "status"
    if command == "new":
        if POINTS.is_file():
            backup = POINTS.with_name(f"touch_points-{time.strftime('%H%M%S')}.json")
            shutil.copy(POINTS, backup)
            print(f"Backed up the old points to {backup}.")
        save([])
        print("Started a fresh set of touch points.")
    elif command == "arm":
        asyncio.run(arm())
    elif command == "camera":
        asyncio.run(camera())
    elif command == "fit":
        fit()
    else:
        points = load()
        done = sum(p.get("pixel") is not None for p in points)
        print(f"{done} complete point(s), {len(points) - done} waiting for `camera`.")
        for p in points:
            a = p["actual"]
            print(f"  {a[0] * 100:5.1f} cm out, {a[1] * 100:+5.1f} cm left  {'camera done' if p.get('pixel') else 'needs camera'}")


if __name__ == "__main__":
    main()
