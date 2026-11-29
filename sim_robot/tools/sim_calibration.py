"""calibration.json for the team's table sorter (real_robot/sort_table.py) on the sim, without an A4 sheet.

On the real arm calibrate_a4.py maps camera pixels to table points (metres forward / left of the shoulder pan axis)
with a homography. In the sim the camera is known exactly, so this projects a grid of table points through the
camera's pinhole model and fits the same homography with the sorter's own TableCalibration. Default camera:
sim_overhead (scene/cameras/overhead.json; start the scene with --overhead).

  uv run --project ../real_robot python tools/sim_calibration.py --out runs/sim_calibration.json
  then: sort_table.py --camera sim_overhead --calibration <that file> ...
"""

import json
import math
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

SIM_ROBOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM_ROBOT.parent / "real_robot"))
sys.path.insert(0, str(SIM_ROBOT / "scene"))
from gap.vision import TableCalibration  # noqa: E402

WIDTH, HEIGHT = 640, 480  # the sim renders every camera at this size (real_robot/sim/scene.py)


def camera_axes(cam: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MuJoCo camera frame: x right, y up, looks along -z."""
    if cam.get("xyaxes"):
        x, y = np.array(cam["xyaxes"][:3], float), np.array(cam["xyaxes"][3:], float)
    else:
        z = np.subtract(cam["pos"], cam["target"]); z = z / np.linalg.norm(z)
        x = np.cross([0, 0, 1], z); x = x / np.linalg.norm(x)
        y = np.cross(z, x)
    x, y = x / np.linalg.norm(x), y / np.linalg.norm(y)
    return x, y, np.cross(x, y)


def project(cam: dict, world: np.ndarray) -> tuple[float, float] | None:
    x, y, z = camera_axes(cam)
    v = world - np.asarray(cam["pos"], float)
    xc, yc, zc = v @ x, v @ y, v @ z
    if zc >= 0:
        return None  # behind the camera
    f = (HEIGHT / 2) / math.tan(math.radians(cam["fovy"]) / 2)
    return WIDTH / 2 + f * xc / -zc, HEIGHT / 2 - f * yc / -zc


def pan_axis(station: str) -> list[float]:
    with urllib.request.urlopen(f"{station.rstrip('/')}/state", timeout=5) as reply:
        return json.load(reply)["arms"][0]["shoulder_pan_axis_position_meters"]


def main() -> None:
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    cam_file = Path(args.get("--camera-file", SIM_ROBOT / "scene" / "cameras" / "overhead.json"))
    out = Path(args.get("--out", SIM_ROBOT / "runs" / "sim_calibration.json"))
    station = args.get("--station", os.environ.get("HEBBIAN_STATION_URL", "http://127.0.0.1:8792"))
    cam = json.loads(cam_file.read_text())
    ax = pan_axis(station)
    pixels, table = [], []
    for fwd in np.linspace(0.08, 0.36, 8):
        for left in np.linspace(-0.22, 0.22, 9):
            p = project(cam, np.array([ax[0] + fwd, ax[1] + left, 0.0]))
            if p and 0 <= p[0] < WIDTH and 0 <= p[1] < HEIGHT:
                pixels.append(p)
                table.append((float(fwd), float(left)))
    cal = TableCalibration.from_points(pixels, table, (WIDTH, HEIGHT))
    out.parent.mkdir(parents=True, exist_ok=True)
    cal.save(out, camera="sim_" + cam_file.stem, pixels=[list(p) for p in pixels[:4]], table_points=table[:4],
             method=f"sim: exact projection of {cam_file.name} ({len(pixels)} table points)", arm_side="top")
    print(f"wrote {out} from {len(pixels)} points; pan axis {ax}")


if __name__ == "__main__":
    main()
