"""Project a SAM 3D reconstruction back onto the camera frame it came from.

Used by ball_depth_viewer.py for its SAM 3D panel. Also runs standalone to render a result to PNG:
    uv run sam3d_overlay.py outputs/sam3d/ball_<ts> snapshots/ball_<ts> out.png

Pose convention (checked against SAM3 masks): object points p from gaussians.ply map to the camera as
    p_cam = (scale * p) @ R + t        R from the wxyz quaternion, PyTorch3D camera axes (x left, y up, z forward)
then OpenCV pixels u = fx * (-x / z) + cx, v = fy * (-y / z) + cy.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SH_C0 = 0.28209479177387814  # degree-0 spherical harmonic, converts f_dc to RGB


@dataclass
class Sam3dOverlay:
    image: np.ndarray  # BGR, same size as the snapshot
    iou: float  # projected silhouette vs SAM3 mask
    size_mm: tuple[float, float, float]  # object extent along its own axes
    position_mm: tuple[float, float, float]  # SAM 3D translation, OpenCV camera axes
    measured_mm: tuple[float, float, float] | None  # depth-measured position from the same snapshot
    elapsed_s: float


def quat_to_matrix(q) -> np.ndarray:
    w, x, y, z = (float(c) for c in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def load_gaussians(path: Path, min_opacity: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """xyz (N,3) and RGB 0..1 (N,3) from a 3DGS PLY (x y z nx ny nz f_dc_0..2 opacity scale_0..2 rot_0..3)."""
    raw = path.read_bytes()
    start = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:start].decode("ascii", "replace")
    props = [line.split()[-1] for line in header.splitlines() if line.startswith("property")]
    g = np.frombuffer(raw[start:], np.float32).reshape(-1, len(props))
    col = {name: i for i, name in enumerate(props)}
    opacity = 1 / (1 + np.exp(-g[:, col["opacity"]]))
    keep = opacity > min_opacity
    xyz = g[keep][:, [col["x"], col["y"], col["z"]]]
    rgb = np.clip(0.5 + SH_C0 * g[keep][:, [col["f_dc_0"], col["f_dc_1"], col["f_dc_2"]]], 0, 1)
    return xyz.astype(np.float64), rgb


def render(out_dir: Path, snapshot_stem: Path) -> Sam3dOverlay:
    pose = json.loads((out_dir / "pose.json").read_text())
    intr = json.loads(Path(f"{snapshot_stem}_intrinsics.json").read_text())
    frame = cv2.imread(f"{snapshot_stem}_color.png")
    mask = cv2.imread(f"{snapshot_stem}_mask.png", cv2.IMREAD_GRAYSCALE) > 127
    h, w = frame.shape[:2]

    xyz, rgb = load_gaussians(out_dir / "gaussians.ply")
    R = quat_to_matrix(pose["rotation_quat_wxyz_pytorch3d"])
    t = np.asarray(pose["translation_m_pytorch3d"], dtype=np.float64)
    s = float(pose["scale_m"][0])
    p = (xyz * s) @ R + t
    x, y, z = -p[:, 0], -p[:, 1], p[:, 2]  # PyTorch3D -> OpenCV camera axes
    front = z > 1e-3
    u = (x[front] / z[front] * intr["fx"] + intr["cx"]).round().astype(int)
    v = (y[front] / z[front] * intr["fy"] + intr["cy"]).round().astype(int)
    zf, colors = z[front], (rgb[front][:, ::-1] * 255).astype(np.uint8)  # RGB -> BGR
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, zf, colors = u[inside], v[inside], zf[inside], colors[inside]

    # Painter's algorithm: far splats first so near ones win.
    order = np.argsort(-zf)
    splat = np.zeros_like(frame)
    hit = np.zeros((h, w), np.uint8)
    splat[v[order], u[order]] = colors[order]
    hit[v[order], u[order]] = 1
    kernel = np.ones((5, 5), np.uint8)
    hit_closed = cv2.morphologyEx(hit, cv2.MORPH_CLOSE, kernel)
    splat = cv2.dilate(splat, np.ones((3, 3), np.uint8))
    silhouette = hit_closed.astype(bool)

    panel = (frame * 0.35).astype(np.uint8)
    panel[silhouette] = splat[silhouette]
    for m, color in ((mask, (0, 255, 0)), (silhouette, (255, 255, 0))):
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(panel, contours, -1, color, 2)

    iou = float((silhouette & mask).sum() / max((silhouette | mask).sum(), 1))
    extent = (xyz.max(0) - xyz.min(0)) * s * 1000
    measured = pose.get("depth_measured") or {}
    return Sam3dOverlay(
        image=panel,
        iou=iou,
        size_mm=tuple(float(c) for c in extent),
        position_mm=tuple(float(c) for c in pose["translation_mm_opencv"]),
        measured_mm=tuple(float(c) for c in measured["xyz_mm_opencv"]) if measured.get("xyz_mm_opencv") else None,
        elapsed_s=float(pose.get("elapsed_s", 0)),
    )


def caption_lines(o: Sam3dOverlay) -> list[str]:
    px, py, pz = o.position_mm
    lines = [f"SAM 3D XYZ ({px:.0f}, {py:.0f}, {pz:.0f}) mm"]
    if o.measured_mm:
        mx, my, mz = o.measured_mm
        err = float(np.linalg.norm(np.subtract(o.position_mm, o.measured_mm)))
        lines.append(f"depth  XYZ ({mx:.0f}, {my:.0f}, {mz:.0f}) mm, diff {err:.0f} mm")
    sx, sy, sz = o.size_mm
    lines.append(f"size {sx:.0f} x {sy:.0f} x {sz:.0f} mm, IoU vs SAM3 {o.iou:.2f}")
    return lines


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    result = render(Path(sys.argv[1]), Path(sys.argv[2]))
    img = result.image.copy()
    for k, line in enumerate(caption_lines(result)):
        cv2.putText(img, line, (10, 30 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(sys.argv[3], img)
    print("\n".join(caption_lines(result)))
