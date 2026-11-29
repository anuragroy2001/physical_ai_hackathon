"""Capture the depth data of SAM3 detections as 3D point clouds.

For every detection: the masked depth pixels are back-projected with the color camera intrinsics into camera-frame
points (mm, OpenCV axes: x right, y down, z forward). Each capture is written to captures/<session>/<timestamp>/:
    frame_color.png, frame_depth_mm.npy, intrinsics.json, summary.json
    det<k>_mask.png
    det<k>_points.ply      visible surface, colored (open in MeshLab / CloudCompare / Blender)
    det<k>.npz             points_mm, colors_rgb, pixels_uv, depth_mm, mask, box, score
    det<k>_revolved.ply    full object from revolve.py (rotationally symmetric objects; see summary.json quality)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
CAPTURE_DIR = HERE / "captures"


def detection_points(mask: np.ndarray, depth_mm: np.ndarray, bgr: np.ndarray, intr: dict, erode_px: int = 2):
    """Back-project a detection's valid depth pixels. Returns points (N,3) mm, colors (N,3) RGB uint8, pixels (N,2).

    The mask is eroded a little first: depth at object edges mixes foreground and background ("flying pixels").
    """
    m = mask.astype(np.uint8)
    if erode_px > 0:
        m = cv2.erode(m, np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8))
    sel = (m > 0) & (depth_mm > 0)
    v, u = np.nonzero(sel)
    z = depth_mm[v, u].astype(np.float64)
    x = (u - intr["cx"]) * z / intr["fx"]
    y = (v - intr["cy"]) * z / intr["fy"]
    colors = bgr[v, u][:, ::-1].copy()
    return np.stack([x, y, z], axis=1), colors, np.stack([u, v], axis=1)


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray | None = None) -> None:
    n = len(points)
    if colors is None:
        colors = np.full((n, 3), 200, np.uint8)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    rec = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = points[:, 0], points[:, 1], points[:, 2]
    rec["r"], rec["g"], rec["b"] = colors[:, 0], colors[:, 1], colors[:, 2]
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(rec.tobytes())


def capture(
    bgr: np.ndarray,
    depth_mm: np.ndarray,
    masks: np.ndarray,
    scores: list[float],
    boxes: list[list[float]],
    intr: dict,
    prompt: str,
    session: str = "default",
    revolve_objects: bool = True,
) -> tuple[Path, list[dict]]:
    """Save every detection's depth data (and its revolved 3D shape). Returns (capture dir, per-detection summary)."""
    out = CAPTURE_DIR / session / time.strftime("%Y%m%d_%H%M%S")
    if out.exists():  # two captures in the same second
        out = out.with_name(out.name + time.strftime("_%f")[:4])
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "frame_color.png"), bgr)
    np.save(out / "frame_depth_mm.npy", depth_mm)
    (out / "intrinsics.json").write_text(json.dumps(intr))

    summary = []
    for k, (mask, score, box) in enumerate(zip(masks, scores, boxes)):
        pts, colors, pix = detection_points(mask, depth_mm, bgr, intr)
        cv2.imwrite(str(out / f"det{k}_mask.png"), mask.astype(np.uint8) * 255)
        np.savez_compressed(
            out / f"det{k}.npz", points_mm=pts, colors_rgb=colors, pixels_uv=pix,
            depth_mm=depth_mm[pix[:, 1], pix[:, 0]] if len(pix) else np.zeros(0), mask=mask, box=np.asarray(box), score=score,
        )
        entry: dict = {
            "det": k, "score": float(score), "box_xyxy": [float(c) for c in box],
            "mask_px": int(mask.sum()), "depth_points": int(len(pts)),
            "valid_depth_fraction": float(len(pts) / max(int(mask.sum()), 1)),
        }
        if len(pts):
            write_ply(out / f"det{k}_points.ply", pts, colors)
            entry["median_xyz_mm"] = [float(c) for c in np.median(pts, axis=0)]
        if revolve_objects and len(pts) >= 50:
            import revolve  # local module

            try:
                shape = revolve.reconstruct(mask, depth_mm, bgr, intr)
                write_ply(out / f"det{k}_revolved.ply", shape.points, shape.colors)
                entry["revolved"] = shape.summary()
            except Exception as e:  # keep the capture even if the fit fails
                entry["revolved"] = {"error": f"{type(e).__name__}: {e}"}
        summary.append(entry)

    (out / "summary.json").write_text(json.dumps(
        {"prompt": prompt, "session": session, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "detections": summary}, indent=2
    ))
    return out, summary
