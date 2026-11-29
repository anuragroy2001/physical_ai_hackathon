"""Reconstruct an object in 3D with SAM 3D Objects (MLX, via mlx-spatial) from a viewer snapshot.

Runs in the sam3d/ venv (Python 3.13), from tooling/:
    sam3d/.venv/bin/python sam3d_reconstruct.py snapshots/ball_20261129_110000

Inputs (written by ball_depth_viewer.py when you press r or s):
    <stem>_color.png        color frame
    <stem>_mask.png         object mask from SAM3
    <stem>_depth_mm.npy     depth aligned to color, in mm        (optional)
    <stem>_intrinsics.json  {"fx","fy","cx","cy"} of color camera (optional)

With depth + intrinsics the real Orbbec depth is used as SAM 3D's point map, so the pose comes out in metric
camera coordinates. Without them (or with --estimate-depth) SAM 3D estimates depth itself with MoGe.

Outputs in outputs/sam3d/<stem name>/:
    gaussians.ply   Gaussian splat (object frame)
    mesh.glb        textured mesh (object frame), opens in macOS Preview / Quick Look
    pose.json       object pose in the camera frame + the depth-measured position for comparison
    trace.json      full mlx-spatial trace
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
WEIGHTS = HERE / "weights" / "sam-3d-objects-mlx"


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [sam3d] {msg}", flush=True)


def build_pointmap(depth_mm: np.ndarray, intr: dict) -> np.ndarray:
    """Depth (mm) -> SAM 3D point map: meters, PyTorch3D camera axes (x left, y up, z forward), NaN = no depth."""
    h, w = depth_mm.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    z = depth_mm.astype(np.float32) / 1000.0
    x = (u - intr["cx"]) * z / intr["fx"]
    y = (v - intr["cy"]) * z / intr["fy"]
    pts = np.stack([-x, -y, z], axis=-1)  # OpenCV -> PyTorch3D: flip x and y, same as mlx-spatial's MoGe path
    pts[depth_mm == 0] = np.nan
    return pts


def measured_position(depth_mm: np.ndarray, mask: np.ndarray, intr: dict) -> dict | None:
    d = depth_mm[mask & (depth_mm > 0)]
    if d.size == 0:
        return None
    ys, xs = np.nonzero(mask)
    u, v, z = float(xs.mean()), float(ys.mean()), float(np.median(d))
    return {
        "pixel": [u, v],
        "xyz_mm_opencv": [(u - intr["cx"]) * z / intr["fx"], (v - intr["cy"]) * z / intr["fy"], z],
        "valid_depth_fraction": float(d.size / max(mask.sum(), 1)),
    }


def reconstruct(
    color: Path,
    mask_path: Path,
    out_dir: Path,
    depth_path: Path | None = None,
    intr_path: Path | None = None,
    *,
    estimate_depth: bool = False,
    glb: bool = True,
    glb_target_faces: int | None = None,
    steps: int | None = None,
    memory_profile: str = "large",
    seed: int = 42,
    weights: str | Path = WEIGHTS,
) -> dict:
    """Run SAM 3D on one image + mask. Writes gaussians.ply, mesh.glb, pose.json, trace.json into out_dir.

    Returns the pose info (also in pose.json). Raises RuntimeError if the pipeline reports a blocker.
    out_dir must be under tooling/outputs (mlx-spatial's rule).
    """
    import mlx_spatial.sam3d_inference as inf
    from PIL import Image

    os.chdir(HERE)  # mlx-spatial only writes under ./outputs
    out_dir.mkdir(parents=True, exist_ok=True)
    mask = np.array(Image.open(mask_path).convert("L")) > 127

    pointmap_path, depth_mm, intr = None, None, None
    if not estimate_depth and depth_path and intr_path and depth_path.exists() and intr_path.exists():
        depth_mm = np.load(depth_path)
        intr = json.loads(intr_path.read_text())
        pointmap = build_pointmap(depth_mm, intr)
        pointmap_path = out_dir / "pointmap.npy"
        np.save(pointmap_path, pointmap)
        log(f"using Orbbec depth as point map ({np.isfinite(pointmap[mask]).all(axis=-1).mean():.0%} of mask has depth)")
    else:
        log("no depth/intrinsics (or --estimate-depth): SAM 3D will estimate depth with MoGe")

    # mlx-spatial decodes the object pose but only records array shapes in its trace; capture the values.
    captured: dict = {}
    original_decode = inf.decode_sam3d_scale_shift_invariant_pose

    def capture_decode(*a, **kw):
        result = original_decode(*a, **kw)
        captured["pose"] = result
        return result

    inf.decode_sam3d_scale_shift_invariant_pose = capture_decode
    extra: dict = {}
    if steps:
        extra.update(stage1_steps=steps, stage2_steps=steps)
    if glb_target_faces:
        extra.update(glb_target_faces=glb_target_faces)
    t0 = time.perf_counter()
    log(f"reconstructing {color} (memory profile {memory_profile})...")
    try:
        result = inf.Sam3dInferencePipeline(weights).generate_gaussians_ply(
            color,
            mask_path=mask_path,
            output_path=out_dir / "gaussians.ply",
            glb_output_path=out_dir / "mesh.glb" if glb else None,
            moge_root=str(Path(weights) / "moge"),
            pointmap_path=pointmap_path,
            seed=seed,
            memory_profile=memory_profile,
            **extra,
        )
    finally:
        inf.decode_sam3d_scale_shift_invariant_pose = original_decode
    elapsed = time.perf_counter() - t0
    trace = result.trace
    (out_dir / "trace.json").write_text(json.dumps(_jsonable(trace), indent=2, sort_keys=True))
    if trace.blocker is not None:
        raise RuntimeError(f"SAM 3D failed at stage {trace.blocker.stage}: {trace.blocker.reason}")

    pose_info: dict = {"elapsed_s": elapsed, "pointmap_source": "orbbec" if pointmap_path else "moge"}
    if "pose" in captured:
        pose = captured["pose"]
        t = np.asarray(pose.translation, dtype=float).reshape(-1)[:3]
        pose_info.update(
            translation_m_pytorch3d=t.tolist(),
            translation_mm_opencv=[-t[0] * 1000, -t[1] * 1000, t[2] * 1000],
            rotation_quat_wxyz_pytorch3d=np.asarray(pose.rotation, dtype=float).reshape(-1)[:4].tolist(),
            scale_m=np.asarray(pose.scale, dtype=float).reshape(-1)[:3].tolist(),
        )
    if depth_mm is not None and intr is not None:
        pose_info["depth_measured"] = measured_position(depth_mm, mask, intr)
    (out_dir / "pose.json").write_text(json.dumps(pose_info, indent=2))
    if pointmap_path is not None:
        pointmap_path.unlink(missing_ok=True)  # 11 MB intermediate, rebuilt from depth if needed

    log(f"done in {elapsed:.0f}s -> {out_dir}")
    if "translation_mm_opencv" in pose_info:
        log("SAM 3D position (mm, camera): " + ", ".join(f"{c:.0f}" for c in pose_info["translation_mm_opencv"]))
    if pose_info.get("depth_measured"):
        log("depth-measured position (mm):  " + ", ".join(f"{c:.0f}" for c in pose_info["depth_measured"]["xyz_mm_opencv"]))
    return pose_info


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stem", help="snapshot path without suffix, e.g. snapshots/ball_20261129_110000")
    p.add_argument("--estimate-depth", action="store_true", help="ignore Orbbec depth, let SAM 3D estimate it (MoGe)")
    p.add_argument("--no-glb", action="store_true", help="skip the mesh export (faster)")
    p.add_argument("--memory-profile", choices=["safe", "balanced", "large"], default="large")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--weights", default=str(WEIGHTS))
    args = p.parse_args()

    stem = Path(args.stem).resolve()
    color, mask_path = Path(f"{stem}_color.png"), Path(f"{stem}_mask.png")
    for f in (color, mask_path):
        if not f.exists():
            log(f"missing input {f}")
            return 1
    try:
        reconstruct(
            color, mask_path, HERE / "outputs" / "sam3d" / stem.name,
            Path(f"{stem}_depth_mm.npy"), Path(f"{stem}_intrinsics.json"),
            estimate_depth=args.estimate_depth, glb=not args.no_glb,
            memory_profile=args.memory_profile, seed=args.seed, weights=args.weights,
        )
    except RuntimeError as e:
        log(str(e))
        return 2
    return 0


def _jsonable(value):
    if hasattr(value, "__dataclass_fields__"):
        return {k: _jsonable(getattr(value, k)) for k in value.__dataclass_fields__}
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist() if value.size < 64 else f"ndarray{value.shape}"
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value if isinstance(value, (str, int, float, bool, type(None))) else repr(value)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        log("fatal:\n" + traceback.format_exc())
        sys.exit(1)
