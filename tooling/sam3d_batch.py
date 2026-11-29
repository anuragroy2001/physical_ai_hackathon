"""Batch SAM 3D: turn a capture session into 3D assets.

Reads captures/<session>/<capture>/ (written by pressing c in ball_depth_viewer.py):
    frame_color.png, frame_depth_mm.npy, intrinsics.json, summary.json, det<k>_mask.png
and runs SAM 3D on each detection. Writes outputs/assets/<session>/<capture>_det<k>/:
    mesh.glb        textured mesh (simplified for sim, default 20k faces), object frame, Z-up, unit-ish size
    gaussians.ply   Gaussian splat, same frame
    pose.json       metric scale/position/rotation in the camera frame + depth-measured position
    input_color.png, input_mask.png, source.json (where it came from, SAM3 score, revolve fit)
plus outputs/assets/<session>/manifest.json with every asset and its status.

Each object takes ~1-2 minutes. Already-finished assets are skipped, so you can stop (Ctrl+C) and rerun to resume.

Run from tooling/ with the sam3d venv:
    sam3d/.venv/bin/python sam3d_batch.py <session>                  # all detections
    sam3d/.venv/bin/python sam3d_batch.py <session> --best-only      # highest-score detection per capture
    sam3d/.venv/bin/python sam3d_batch.py <session> --steps 12 --min-score 0.6 --limit 5
Then: uv run mujoco_export.py <session>
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).parent
CAPTURES = HERE / "captures"
ASSETS = HERE / "outputs" / "assets"


def log(msg: str, fh=None) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [batch] {msg}"
    print(line, flush=True)
    if fh:
        fh.write(line + "\n")
        fh.flush()


def find_jobs(session_dir: Path, best_only: bool, min_score: float) -> list[dict]:
    jobs = []
    for cap in sorted(d for d in session_dir.iterdir() if d.is_dir()):
        summary_path = cap / "summary.json"
        if not summary_path.exists() or not (cap / "frame_color.png").exists():
            continue
        dets = json.loads(summary_path.read_text()).get("detections", [])
        dets = [d for d in dets if d.get("score", 0) >= min_score and (cap / f"det{d['det']}_mask.png").exists()]
        if best_only and dets:
            dets = [max(dets, key=lambda d: d["score"])]
        for d in dets:
            jobs.append({"capture": cap, "det": d["det"], "summary": d, "name": f"{cap.name}_det{d['det']}"})
    return jobs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", help="session folder name under captures/ (or a path)")
    p.add_argument("--best-only", action="store_true", help="only the highest-score detection of each capture")
    p.add_argument("--min-score", type=float, default=0.0, help="skip detections below this SAM3 score")
    p.add_argument("--limit", type=int, default=0, help="stop after this many new assets (0 = all)")
    p.add_argument("--steps", type=int, default=25, help="SAM 3D flow steps per stage (25 default; 8-12 is faster, rougher)")
    p.add_argument("--target-faces", type=int, default=20000, help="mesh face budget (sim-friendly)")
    p.add_argument("--estimate-depth", action="store_true", help="ignore Orbbec depth, let SAM 3D estimate it")
    p.add_argument("--memory-profile", choices=["safe", "balanced", "large"], default="large")
    p.add_argument("--redo", action="store_true", help="recompute assets that already exist")
    args = p.parse_args()

    session_dir = Path(args.session) if Path(args.session).is_dir() else CAPTURES / args.session
    if not session_dir.is_dir():
        print(f"No capture session at {session_dir}. Sessions: {[d.name for d in CAPTURES.iterdir()] if CAPTURES.exists() else []}")
        return 1
    out_root = ASSETS / session_dir.name
    out_root.mkdir(parents=True, exist_ok=True)
    (HERE / "logs").mkdir(exist_ok=True)
    fh = open(HERE / "logs" / f"sam3d_batch_{session_dir.name}_{time.strftime('%Y%m%d_%H%M%S')}.log", "w")

    from sam3d_reconstruct import reconstruct  # imports MLX; keep --help fast

    jobs = find_jobs(session_dir, args.best_only, args.min_score)
    manifest_path = out_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"session": session_dir.name, "assets": {}}
    todo = [j for j in jobs if args.redo or not (out_root / j["name"] / "pose.json").exists()]
    log(f"session '{session_dir.name}': {len(jobs)} detections, {len(jobs) - len(todo)} already done, {len(todo)} to run", fh)
    if args.limit:
        todo = todo[: args.limit]

    done = failed = 0
    t_start = time.time()
    try:
        for i, job in enumerate(todo, 1):
            cap, k, out_dir = job["capture"], job["det"], out_root / job["name"]
            eta = ""
            if done:
                eta = f", ETA {((time.time() - t_start) / done) * (len(todo) - i + 1) / 60:.0f} min"
            log(f"[{i}/{len(todo)}] {job['name']} (score {job['summary']['score']:.2f}{eta})", fh)
            try:
                pose = reconstruct(
                    cap / "frame_color.png", cap / f"det{k}_mask.png", out_dir,
                    cap / "frame_depth_mm.npy", cap / "intrinsics.json",
                    estimate_depth=args.estimate_depth, glb_target_faces=args.target_faces,
                    steps=args.steps, memory_profile=args.memory_profile,
                )
                shutil.copy(cap / "frame_color.png", out_dir / "input_color.png")
                shutil.copy(cap / f"det{k}_mask.png", out_dir / "input_mask.png")
                (out_dir / "source.json").write_text(json.dumps({
                    "capture": str(cap), "det": k, "sam3": job["summary"], "steps": args.steps,
                    "target_faces": args.target_faces,
                }, indent=2))
                manifest["assets"][job["name"]] = {"status": "ok", "elapsed_s": round(pose["elapsed_s"], 1),
                                                   "scale_m": pose.get("scale_m"), "score": job["summary"]["score"]}
                done += 1
                log(f"    ok in {pose['elapsed_s']:.0f}s", fh)
            except Exception as e:
                failed += 1
                manifest["assets"][job["name"]] = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
                log(f"    FAILED: {e}\n{traceback.format_exc()}", fh)
            manifest_path.write_text(json.dumps(manifest, indent=2))
    except KeyboardInterrupt:
        log("interrupted; rerun the same command to resume", fh)

    total = sum(1 for a in manifest["assets"].values() if a["status"] == "ok")
    log(f"finished: {done} new, {failed} failed, {total} assets in {out_root}", fh)
    log(f"next: uv run mujoco_export.py {session_dir.name}", fh)
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
