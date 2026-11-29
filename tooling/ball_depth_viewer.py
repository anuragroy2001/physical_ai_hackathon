"""Find an object with SAM3 and read its depth from the Orbbec Gemini 336L.

Three panels side by side:
    1. live camera
    2. SAM3 prediction for the text prompt (mask, box, score) on the frame it segmented
    3. depth of the whole scene (gray) with the object's depth in color, plus its distance and 3D position
SAM 3D is not run from here: collect captures with c, then run sam3d_batch.py (see README).

Depth is aligned to the color image, so SAM3's mask pixels index straight into the depth map.
SAM3 runs in a separate process (the mlx_sam3 venv, Python 3.13 + MLX), fed frames over a stdin/stdout
pipe by sam3_worker.py. Under sudo the worker runs as your normal user so it uses your Hugging Face cache.

Usage (from tooling/):
    sudo .venv/bin/python ball_depth_viewer.py
    sudo .venv/bin/python ball_depth_viewer.py --prompt "red cup" --threshold 0.4

Set MLX_SAM3_DIR (or --sam3-dir) if mlx_sam3 isn't at the default path.
Keys: q / Esc quit, s save snapshot (composite, color, mask, depth .npy, intrinsics),
      c capture depth data of ALL SAM3 detections as point clouds + revolved 3D shapes (captures/, see depth_capture.py),
      p edit the SAM3 prompt live (type, Enter to apply, Esc to cancel).
Logs: logs/ball_depth_<ts>.log, logs/sam3_worker_<ts>.log, logs/sdk/.
"""

from __future__ import annotations

import argparse
import json
import os
import pwd
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

import depth_capture
from orbbec_viewer import (
    LOG_DIR,
    SDK_LOG_DIR,
    SNAPSHOT_DIR,
    color_frame_to_bgr,
    depth_frame_to_mm,
    log,
    pick_profile,
    setup_logging,
    sudo_user_ids,
)

HERE = Path(__file__).parent
WINDOW = "SAM3 + depth"
DEFAULT_SAM3_DIR = Path("/Users/lionelchong/Griffin Labs/Repos/demo-in-person/mlx_sam3")


# --------------------------------------------------------------------------- SAM3 worker client
@dataclass
class Job:
    bgr: np.ndarray
    depth_mm: np.ndarray  # aligned to bgr, same HxW
    t: float = field(default_factory=time.time)


@dataclass
class Result:
    job: Job
    masks: np.ndarray  # (n, h, w) bool
    scores: list[float]
    boxes: list[list[float]]
    infer_ms: float
    prompt: str = ""  # the prompt this result was computed with


class Sam3Client:
    """Owns the sam3_worker.py subprocess. Always segments the most recent frame handed to submit()."""

    def __init__(self, sam3_dir: Path, prompt: str, threshold: float):
        self.prompt, self.threshold = prompt, threshold
        self.ready = False
        self.dead_reason: str | None = None
        self.result: Result | None = None
        self._pending: Job | None = None
        self._cv = threading.Condition()

        python = sam3_dir / ".venv" / "bin" / "python"
        if not python.exists():
            raise FileNotFoundError(f"{python} not found. Run `uv sync` in {sam3_dir} first.")
        self.stderr_path = LOG_DIR / f"sam3_worker_{time.strftime('%Y%m%d_%H%M%S')}.log"
        stderr = open(self.stderr_path, "w")  # noqa: SIM115 - owned by the subprocess

        kwargs: dict = {}
        env = dict(os.environ)
        ids = sudo_user_ids()
        if ids is not None:  # drop root for the model process: user's HF cache, no root-owned files
            uid, gid = ids
            home = pwd.getpwuid(uid).pw_dir
            kwargs.update(user=uid, group=gid, extra_groups=[])
            env.update(HOME=home, USER=pwd.getpwuid(uid).pw_name, HF_HOME=env.get("HF_HOME", f"{home}/.cache/huggingface"))
            os.chown(self.stderr_path, uid, gid)

        cmd = [str(python), str(HERE / "sam3_worker.py")]
        log.info("Starting SAM3 worker: %s (cwd %s), worker log %s", cmd, sam3_dir, self.stderr_path)
        self.proc = subprocess.Popen(
            cmd, cwd=sam3_dir, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, **kwargs
        )
        threading.Thread(target=self._run, name="sam3-client", daemon=True).start()

    def submit(self, job: Job) -> None:
        with self._cv:
            self._pending = job  # drop any older unsent frame
            self._cv.notify()

    def close(self) -> None:
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()

    # -- internals
    def _read_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.proc.stdout.read(n - len(buf))
            if not chunk:
                raise EOFError("SAM3 worker closed its output")
            buf += chunk
        return bytes(buf)

    def _recv(self) -> tuple[dict, bytes]:
        header = json.loads(self._read_exact(struct.unpack("<I", self._read_exact(4))[0]))
        payload = self._read_exact(struct.unpack("<I", self._read_exact(4))[0])
        return header, payload

    def _send(self, header: dict, payload: bytes) -> None:
        h = json.dumps(header).encode()
        self.proc.stdin.write(struct.pack("<I", len(h)) + h + struct.pack("<I", len(payload)) + payload)
        self.proc.stdin.flush()

    def _run(self) -> None:
        try:
            header, _ = self._recv()
            log.info("SAM3 worker ready (model load %.1fs)", header.get("load_s", -1))
            self.ready = True
            last_n = None
            while True:
                with self._cv:
                    while self._pending is None:
                        self._cv.wait()
                    job, self._pending = self._pending, None
                h, w = job.bgr.shape[:2]
                rgb = cv2.cvtColor(job.bgr, cv2.COLOR_BGR2RGB)
                prompt = self.prompt  # may change from the UI while this request is in flight
                self._send({"w": w, "h": h, "prompt": prompt, "threshold": self.threshold}, rgb.tobytes())
                header, payload = self._recv()
                if not header.get("ok"):
                    log.error("SAM3 inference error: %s (details in %s)", header.get("error"), self.stderr_path)
                    continue
                n = header["n"]
                masks = (
                    np.unpackbits(np.frombuffer(payload, np.uint8))[: n * h * w].reshape(n, h, w).astype(bool)
                    if n else np.zeros((0, h, w), bool)
                )
                if prompt != self.prompt:
                    continue  # stale: the prompt changed while this frame was being segmented
                self.result = Result(job, masks, header["scores"], header["boxes"], header["infer_ms"], prompt)
                log.debug("SAM3: %d detections in %.0f ms, scores %s", n, header["infer_ms"], header["scores"])
                if last_n is None or (n > 0) != (last_n > 0):
                    log.info("SAM3: '%s' %s", self.prompt, f"found ({n})" if n else "not found")
                last_n = n
        except Exception as e:
            code = self.proc.poll()
            self.dead_reason = f"{type(e).__name__}: {e} (exit code {code})"
            log.error("SAM3 worker stopped: %s. See %s", self.dead_reason, self.stderr_path)


# --------------------------------------------------------------------------- depth of the object
@dataclass
class ObjectDepth:
    mask: np.ndarray
    score: float
    box: list[float]
    centroid_px: tuple[int, int]
    median_mm: float | None
    min_mm: float | None
    max_mm: float | None
    valid_ratio: float
    xyz_mm: tuple[float, float, float] | None


def measure(result: Result, intr) -> ObjectDepth | None:
    if not result.scores:
        return None
    i = int(np.argmax(result.scores))
    mask = result.masks[i]
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    u, v = int(xs.mean()), int(ys.mean())
    d = result.job.depth_mm[mask]
    valid = d[d > 0]
    if valid.size:
        med, dmin, dmax = float(np.median(valid)), float(np.percentile(valid, 5)), float(np.percentile(valid, 95))
    else:
        med = dmin = dmax = None
    xyz = None
    if med is not None and intr is not None:
        xyz = ((u - intr.cx) * med / intr.fx, (v - intr.cy) * med / intr.fy, med)
    return ObjectDepth(mask, result.scores[i], result.boxes[i], (u, v), med, dmin, dmax, valid.size / max(d.size, 1), xyz)


# --------------------------------------------------------------------------- drawing
def label(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.7, color=(255, 255, 255)) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def draw_sam_panel(result: Result | None, obj: ObjectDepth | None, client: Sam3Client, shape) -> np.ndarray:
    if result is None:
        panel = np.zeros(shape, np.uint8)
        msg = f"SAM3 stopped: {client.dead_reason}" if client.dead_reason else (
            "SAM3 warming up..." if client.ready else "Loading SAM3...")
        label(panel, msg, (20, shape[0] // 2))
        return panel
    panel = result.job.bgr.copy()
    for k, (box, score) in enumerate(zip(result.boxes, result.scores)):
        m = result.masks[k]
        panel[m] = (0.5 * panel[m] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
        x0, y0, x1, y1 = map(int, box)
        best = obj is not None and score == obj.score
        cv2.rectangle(panel, (x0, y0), (x1, y1), (0, 255, 255) if best else (0, 200, 0), 2)
        label(panel, f"{score:.2f}", (x0, max(y0 - 8, 20)), 0.6)
    status = f"'{result.prompt or client.prompt}': {len(result.scores)} found, {result.infer_ms:.0f} ms"
    label(panel, status, (10, 30))
    return panel


def draw_depth_panel(result: Result | None, obj: ObjectDepth | None, max_mm: int, shape) -> np.ndarray:
    if result is None:
        return np.zeros(shape, np.uint8)
    depth = result.job.depth_mm
    gray = (255 - np.clip(depth, 0, max_mm).astype(np.float32) / max_mm * 255).astype(np.uint8)
    gray[depth == 0] = 0
    panel = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) // 2  # dim scene
    if obj is None:
        label(panel, "object not found", (10, 30))
        return panel

    # Object depth in color, stretched over its own range so the shape of the ball is visible.
    lo, hi = (obj.min_mm or 0), (obj.max_mm or max_mm)
    span = max(hi - lo, 1.0)
    obj_px = obj.mask & (depth > 0)
    norm = np.clip((depth.astype(np.float32) - lo) / span, 0, 1)
    colored = cv2.applyColorMap((255 - norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    panel[obj_px] = colored[obj_px]
    holes = obj.mask & (depth == 0)
    panel[holes] = (255, 0, 255)  # mask pixels with no depth reading

    contours, _ = cv2.findContours(obj.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(panel, contours, -1, (255, 255, 255), 2)
    u, v = obj.centroid_px
    cv2.drawMarker(panel, (u, v), (255, 255, 255), cv2.MARKER_CROSS, 18, 2)

    if obj.median_mm is None:
        lines = ["no depth on object", f"pixel ({u}, {v})"]
    else:
        lines = [
            f"distance {obj.median_mm:.0f} mm (median)",
            f"range {obj.min_mm:.0f}-{obj.max_mm:.0f} mm, {obj.valid_ratio:.0%} px valid",
            f"pixel ({u}, {v})",
        ]
        if obj.xyz_mm:
            x, y, z = obj.xyz_mm
            lines.append(f"XYZ cam ({x:.0f}, {y:.0f}, {z:.0f}) mm")
    for k, line in enumerate(lines):
        label(panel, line, (10, 30 + 28 * k), 0.65)
    return panel


class RateMeter:
    """Events per second over a sliding window."""

    def __init__(self, window_s: float = 2.0) -> None:
        self.window_s = window_s
        self._t: list[float] = []

    def tick(self) -> None:
        now = time.time()
        self._t.append(now)
        while self._t and now - self._t[0] > self.window_s:
            self._t.pop(0)

    @property
    def fps(self) -> float:
        now = time.time()
        recent = [t for t in self._t if now - t <= self.window_s]
        if len(recent) < 2:
            return 0.0
        return (len(recent) - 1) / max(recent[-1] - recent[0], 1e-6)


def label_right(img: np.ndarray, lines: list[str], scale: float = 0.6, color=(0, 255, 255)) -> None:
    """Right-aligned lines in the top-right corner (used for the per-panel fps readouts)."""
    for k, text in enumerate(lines):
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        label(img, text, (img.shape[1] - tw - 10, 25 + 24 * k), scale, color)


def prompt_bar(width: int, prompt: str, editing: str | None) -> np.ndarray:
    """Strip under the grid: the current SAM3 prompt, or the text field while editing (press p)."""
    bar = np.full((44, width, 3), 30, np.uint8)
    if editing is None:
        label(bar, f"SAM3 prompt: '{prompt}'", (12, 30), 0.7)
        hint = "p prompt   c capture   s snapshot   q quit"
        (tw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        label(bar, hint, (width - tw - 12, 30), 0.6, (180, 180, 180))
    else:
        bar[:] = (60, 40, 0)
        cursor = "_" if int(time.time() * 2) % 2 == 0 else " "
        label(bar, f"new SAM3 prompt: {editing}{cursor}", (12, 30), 0.7, (0, 255, 255))
        hint = "Enter apply   Esc cancel"
        (tw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        label(bar, hint, (width - tw - 12, 30), 0.6, (200, 200, 200))
    return bar


def fit(img: np.ndarray, height: int) -> np.ndarray:
    return img if img.shape[0] == height else cv2.resize(img, (int(img.shape[1] * height / img.shape[0]), height))


def draw_fps(panels, cam_rate: RateMeter, depth_rate: RateMeter, sam_rate: RateMeter, result) -> None:
    """Per-panel data rates, top-right of each panel: camera, SAM3, depth."""
    label_right(panels[0], [f"{cam_rate.fps:.1f} fps"])
    sam_lines = [f"{sam_rate.fps:.1f} fps"]
    if result is not None:
        sam_lines.append(f"infer {result.infer_ms:.0f} ms, age {1000 * (time.time() - result.job.t):.0f} ms")
    label_right(panels[1], sam_lines)
    label_right(panels[2], [f"stream {depth_rate.fps:.1f} fps", f"panel {sam_rate.fps:.1f} fps (with SAM3)"])


# --------------------------------------------------------------------------- main loop
def run(args) -> int:
    import pyorbbecsdk as ob

    ob.Context.set_logger_level(ob.OBLogLevel.WARNING)
    ob.Context.set_logger_to_console(ob.OBLogLevel.ERROR)
    ob.Context.set_logger_to_file(ob.OBLogLevel.WARNING, str(SDK_LOG_DIR))

    sam3_dir = Path(args.sam3_dir).expanduser()
    try:
        client = Sam3Client(sam3_dir, args.prompt, args.threshold)
    except Exception:
        log.exception("Could not start SAM3 worker")
        return 1

    ctx = ob.Context()
    disconnected = threading.Event()

    def on_device_changed(removed, added):
        if removed is not None and removed.get_count():
            log.error("Camera DISCONNECTED. Check the cable / hub / USB port.")
            disconnected.set()

    ctx.set_device_changed_callback(on_device_changed)
    devices = ctx.query_devices()
    if devices.get_count() == 0:
        log.error("No Orbbec device found.")
        client.close()
        return 1
    try:
        device = devices.get_device_by_index(0)
    except ob.OBError as e:
        log.error("Could not open the camera: %s", e)
        log.error("On macOS run with sudo: sudo .venv/bin/python ball_depth_viewer.py")
        client.close()
        return 1
    info = device.get_device_info()
    log.info("Connected: %s S/N %s FW %s", info.get_name(), info.get_serial_number(), info.get_firmware_version())

    pipeline = ob.Pipeline(device)
    config = ob.Config()
    color_profile = pick_profile(pipeline, ob.OBSensorType.COLOR_SENSOR, ob.OBFormat.RGB, args.width, args.height, args.fps)
    depth_profile = pick_profile(pipeline, ob.OBSensorType.DEPTH_SENSOR, ob.OBFormat.Y16, 848, 480, args.fps)
    config.enable_stream(color_profile)
    config.enable_stream(depth_profile)
    config.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
    intr = None
    try:
        intr = color_profile.as_video_stream_profile().get_intrinsic()
        log.info("Color intrinsics fx=%.1f fy=%.1f cx=%.1f cy=%.1f (%dx%d)", intr.fx, intr.fy, intr.cx, intr.cy, intr.width, intr.height)
    except Exception:
        log.warning("Could not read color intrinsics; XYZ will not be shown", exc_info=True)
    pipeline.start(config)
    align = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
    log.info("Pipeline started, prompt '%s', threshold %.2f", args.prompt, args.threshold)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    last_frame_t = time.time()
    last_result: Result | None = None
    obj: ObjectDepth | None = None
    cam_rate, depth_rate, sam_rate = RateMeter(), RateMeter(), RateMeter()
    prompt_edit: str | None = None  # text being typed after pressing p
    last_logged_t = 0.0
    exit_code = 0
    try:
        while True:
            if disconnected.is_set():
                log.error("Stopping: camera was disconnected.")
                exit_code = 2
                break
            try:
                frames = pipeline.wait_for_frames(1000)
            except ob.OBError:
                log.exception("wait_for_frames failed")
                frames = None
            if frames is None:
                if time.time() - last_frame_t >= args.stall_timeout:
                    log.error("Stopping: no frames for %.1fs.", time.time() - last_frame_t)
                    exit_code = 2
                    break
                cv2.waitKey(1)
                continue
            last_frame_t = time.time()

            try:
                aligned = align.process(frames)
                fs = aligned.as_frame_set() if aligned is not None else frames
                color, depth = fs.get_color_frame(), fs.get_depth_frame()
                if color is None or depth is None:
                    continue
                bgr = color_frame_to_bgr(color)
                if bgr is None:
                    continue
                cam_rate.tick()
                depth_mm = depth_frame_to_mm(depth)
                depth_rate.tick()
                if depth_mm.shape != bgr.shape[:2]:  # should not happen after alignment, but stay safe
                    log.debug("Resizing depth %s to color %s", depth_mm.shape, bgr.shape[:2])
                    depth_mm = cv2.resize(depth_mm, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
            except Exception:
                log.exception("Error reading frame")
                continue

            client.submit(Job(bgr, depth_mm))

            result = client.result
            if result is not None and result is not last_result:
                last_result = result
                sam_rate.tick()
                obj = measure(result, intr)
                if obj is not None and obj.median_mm is not None and time.time() - last_logged_t > 1.0:
                    log.info(
                        "'%s' score %.2f at pixel %s, %.0f mm, XYZ %s",
                        client.prompt, obj.score, obj.centroid_px, obj.median_mm,
                        tuple(round(c) for c in obj.xyz_mm) if obj.xyz_mm else None,
                    )
                    last_logged_t = time.time()

            h = args.panel_height
            panels = [
                fit(bgr.copy(), h),
                fit(draw_sam_panel(result, obj, client, bgr.shape), h),
                fit(draw_depth_panel(result, obj, args.max_depth_mm, bgr.shape), h),
            ]
            label(panels[0], "camera", (10, 30))
            draw_fps(panels, cam_rate, depth_rate, sam_rate, result)
            composite = np.hstack(panels)
            composite = np.vstack([composite, prompt_bar(composite.shape[1], client.prompt, prompt_edit)])
            cv2.imshow(WINDOW, composite)

            key = cv2.waitKey(1) & 0xFF
            if prompt_edit is not None:  # typing a new prompt: keys go to the text field
                if key in (13, 10):
                    new = prompt_edit.strip()
                    if new and new != client.prompt:
                        log.info("SAM3 prompt changed: '%s' -> '%s'", client.prompt, new)
                        client.prompt = new
                        client.result, obj = None, None
                    prompt_edit = None
                elif key == 27:
                    prompt_edit = None
                elif key in (8, 127):
                    prompt_edit = prompt_edit[:-1]
                elif 32 <= key <= 126 and len(prompt_edit) < 80:
                    prompt_edit += chr(key)
                continue
            if key == ord("p"):
                prompt_edit = client.prompt
                continue
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                save(composite, obj, result, intr)
            if key == ord("c"):
                capture_detections(result, intr, result.prompt if result else client.prompt, args.session)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        log.info("Interrupted (Ctrl+C)")
    finally:
        try:
            pipeline.stop()
        except Exception:
            log.warning("pipeline.stop() failed", exc_info=True)
        client.close()
        cv2.destroyAllWindows()
    log.info("Exiting with code %d", exit_code)
    return exit_code


def capture_detections(result: Result | None, intr, prompt: str, session: str = "default") -> None:
    if result is None or not result.scores:
        log.warning("Capture: no '%s' detections in the current SAM3 result", prompt)
        return
    if intr is None:
        log.error("Capture: no camera intrinsics, cannot back-project depth")
        return
    intr_d = {"fx": intr.fx, "fy": intr.fy, "cx": intr.cx, "cy": intr.cy, "width": intr.width, "height": intr.height}
    try:
        out, summary = depth_capture.capture(
            result.job.bgr, result.job.depth_mm, result.masks, result.scores, result.boxes, intr_d, prompt, session
        )
    except Exception:
        log.exception("Capture failed")
        return
    ids = sudo_user_ids()
    if ids is not None:
        for f in [out.parent.parent, out.parent, out, *out.iterdir()]:
            os.chown(f, *ids)
    n_caps = sum(1 for d in out.parent.iterdir() if d.is_dir())
    log.info("Captured %d detection(s) to %s (session '%s' now has %d captures)", len(summary), out, session, n_caps)
    for d in summary:
        rev = d.get("revolved", {})
        log.info(
            "  det%d score %.2f: %d depth pts (%.0f%% of mask), median XYZ %s mm | revolved: %s",
            d["det"], d["score"], d["depth_points"], 100 * d["valid_depth_fraction"],
            [round(c) for c in d.get("median_xyz_mm", [])],
            rev.get("error") or f"{rev.get('mode')} r={rev.get('radius_mm')} mm, residual {rev.get('symmetry_residual_mm')} mm ({rev.get('quality')})",
        )


def save(composite: np.ndarray, obj: ObjectDepth | None, result: Result | None, intr=None) -> Path | None:
    SNAPSHOT_DIR.mkdir(exist_ok=True)
    stem = SNAPSHOT_DIR / f"ball_{time.strftime('%Y%m%d_%H%M%S')}"
    try:
        cv2.imwrite(f"{stem}.png", composite)
        if result is not None:
            np.save(f"{stem}_depth_mm.npy", result.job.depth_mm)
            cv2.imwrite(f"{stem}_color.png", result.job.bgr)
        if obj is not None:
            cv2.imwrite(f"{stem}_mask.png", obj.mask.astype(np.uint8) * 255)
        if intr is not None:
            Path(f"{stem}_intrinsics.json").write_text(
                json.dumps({"fx": intr.fx, "fy": intr.fy, "cx": intr.cx, "cy": intr.cy, "width": intr.width, "height": intr.height})
            )
        ids = sudo_user_ids()
        if ids is not None:
            for f in SNAPSHOT_DIR.glob(f"{stem.name}*"):
                os.chown(f, *ids)
            os.chown(SNAPSHOT_DIR, *ids)
        log.info("Saved snapshot %s*", stem)
        return stem
    except Exception:
        log.exception("Failed to save snapshot")
        return None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompt", default="tissue paper ball", help="what SAM3 should find")
    p.add_argument("--session", default=time.strftime("%Y%m%d"), help="capture folder name: captures/<session>/ (default: today)")
    p.add_argument("--threshold", type=float, default=0.5, help="SAM3 confidence threshold")
    p.add_argument("--sam3-dir", default=os.environ.get("MLX_SAM3_DIR", str(DEFAULT_SAM3_DIR)))
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--panel-height", type=int, default=400, help="display height of each panel")
    p.add_argument("--max-depth-mm", type=int, default=3000, help="far end of the scene depth shading")
    p.add_argument("--stall-timeout", type=float, default=5.0)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    setup_logging(args.verbose, name="ball_depth")
    log.info("Args: %s", vars(args))
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
