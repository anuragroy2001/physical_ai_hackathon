"""Live viewer for the Orbbec Gemini 336L (color + depth).

Usage (from tooling/):
    uv sync                                   # once: create .venv
    sudo .venv/bin/python orbbec_viewer.py    # color + depth via the Orbbec SDK
    uv run orbbec_viewer.py --uvc             # color only, plain UVC via OpenCV (no sudo)

On macOS the Orbbec SDK talks to the camera over libusb, which needs root.
Without sudo you get "uvc_open failed ... Return Code: -3".

Keys: q / Esc quit, s save a snapshot (PNG + raw depth .npy), d toggle depth view.
Hover the depth image to read the distance under the cursor.

Logs go to tooling/logs/:
    viewer_<timestamp>.log   this script: startup info, warnings, errors, tracebacks, native crashes
    sdk/                     the Orbbec SDK's own log (USB / driver level errors)
"""

from __future__ import annotations

import argparse
import atexit
import faulthandler
import logging
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

WINDOW = "Orbbec Gemini 336L"
HERE = Path(__file__).parent
SNAPSHOT_DIR = HERE / "snapshots"
LOG_DIR = HERE / "logs"
SDK_LOG_DIR = LOG_DIR / "sdk"
STATS_INTERVAL_S = 10.0
MAX_CONSECUTIVE_FRAME_ERRORS = 30

log = logging.getLogger("orbbec_viewer")


# --------------------------------------------------------------------------- logging
def setup_logging(verbose: bool, name: str = "viewer") -> Path:
    LOG_DIR.mkdir(exist_ok=True)
    SDK_LOG_DIR.mkdir(exist_ok=True)
    log_file = LOG_DIR / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.log"

    fmt = logging.Formatter("%(asctime)s.%(msecs)03d [%(levelname)s] %(threadName)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    file_handler.setFormatter(fmt)
    console = logging.StreamHandler()
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    log.setLevel(logging.DEBUG)
    log.addHandler(file_handler)
    log.addHandler(console)

    # Uncaught Python exceptions (main thread and other threads).
    def excepthook(exc_type, exc, tb):
        if issubclass(exc_type, KeyboardInterrupt):
            log.info("Interrupted (Ctrl+C)")
            return
        log.critical("Uncaught exception", exc_info=(exc_type, exc, tb))

    sys.excepthook = excepthook
    threading.excepthook = lambda a: log.critical(
        "Uncaught exception in thread %s", a.thread.name if a.thread else "?",
        exc_info=(a.exc_type, a.exc_value, a.exc_traceback),
    )

    # Native crashes (segfault/abort inside the SDK or OpenCV) dump a traceback into the same file.
    crash_fh = open(log_file, "a")  # noqa: SIM115 - must stay open for the life of the process
    faulthandler.enable(file=crash_fh, all_threads=True)

    atexit.register(_chown_outputs_to_sudo_user)
    log.info("Logging to %s", log_file)
    return log_file


def sudo_user_ids() -> tuple[int, int] | None:
    """(uid, gid) of the user who ran sudo, or None if not running under sudo."""
    uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
    if not uid or os.geteuid() != 0:
        return None
    return int(uid), int(gid or uid)


def _chown_outputs_to_sudo_user() -> None:
    """Under sudo, hand logs/snapshots back to the real user so they aren't root-owned."""
    ids = sudo_user_ids()
    if ids is None:
        return
    for root in (LOG_DIR, SNAPSHOT_DIR, HERE / "Log"):
        if not root.exists():
            continue
        for p in [root, *root.rglob("*")]:
            try:
                os.chown(p, *ids)
            except OSError:
                pass


# --------------------------------------------------------------------------- helpers
def color_frame_to_bgr(frame) -> np.ndarray | None:
    import pyorbbecsdk as ob

    w, h = frame.get_width(), frame.get_height()
    fmt = frame.get_format()
    data = np.asanyarray(frame.get_data())
    if fmt == ob.OBFormat.RGB:
        return cv2.cvtColor(data.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
    if fmt == ob.OBFormat.BGR:
        return data.reshape(h, w, 3)
    if fmt == ob.OBFormat.MJPG:
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            log.warning("Failed to decode MJPG color frame (%d bytes)", data.size)
        return img
    if fmt == ob.OBFormat.YUYV:
        return cv2.cvtColor(data.reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUYV)
    if fmt == ob.OBFormat.UYVY:
        return cv2.cvtColor(data.reshape(h, w, 2), cv2.COLOR_YUV2BGR_UYVY)
    log.error("Unsupported color format: %s", fmt)
    return None


def depth_frame_to_mm(frame) -> np.ndarray:
    w, h = frame.get_width(), frame.get_height()
    raw = np.frombuffer(frame.get_data(), dtype=np.uint16).reshape(h, w)
    return (raw.astype(np.float32) * frame.get_depth_scale()).astype(np.uint16)


def colorize_depth(depth_mm: np.ndarray, max_mm: int) -> np.ndarray:
    clipped = np.clip(depth_mm, 0, max_mm).astype(np.float32)
    img = cv2.applyColorMap((clipped / max_mm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[depth_mm == 0] = 0  # no-data pixels in black
    return img


def fit_height(img: np.ndarray, height: int) -> np.ndarray:
    if img.shape[0] == height:
        return img
    scale = height / img.shape[0]
    return cv2.resize(img, (int(img.shape[1] * scale), height))


def save_snapshot(view: np.ndarray, depth_mm: np.ndarray | None) -> None:
    SNAPSHOT_DIR.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    try:
        cv2.imwrite(str(SNAPSHOT_DIR / f"{stamp}.png"), view)
        if depth_mm is not None:
            np.save(SNAPSHOT_DIR / f"{stamp}_depth_mm.npy", depth_mm)
        log.info("Saved snapshot %s*", SNAPSHOT_DIR / stamp)
    except Exception:
        log.exception("Failed to save snapshot")


# --------------------------------------------------------------------------- SDK mode
def pick_profile(pipeline, sensor, fmt, width, height, fps):
    profiles = pipeline.get_stream_profile_list(sensor)
    try:
        profile = profiles.get_video_stream_profile(width, height, fmt, fps)
    except Exception as e:
        profile = profiles.get_default_video_stream_profile()
        log.warning("%s: %dx%d %s @%dfps not available (%s); using default %s", sensor, width, height, fmt, fps, e, profile)
    log.info("%s profile: %s", sensor, profile)
    return profile


def _serials(device_list) -> list[str]:
    try:
        return [device_list.get_device_serial_number_by_index(i) for i in range(device_list.get_count())]
    except Exception:
        return ["?"]


def run_sdk(args) -> int:
    import pyorbbecsdk as ob

    # SDK logger setters are static and must run before the Context is created.
    ob.Context.set_logger_level(ob.OBLogLevel.WARNING)
    ob.Context.set_logger_to_console(ob.OBLogLevel.ERROR)
    ob.Context.set_logger_to_file(ob.OBLogLevel.DEBUG if args.verbose else ob.OBLogLevel.WARNING, str(SDK_LOG_DIR))
    log.info("Orbbec SDK %s, SDK log dir %s", ob.get_version(), SDK_LOG_DIR)

    ctx = ob.Context()
    disconnected = threading.Event()

    def on_device_changed(removed, added):
        if removed is not None and removed.get_count():
            log.error("Camera DISCONNECTED (serial %s). Check the cable / hub / USB port.", _serials(removed))
            disconnected.set()
        if added is not None and added.get_count():
            log.warning("Camera connected (serial %s)", _serials(added))

    ctx.set_device_changed_callback(on_device_changed)

    devices = ctx.query_devices()
    if devices.get_count() == 0:
        log.error("No Orbbec device found. Check the USB-C cable (use a USB 3 port).")
        return 1
    try:
        connection = devices.get_device_connection_type_by_index(0)
    except Exception:
        connection = "?"
    try:
        device = devices.get_device_by_index(0)
    except ob.OBError as e:
        log.error("Could not open the camera: %s", e)
        if sys.platform == "darwin":
            log.error("On macOS the Orbbec SDK needs root: sudo .venv/bin/python orbbec_viewer.py")
            log.error("Or view color only without sudo: uv run orbbec_viewer.py --uvc")
        return 1

    info = device.get_device_info()
    log.info(
        "Connected: %s  S/N %s  FW %s  connection %s",
        info.get_name(), info.get_serial_number(), info.get_firmware_version(), connection,
    )
    if "2." in str(connection):
        log.warning("Camera is on a USB 2 link; color + depth at full rate may drop frames or disconnect.")

    pipeline = ob.Pipeline(device)
    config = ob.Config()
    color_profile = pick_profile(
        pipeline, ob.OBSensorType.COLOR_SENSOR, ob.OBFormat.RGB, args.width, args.height, args.fps
    )
    config.enable_stream(color_profile)
    depth_enabled = not args.no_depth
    if depth_enabled:
        depth_profile = pick_profile(
            pipeline, ob.OBSensorType.DEPTH_SENSOR, ob.OBFormat.Y16, args.depth_width, args.depth_height, args.fps
        )
        config.enable_stream(depth_profile)
        config.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
    try:
        pipeline.start(config)
    except ob.OBError:
        log.exception("Failed to start the pipeline")
        return 1
    log.info("Pipeline started")
    align = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM) if depth_enabled and args.align else None

    show_depth = depth_enabled
    depth_mm: np.ndarray | None = None
    mouse = {"xy": None}
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, lambda ev, x, y, *_: mouse.__setitem__("xy", (x, y)))

    frames_seen, t0, fps_text = 0, time.time(), ""
    stats = {"frames": 0, "timeouts": 0, "frame_errors": 0}
    stats_t0 = time.time()
    last_frame_t = time.time()
    consecutive_errors = 0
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

            now = time.time()
            if frames is None:
                stats["timeouts"] += 1
                stalled = now - last_frame_t
                log.warning("No frames for %.1fs", stalled)
                if stalled >= args.stall_timeout:
                    log.error("Stopping: no frames for %.1fs (camera stalled or disconnected).", stalled)
                    exit_code = 2
                    break
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                continue
            last_frame_t = now

            try:
                if align is not None:
                    aligned = align.process(frames)
                    if aligned is not None:
                        frames = aligned.as_frame_set()
                color = frames.get_color_frame()
                if color is None:
                    log.debug("Frameset without color frame")
                    continue
                bgr = color_frame_to_bgr(color)
                if bgr is None:
                    continue

                view = bgr
                depth_frame = frames.get_depth_frame() if depth_enabled else None
                if depth_frame is not None:
                    depth_mm = depth_frame_to_mm(depth_frame)
                    if show_depth:
                        depth_img = fit_height(colorize_depth(depth_mm, args.max_depth_mm), bgr.shape[0])
                        view = np.hstack([bgr, depth_img])
                        _draw_depth_readout(view, depth_mm, bgr.shape[1], depth_img.shape[1], mouse["xy"])
                elif depth_enabled:
                    log.debug("Frameset without depth frame")
                consecutive_errors = 0
            except Exception:
                stats["frame_errors"] += 1
                consecutive_errors += 1
                log.exception("Error processing frame (%d in a row)", consecutive_errors)
                if consecutive_errors >= MAX_CONSECUTIVE_FRAME_ERRORS:
                    log.error("Stopping: %d consecutive frame errors.", consecutive_errors)
                    exit_code = 3
                    break
                continue

            stats["frames"] += 1
            frames_seen += 1
            if now - t0 >= 1.0:
                fps_text = f"{frames_seen / (now - t0):.1f} fps"
                frames_seen, t0 = 0, now
            if now - stats_t0 >= STATS_INTERVAL_S:
                log.info(
                    "Stats last %.0fs: %.1f fps, %d timeouts, %d frame errors",
                    now - stats_t0, stats["frames"] / (now - stats_t0), stats["timeouts"], stats["frame_errors"],
                )
                stats = dict.fromkeys(stats, 0)
                stats_t0 = now

            cv2.putText(view, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                log.info("Quit requested")
                break
            if key == ord("s"):
                save_snapshot(view, depth_mm)
            if key == ord("d") and depth_enabled:
                show_depth = not show_depth
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                log.info("Window closed")
                break
    except KeyboardInterrupt:
        log.info("Interrupted (Ctrl+C)")
    finally:
        try:
            pipeline.stop()
        except Exception:
            log.warning("pipeline.stop() failed (device probably gone)", exc_info=True)
        cv2.destroyAllWindows()
    log.info("Exiting with code %d", exit_code)
    return exit_code


def _draw_depth_readout(view, depth_mm, color_w, depth_w, xy) -> None:
    if xy is None:
        return
    x, y = xy
    if not (color_w <= x < color_w + depth_w):
        return
    dh, dw = depth_mm.shape
    px = int((x - color_w) * dw / depth_w)
    py = int(y * dh / view.shape[0])
    if not (0 <= px < dw and 0 <= py < dh):
        return
    d = int(depth_mm[py, px])
    label = f"{d} mm" if d else "no data"
    cv2.circle(view, (x, y), 4, (255, 255, 255), -1)
    cv2.putText(view, label, (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


# --------------------------------------------------------------------------- UVC fallback
def run_uvc(args) -> int:
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera_index, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        log.error(
            "Could not open camera index %d. Try --camera-index 0/1/2, and allow camera access for your "
            "terminal in System Settings > Privacy & Security > Camera.", args.camera_index,
        )
        return 1
    log.info("Showing UVC camera index %d (color only). Wrong camera? Try another --camera-index.", args.camera_index)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    last_frame_t = time.time()
    exit_code = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                stalled = time.time() - last_frame_t
                if stalled >= args.stall_timeout:
                    log.error("Stopping: no frames for %.1fs.", stalled)
                    exit_code = 2
                    break
                continue
            last_frame_t = time.time()
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("s"):
                save_snapshot(frame, None)
    except KeyboardInterrupt:
        log.info("Interrupted (Ctrl+C)")
    finally:
        cap.release()
        cv2.destroyAllWindows()
    log.info("Exiting with code %d", exit_code)
    return exit_code


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--width", type=int, default=1280, help="color width")
    p.add_argument("--height", type=int, default=720, help="color height")
    p.add_argument("--depth-width", type=int, default=848)
    p.add_argument("--depth-height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--max-depth-mm", type=int, default=3000, help="far end of the depth colormap")
    p.add_argument("--no-depth", action="store_true", help="color stream only")
    p.add_argument("--align", action="store_true", help="align depth to the color image")
    p.add_argument("--uvc", action="store_true", help="color only via OpenCV (works without sudo)")
    p.add_argument("--camera-index", type=int, default=0, help="OpenCV camera index for --uvc")
    p.add_argument("--stall-timeout", type=float, default=5.0, help="exit if no frames arrive for this many seconds")
    p.add_argument("--verbose", action="store_true", help="debug-level logs (script and SDK)")
    args = p.parse_args()

    setup_logging(args.verbose)
    log.info("Args: %s", vars(args))
    return run_uvc(args) if args.uvc else run_sdk(args)


if __name__ == "__main__":
    sys.exit(main())
