"""SAM3 (MLX) segmentation worker, driven over stdin/stdout.

Runs inside the mlx_sam3 project's venv (Python 3.13 + MLX), not the tooling venv:
    <mlx_sam3>/.venv/bin/python sam3_worker.py

ball_depth_viewer.py starts this automatically. Protocol (all integers little-endian uint32):
    request : [len][json header][len][raw RGB bytes]   header = {"w", "h", "prompt", "threshold"}
    response: [len][json header][len][payload]
        ready message : {"ready": true, "load_s": ...}                    payload empty
        result        : {"ok": true, "n", "scores", "boxes", "infer_ms"}  payload = np.packbits(masks (n,h,w))
        error         : {"ok": false, "error": "..."}                     payload empty
Anything printed by the model goes to stderr, so stdout stays a clean binary channel.
"""

from __future__ import annotations

import json
import os
import struct
import sys
import time
import traceback

# Keep a private handle on the real stdout, then point fd 1 at stderr so stray prints can't corrupt the pipe.
_OUT = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)
sys.stdout = sys.stderr
_IN = sys.stdin.buffer


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [sam3_worker] {msg}", file=sys.stderr, flush=True)


def read_exact(n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = _IN.read(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


def read_msg() -> tuple[dict, bytes] | None:
    raw = read_exact(4)
    if raw is None:
        return None
    header = json.loads(read_exact(struct.unpack("<I", raw)[0]))
    payload = read_exact(struct.unpack("<I", read_exact(4))[0])
    return header, payload


def send_msg(header: dict, payload: bytes = b"") -> None:
    h = json.dumps(header).encode()
    _OUT.write(struct.pack("<I", len(h)) + h + struct.pack("<I", len(payload)) + payload)
    _OUT.flush()


def main() -> int:
    import numpy as np
    from PIL import Image
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    t0 = time.perf_counter()
    log("loading SAM3 model...")
    model = build_sam3_image_model()
    processor = Sam3Processor(model, confidence_threshold=0.5)
    load_s = time.perf_counter() - t0
    log(f"model loaded in {load_s:.1f}s")
    send_msg({"ready": True, "load_s": load_s})

    while True:
        msg = read_msg()
        if msg is None:
            log("stdin closed, exiting")
            return 0
        header, payload = msg
        try:
            t = time.perf_counter()
            w, h = header["w"], header["h"]
            rgb = np.frombuffer(payload, dtype=np.uint8).reshape(h, w, 3)
            processor.set_confidence_threshold(float(header.get("threshold", 0.5)))
            state = processor.set_image(Image.fromarray(rgb))
            state = processor.set_text_prompt(header["prompt"], state)
            masks = np.array(state["masks"]).astype(bool).reshape(-1, h, w)
            scores = np.array(state["scores"]).reshape(-1).tolist()
            boxes = np.array(state["boxes"]).reshape(-1, 4).tolist()
            infer_ms = (time.perf_counter() - t) * 1000
            send_msg(
                {"ok": True, "n": len(scores), "scores": scores, "boxes": boxes, "infer_ms": infer_ms},
                np.packbits(masks).tobytes() if len(scores) else b"",
            )
        except Exception as e:  # report and keep serving
            log("inference failed:\n" + traceback.format_exc())
            send_msg({"ok": False, "error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        log("fatal:\n" + traceback.format_exc())
        sys.exit(1)
