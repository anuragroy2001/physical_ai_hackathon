"""Record a station camera to MP4 until a stop file appears (or Ctrl-C).

  uv run python scripts/record.py --camera overhead --out runs/demo.mp4 --stop-file /tmp/stop_recording

Frames come from the station's snapshot route as fast as it serves them; the video's
frame rate is set from the measured rate so playback runs at real speed.
"""

import argparse
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", default="overhead")
    parser.add_argument("--station", default="http://127.0.0.1:8792")
    parser.add_argument("--out", type=Path, default=Path("runs/demo.mp4"))
    parser.add_argument("--stop-file", type=Path, default=Path("/tmp/stop_recording"))
    parser.add_argument("--max-fps", type=float, default=20.0)
    args = parser.parse_args()
    args.stop_file.unlink(missing_ok=True)
    url = f"{args.station}/cameras/{args.camera}"
    frames: list[np.ndarray] = []
    stamps: list[float] = []
    print(f"Recording {args.camera} -> {args.out} (create {args.stop_file} to stop)", flush=True)
    try:
        while not args.stop_file.exists():
            started = time.monotonic()
            try:
                data = urllib.request.urlopen(url, timeout=3).read()
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if frame is not None:
                    frames.append(frame)
                    stamps.append(started)
            except Exception:
                time.sleep(0.2)
                continue
            spare = 1 / args.max_fps - (time.monotonic() - started)
            if spare > 0:
                time.sleep(spare)
    except KeyboardInterrupt:
        pass
    if len(frames) < 2:
        print("No frames recorded.")
        return
    duration = stamps[-1] - stamps[0]
    fps = (len(frames) - 1) / duration if duration > 0 else 10.0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for frame in frames:
        writer.write(frame)
    writer.release()
    print(f"Saved {args.out}: {len(frames)} frames over {duration:.0f} s ({fps:.1f} fps).", flush=True)


if __name__ == "__main__":
    main()
