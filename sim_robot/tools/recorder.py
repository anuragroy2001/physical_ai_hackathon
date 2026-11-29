"""Record every episode on a station, whatever harness runs it. Start it once and leave it running.

An episode is one control lease: it starts when anything takes the arm (the team agent, any other harness,
a check script) and ends when the lease is released. While it lasts, every --period seconds the
recorder saves a frame from each camera and one state row (lease label, arm mode, joints, tool pose,
gripper; in the sim also ball and bowl positions and the score). When it ends it writes, into
runs/episodes/<start time>_<label>/:
  frames/<camera>/<t_ms>.jpg   every frame          <camera>.mp4   the frames as a video
  state.jsonl                  one row per sample   summary.json   label, duration, final score
  index.html                   replay: scrubber over all cameras with the state row beside them
and appends a line to runs/episodes/index.jsonl. Episodes shorter than --min-seconds are dropped.
Read-only: it never takes the lease. Works on the real station too (pass its camera names).

  uv run --project ../real_robot python tools/recorder.py                                   # station from HEBBIAN_STATION_URL
  uv run --project ../real_robot python tools/recorder.py --cameras wrist,overhead --no-sim # real arm
"""

import asyncio
import json
import os
import re
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]  # sim_robot/
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "scene"))

from hebbian_rua import StationClient  # noqa: E402

REPLAY = """<!doctype html><meta charset="utf-8"><title>Episode replay</title>
<style>body{margin:0;background:#111;color:#ddd;font:13px system-ui;padding:12px}
.g{display:flex;flex-wrap:wrap;gap:8px}img{width:min(46vw,560px);display:block;border:1px solid #333}
input{width:100%%}pre{white-space:pre-wrap;color:#9c9;font-size:12px}</style>
<h3 id="h"></h3><input id="s" type="range" min="0" value="0"><div id="t"></div><div class="g" id="g"></div><pre id="p"></pre>
<script>
const E=%s;document.getElementById('h').textContent=E.label+'  ('+E.duration_s.toFixed(1)+' s, final score '+JSON.stringify(E.final_score)+')';
const s=document.getElementById('s'),g=document.getElementById('g');s.max=E.rows.length-1;
const imgs={};E.cameras.forEach(c=>{const f=document.createElement('figure');f.style.margin=0;const i=document.createElement('img');f.appendChild(i);
const cap=document.createElement('figcaption');cap.textContent=c;f.appendChild(cap);g.appendChild(f);imgs[c]=i;});
function show(k){const r=E.rows[k];document.getElementById('t').textContent='t = '+r.t.toFixed(1)+' s';
E.cameras.forEach(c=>{if(r.frames[c])imgs[c].src=r.frames[c];});const x=Object.assign({},r);delete x.frames;document.getElementById('p').textContent=JSON.stringify(x,null,1);}
s.oninput=()=>show(+s.value);show(0);
</script>"""


def station_state(base: str) -> dict:
    with urllib.request.urlopen(f"{base}/state", timeout=3) as r:
        return json.loads(r.read())


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-")[:40] or "episode"


class Episode:
    def __init__(self, root: Path, label: str, cameras: list[str]) -> None:
        self.t0 = time.time()
        self.label = label
        self.cameras = cameras
        self.dir = root / f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(self.t0))}_{slug(label)}"
        for c in cameras:
            (self.dir / "frames" / c).mkdir(parents=True, exist_ok=True)
        self.rows: list[dict] = []
        self.state_file = (self.dir / "state.jsonl").open("w")

    def add(self, frames: dict[str, bytes], row: dict) -> None:
        t = time.time() - self.t0
        row = {"t": round(t, 2), **row, "frames": {}}
        for c, jpeg in frames.items():
            rel = f"frames/{c}/{int(t * 1000):08d}.jpg"
            (self.dir / rel).write_bytes(jpeg)
            row["frames"][c] = rel
        self.rows.append(row)
        self.state_file.write(json.dumps(row) + "\n")
        self.state_file.flush()

    def finish(self, root: Path, min_seconds: float, period: float) -> Path | None:
        self.state_file.close()
        duration = time.time() - self.t0
        if duration < min_seconds or not self.rows:
            shutil.rmtree(self.dir, ignore_errors=True)
            return None
        for c in self.cameras:
            files = sorted((self.dir / "frames" / c).glob("*.jpg"))
            if not files:
                continue
            first = cv2.imread(str(files[0]))
            h, w = first.shape[:2]
            fps = max(1.0, 1.0 / period)
            # H.264 ("avc1") so browsers can play it (ui/ seeks in it); mp4v is the fallback where no H.264 encoder exists
            vw = cv2.VideoWriter(str(self.dir / f"{c}.mp4"), cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
            if not vw.isOpened():
                vw = cv2.VideoWriter(str(self.dir / f"{c}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            for f in files:
                img = cv2.imread(str(f))
                if img is not None and img.shape[:2] == (h, w):
                    vw.write(img)
            vw.release()
        final = self.rows[-1].get("score")
        # t0 / fps / station let ui/server.py line the video up with a run's trace: video frame i of a camera is the
        # i-th row of state.jsonl that has that camera, taken at t0 + row["t"]
        summary = {"label": self.label, "start": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.t0)),
                   "t0": round(self.t0, 3), "fps": max(1.0, 1.0 / period),
                   "station": os.environ.get("HEBBIAN_STATION_URL", "http://127.0.0.1:8792").rstrip("/"),
                   "duration_s": round(duration, 1), "samples": len(self.rows), "final_score": final,
                   "first_layout": self.rows[0].get("scene"), "dir": str(self.dir)}
        (self.dir / "summary.json").write_text(json.dumps(summary, indent=1))
        replay = {**summary, "cameras": self.cameras, "rows": self.rows}
        (self.dir / "index.html").write_text(REPLAY % json.dumps(replay))
        with (root / "index.jsonl").open("a") as f:
            f.write(json.dumps(summary) + "\n")
        return self.dir


async def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cameras", default="sim_ext,sim_wrist,sim_overview")
    ap.add_argument("--period", type=float, default=0.5, help="seconds between samples")
    ap.add_argument("--min-seconds", type=float, default=5.0, help="drop episodes shorter than this")
    ap.add_argument("--no-sim", action="store_true", help="real station: no scene socket")
    ap.add_argument("--out", default=str(HERE / "runs" / "episodes"))
    a = ap.parse_args()
    base = os.environ.get("HEBBIAN_STATION_URL", "http://127.0.0.1:8792").rstrip("/")
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    cameras = [c for c in a.cameras.split(",") if c]
    sim = not a.no_sim
    if sim:
        import episode as scene
    print(f"recording episodes from {base} into {root} (cameras {cameras}); Ctrl-C to stop", flush=True)
    current: Episode | None = None
    stale, orphaned_label = 0, None  # a lease nobody renews any more (its client was killed) ends the episode
    async with StationClient() as station:
        try:
            while True:
                t_next = time.time() + a.period
                try:
                    st = station_state(base)
                except Exception as error:
                    print("station unreachable:", error, flush=True)
                    await asyncio.sleep(2)
                    continue
                lease = st.get("lease")
                label = (lease or {}).get("label")
                # A live client renews its lease (expires_in counts down from ~15 s and jumps back). A killed client's
                # lease can sit at ~0 s waiting for approval; treat 3 such samples in a row as the end (11-29: a
                # timed-out agent left a frozen scene recording for minutes).
                stale = stale + 1 if lease and (lease.get("expires_in_seconds") or 0) < 0.5 else 0
                if lease and stale >= 3:
                    orphaned_label = label
                elif not lease or label != orphaned_label:
                    orphaned_label = None
                if orphaned_label is not None and label == orphaned_label:
                    lease = None  # ignore the orphaned lease until it is released or replaced
                if current and (not lease or label != current.label):
                    done = current.finish(root, a.min_seconds, a.period)
                    print(f"episode ended: {done or 'dropped (too short)'}", flush=True)
                    current = None
                if lease and current is None:
                    current = Episode(root, label or "unnamed", cameras)
                    print(f"episode started: {label} -> {current.dir}", flush=True)
                if current:
                    frames = {}
                    for c in cameras:
                        try:
                            frames[c] = bytes((await asyncio.wait_for(station.camera_jpeg(c), 2.0)).jpeg)
                        except Exception:
                            pass
                    arm = (st.get("arms") or [{}])[0]
                    tool = arm.get("tool") or {}
                    joints = arm.get("measured_joints") or []
                    row = {"lease": label, "mode": arm.get("mode"), "fault": arm.get("fault"),
                           "joints_deg": [round(v * 57.29578, 1) for v in joints],
                           "tool_mm": [round(v * 1000, 1) for v in tool.get("position", [])],
                           "jaw_yaw_deg": round(tool.get("orientation", {}).get("jaw_yaw_radians", 0) * 57.29578, 1) if tool else None,
                           "gripper_opening": arm.get("gripper_opening")}
                    if sim:
                        try:
                            s = scene.state()
                            row["scene"] = {"balls_mm": [[round(v * 1000) for v in b] for b in s["balls"]],
                                            "bowl_mm": [round(v * 1000) for v in s["bowl"]["centre"]]}
                            if s.get("bowl_2"):  # two-bowl sorting scene
                                row["scene"]["blocks_mm"] = [[round(v * 1000) for v in b] for b in s.get("blocks", [])]
                                row["scene"]["bowl_2_mm"] = [round(v * 1000) for v in s["bowl_2"]["centre"]]
                            row["score"] = scene.score()
                        except Exception:
                            pass
                    current.add(frames, row)
                await asyncio.sleep(max(0.0, t_next - time.time()))
        finally:
            if current:
                done = current.finish(root, a.min_seconds, a.period)
                print(f"episode ended at shutdown: {done or 'dropped'}", flush=True)


if __name__ == "__main__":
    import signal
    # `kill` (SIGTERM) finishes the current episode like Ctrl-C does: without this the episode kept its frames but
    # lost its videos, summary and replay (11-29).
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
