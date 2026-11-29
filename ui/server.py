"""Live view for graph-as-policy runs: cameras, the policy graph, and each step's actions and reasoning.

Read-only: it never takes a lease, so it runs next to any harness, on the sim or the real arm. It polls the
station's cameras and arm state, reads the run trace that ui/gap_watch.py writes, and (on the sim) the
ground-truth scene and score from sim_robot/episode.py. Open http://127.0.0.1:8900/.

  cd real_robot && uv run python ../ui/server.py                     # station from HEBBIAN_STATION_URL / default
  uv run python ../ui/server.py --trace ../ui/runs/20261129-150000.jsonl   # replay a recorded trace
  uv run python ../ui/server.py --run runs/20261129-135231                # a pick_gap run dir without a trace

Three pages: /sim (this live view; once the run has a recording from sim_robot/tools/recorder.py it can switch
to that video, with a seek bar), /real (recorded real-arm runs) and /recon (3D reconstruction: the fused table scan
and the SAM 3D object assets). Recorded runs come from media/: media/sim_rollout/<id>/ and media/real_video/<id>/,
each a video with its own graph log, put there by ui/add_episode.py; the Sim and Real pages list them in an episode
picker.
"""

import asyncio
import json
import mimetypes
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cyclopts

UI = Path(__file__).resolve().parent
STATIC = UI / "static"
SIM_ROBOT = UI.parent / "sim_robot"

live: dict = {"cameras": [], "arm": None, "scene": None, "station": None, "updated": 0}
jpegs: dict[str, bytes] = {}


def _scene_module():
    """sim_robot/episode.py when a sim scene is running, else None (real arm)."""
    try:
        sys.path.insert(0, str(SIM_ROBOT))
        import episode
        episode.state()
        return episode
    except Exception:
        return None


async def poll(cameras: list[str] | None, period: float) -> None:
    from hebbian_rua import StationClient
    episode = None
    last_scene_try = 0.0
    while True:
        try:
            async with StationClient() as station:
                names = cameras or await station.camera_names()
                arm_name = await station.resolve_arm_name(None)
                live["station"] = "connected"
                while True:
                    t0 = time.time()
                    live["cameras"] = list(names)
                    for name in names:
                        try:
                            jpegs[name] = bytes((await station.camera_jpeg(name)).jpeg)
                        except Exception:
                            pass
                    try:
                        s = (await station.arm(arm_name).state()).model_dump(mode="json")
                        tool = s.get("tool") or {}
                        live["arm"] = {"joints_deg": [round(v * 57.2958, 1) for v in s.get("measured_joints") or []],
                                       "tool_mm": [round(v * 1000) for v in tool.get("position") or []],
                                       "gripper": s.get("gripper_opening"), "mode": s.get("mode")}
                    except Exception as error:
                        live["arm"] = {"error": repr(error)[:200]}
                    if episode is None and time.time() - last_scene_try > 10:
                        last_scene_try = time.time()
                        episode = _scene_module()
                    if episode is not None:
                        try:
                            st = episode.state()
                            live["scene"] = {"balls_mm": [[round(v * 1000) for v in b] for b in st["balls"]],
                                             "bowl_mm": [round(v * 1000) for v in st["bowl"]["centre"]],
                                             "score": episode.score(), "sim_time": round(st["time"], 1)}
                        except Exception:
                            episode, live["scene"] = None, None
                    live["updated"] = time.time()
                    await asyncio.sleep(max(0.05, period - (time.time() - t0)))
        except Exception as error:
            live["station"] = f"not reachable ({error.__class__.__name__}); retrying"
            await asyncio.sleep(2)


def synthesize(run: Path) -> list[dict]:
    """Trace-like events from a pick_gap run directory that was not run under gap_watch (no timing, no frames
    per step: graph.json + events.jsonl + result.json only)."""
    out = [{"event": "start", "t": run.stat().st_mtime, "task": "(from run directory)", "step": 0},
           {"event": "run_directory", "path": str(run.resolve()), "step": 0}]
    if (run / "graph.json").exists():
        out.append({"event": "graph", "graph": json.loads((run / "graph.json").read_text()), "skills": {}, "step": 0})
    if (run / "events.jsonl").exists():
        for line in (run / "events.jsonl").read_text().splitlines():
            e = json.loads(line)
            if "end" in e:
                out.append({"event": "end", **{k: v for k, v in e.items() if k != "step"}, "step": e["step"] - 1})
                continue
            out.append({"event": "step_start", "node": e["node"], "skill": e.get("skill"), "params": e.get("params", {}),
                        "step": e["step"]})
            out.append({"event": "step_end", **{k: v for k, v in e.items() if k != "step"}, "step": e["step"]})
    if (run / "result.json").exists():
        out.append({"event": "result", **json.loads((run / "result.json").read_text()), "step": 0})
    return out


MEDIA_KIND = {"sim": "sim_rollout", "real": "real_video"}


def _episode_dirs(media: Path, kind: str) -> list[Path]:
    """Folders holding one run (episode.json + videos + trace): media/<kind dir>/ itself when a single run is stored
    there flat, and every subfolder that holds one."""
    folder = media / MEDIA_KIND[kind]
    if not folder.is_dir():
        return []
    dirs = [folder] if (folder / "episode.json").exists() else []
    return dirs + sorted(d for d in folder.iterdir() if d.is_dir() and (d / "episode.json").exists())


def episodes(media: Path, kind: str) -> list[dict]:
    """The runs in media/<sim_rollout|real_video>/, newest first (without their per-frame times)."""
    out = []
    for d in _episode_dirs(media, kind):
        try:
            e = json.loads((d / "episode.json").read_text())
        except Exception:
            continue
        out.append({k: e.get(k) for k in ("id", "label", "start", "duration_s", "result", "timing", "cameras", "final_score",
                                          "featured")})
    return sorted(out, key=lambda e: e.get("start") or "", reverse=True)


def episode(media: Path, kind: str, ep_id: str) -> dict | None:
    for folder in _episode_dirs(media, kind):
        try:
            e = json.loads((folder / "episode.json").read_text())
        except Exception:
            continue
        if e.get("id") != ep_id:
            continue
        rows = []
        if (folder / "trace.jsonl").exists():
            for line in (folder / "trace.jsonl").read_text().splitlines():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        base = "/media/" + folder.relative_to(media).as_posix()
        return {**e, "events": rows, "videos": {c: f"{base}/{c}.mp4" for c in e.get("cameras", [])}, "frames": f"{base}/run/"}
    return None


def _summary_t0(summary: dict) -> float | None:
    if "t0" in summary:
        return float(summary["t0"])
    try:  # recordings made before t0 was written: local time, to the second
        return time.mktime(time.strptime(summary["start"], "%Y-%m-%d %H:%M:%S"))
    except Exception:
        return None


def sim_recording(rows: list[dict]) -> dict | None:
    """The sim_robot/tools/recorder.py episode of this trace's run: same station (when both say), most time overlap.
    Returns the videos plus, per camera, the wall time of every video frame (frames are not evenly spaced)."""
    start = next((r for r in rows if r.get("event") == "start"), None)
    if start is None:
        return None
    t_a, t_b = start["t"], rows[-1]["t"]
    best, best_overlap = None, 0.0
    for summary_file in (SIM_ROBOT / "runs").rglob("summary.json"):
        try:
            summary = json.loads(summary_file.read_text())
        except Exception:
            continue
        t0 = _summary_t0(summary)
        if t0 is None:
            continue
        if start.get("station") and summary.get("station") and start["station"] != summary["station"]:
            continue
        overlap = min(t_b, t0 + summary.get("duration_s", 0)) - max(t_a, t0)
        if overlap > best_overlap:
            best, best_overlap = (summary_file.parent, summary, t0), overlap
    if best is None:
        return None
    folder, summary, t0 = best
    times: dict[str, list[float]] = {}
    for line in (folder / "state.jsonl").read_text().splitlines():
        row = json.loads(line)
        for camera in row.get("frames", {}):
            times.setdefault(camera, []).append(round(t0 + row["t"], 3))
    rel = folder.relative_to(SIM_ROBOT / "runs")
    videos = {c: f"/simrec/{rel.as_posix()}/{c}.mp4" for c in times if (folder / f"{c}.mp4").exists()}
    return {"folder": str(rel), "t0": t0, "fps": summary.get("fps"), "videos": videos, "times": times,
            "overlap_s": round(best_overlap, 1)}


class State:
    trace: Path | None = None
    run: Path | None = None
    media: Path = UI.parent / "media"

    @classmethod
    def events(cls) -> tuple[str, list[dict]]:
        if cls.run is not None:
            return str(cls.run), synthesize(cls.run)
        if cls.trace is None or not cls.trace.exists():
            return "", []
        path = cls.trace.resolve()
        rows = []
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a line being written
        return str(path), rows

    @classmethod
    def run_directory(cls) -> Path | None:
        _, rows = cls.events()
        for row in reversed(rows):
            if row.get("event") == "run_directory":
                return Path(row["path"])
        return None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, body: bytes, kind: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, f: Path) -> None:
        """With HTTP range support, so a browser can seek in a video."""
        size = f.stat().st_size
        kind = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        if rng and rng.startswith("bytes="):
            a, _, b = rng[6:].partition("-")
            start = int(a) if a else max(0, size - int(b))
            end = int(b) if a and b else size - 1
        end = min(end, size - 1)
        self.send_response(206 if rng else 200)
        self.send_header("Content-Type", kind)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with f.open("rb") as fh:
            fh.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = fh.read(min(1 << 20, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                left -= len(chunk)

    def do_GET(self):
        url = urlparse(self.path)
        p = unquote(url.path)
        if p in ("/", "/index.html", "/sim", "/real"):
            return self.send((STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        if p == "/recon":
            return self.send((STATIC / "recon.html").read_bytes(), "text/html; charset=utf-8")
        if p == "/api/sim_recording":
            _, rows = State.events()
            return self.send(json.dumps(sim_recording(rows)).encode(), "application/json")
        if p.startswith("/simrec/"):
            root = (SIM_ROBOT / "runs").resolve()
            f = (root / p[8:]).resolve()
            if f.is_file() and root in f.parents:
                return self.send_file(f)
        if p == "/api/episodes":
            kind = parse_qs(url.query).get("kind", ["sim"])[0]
            return self.send(json.dumps(episodes(State.media, kind) if kind in MEDIA_KIND else []).encode(), "application/json")
        if p == "/api/episode":
            q = parse_qs(url.query)
            kind, ep_id = q.get("kind", ["sim"])[0], q.get("id", [""])[0]
            e = episode(State.media, kind, ep_id) if kind in MEDIA_KIND else None
            return self.send(json.dumps(e, default=str).encode(), "application/json", 200 if e else 404)
        if p.startswith("/media/"):
            root = State.media.resolve()
            f = (root / p[7:]).resolve()
            if f.is_file() and root in f.parents:
                return self.send_file(f)
        if p.startswith("/static/"):
            f = (STATIC / p[len("/static/"):]).resolve()
            if f.is_file() and STATIC in f.parents:
                return self.send_file(f)  # range requests: the recon page's videos and meshes
        if p == "/api/live":
            return self.send(json.dumps({**live, "now": time.time()}).encode(), "application/json")
        if p == "/api/trace":
            since = int(parse_qs(url.query).get("since", ["0"])[0])
            path, rows = State.events()
            body = {"path": path, "total": len(rows), "events": rows[since:] if since <= len(rows) else rows,
                    "reset": since > len(rows), "now": time.time()}
            return self.send(json.dumps(body, default=str).encode(), "application/json")
        if p.startswith("/cam/") and p.endswith(".jpg"):
            data = jpegs.get(p[5:-4])
            if data:
                return self.send(data, "image/jpeg")
        if p.startswith("/run/"):
            run = State.run_directory()
            if run is not None:
                f = (run / p[5:]).resolve()
                if f.is_file() and run.resolve() in f.parents:
                    return self.send(f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")
        self.send(b"not found", "text/plain", 404)


command_line = cyclopts.App()


@command_line.default
def main(*, port: int = 8900, trace: Path = UI / "runs" / "latest.jsonl", run: Path | None = None,
         cameras: list[str] | None = None, period: float = 0.25, no_station: bool = False,
         media_dir: Path = UI.parent / "media") -> None:
    """Serve the live view.

    Args:
        port: HTTP port.
        trace: gap_watch trace to follow (latest.jsonl follows the newest run).
        run: show a pick_gap run directory that has no trace instead.
        cameras: camera names to show (default: all the station has).
        period: camera / state poll period, s.
        no_station: replay only, do not poll a station.
        media_dir: recorded runs for the episode pickers (media/sim_rollout, media/real_video).
    """
    State.trace, State.run, State.media = trace, run, media_dir
    if not no_station:
        threading.Thread(target=lambda: asyncio.run(poll(cameras, period)), daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"graph-as-policy view: http://127.0.0.1:{port}/  (station {os.environ.get('HEBBIAN_STATION_URL', 'default')})",
          flush=True)
    server.serve_forever()


if __name__ == "__main__":
    command_line()
