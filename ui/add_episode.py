"""Pack one run into media/ so the UI can replay it: the video(s) together with that run's own graph log.

  media/sim_rollout/<id>/   a sim run: the recorder's videos (sim_overview / sim_ext / sim_wrist)
  media/real_video/<id>/    a real-arm run: the recording

Each folder holds:
  <camera>.mp4    H.264 (converted if needed, so browsers play it)
  trace.jsonl     the run's log as ui/gap_watch.py writes it; if the run was not logged by gap_watch it is built from
                  pick_gap's events.jsonl with step times summed from the step durations (episode.json says
                  "timing": "approximate")
  run/            pick_gap's run directory: graph.json, events.jsonl, result.json, the harness's camera frames
  episode.json    what the UI reads: label, cameras, t0, fps, per-camera frame times, result, and the checks below

Before anything is written, the pairing is checked: the run directory and the recording must start within
--max-gap seconds of each other, a gap_watch trace must name that same run directory, the run's steps must fit
in the video, and each video must have one frame per recorded sample. A failed check stops the copy.

  # sim: a recorder episode (sim_robot/tools/recorder.py) + its pick_gap run directory (+ its gap_watch trace)
  uv run python ui/add_episode.py sim --recording sim_robot/runs/episodes/20261129-144937_Put-every-tissue-in-the-bowl \\
      --run real_robot/runs/20261129-144937 --trace ui/runs/20261129-144904.jsonl
  # sim: pair every recorder episode under a folder with the run directory that started with it
  uv run python ui/add_episode.py sim --pair-all-in sim_robot/runs/episodes --runs real_robot/runs --traces ui/runs
  # real: a video file + the run directory (+ trace); --offset = seconds into the run at video time 0
  uv run python ui/add_episode.py real --video ~/Movies/run3.mp4 --run real_robot/runs/20261130-101500 --offset 4.5
"""

import json
import re
import shutil
import sys
import time
from pathlib import Path

import cv2
import cyclopts

REPO = Path(__file__).resolve().parents[1]
MEDIA = REPO / "media"
KIND_DIR = {"sim": "sim_rollout", "real": "real_video"}

command_line = cyclopts.App(help=__doc__)


class PairingError(Exception):
    pass


def _run_start(run: Path) -> float:
    """pick_gap names its run directory runs/<%Y%m%d-%H%M%S> when it is created, just before it takes the lease."""
    m = re.search(r"(\d{8}-\d{6})", run.name)  # pick_gap: 20261129-144937, sort_table: sort-20261129-151846
    if not m:
        raise PairingError(f"{run} is not a pick_gap run directory (name is not a timestamp)")
    return time.mktime(time.strptime(m.group(1), "%Y%m%d-%H%M%S"))


def _recording_t0(summary: dict) -> float:
    if "t0" in summary:
        return float(summary["t0"])
    return time.mktime(time.strptime(summary["start"], "%Y-%m-%d %H:%M:%S"))


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _is_h264(path: Path) -> bool:
    """Ask the decoder (the codec tag can sit anywhere in the file: 27.5 MB into a 27.6 MB iPhone video, 11-29)."""
    cap = cv2.VideoCapture(str(path))
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    cap.release()
    return "".join(chr((code >> 8 * i) & 0xFF) for i in range(4)).lower() in ("avc1", "h264", "x264")


def _video_fps(path: Path) -> float:
    """The rate the recorder wrote the video at (1 / its sample period); older summaries do not record it, and
    guessing wrong maps every seek to the wrong moment (11-29: a 5 fps recording read as 2 fps)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return round(fps, 3) if fps and fps > 0 else 2.0


def _to_h264(src: Path, dst: Path, fps: float | None = None) -> int:
    if _is_h264(src):
        shutil.copy2(src, dst)
        cap = cv2.VideoCapture(str(src))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return n
    cap = cv2.VideoCapture(str(src))
    fps = fps or cap.get(cv2.CAP_PROP_FPS) or 2.0
    ok, frame = cap.read()
    if not ok:
        raise PairingError(f"cannot read {src}")
    h, w = frame.shape[:2]
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
    if not out.isOpened():
        raise PairingError("no H.264 encoder in this OpenCV build; convert the video yourself and pass an H.264 file")
    n = 0
    while ok:
        out.write(frame)
        n += 1
        ok, frame = cap.read()
    out.release()
    cap.release()
    return n


def _trace_from_events(run: Path, t0: float, label: str) -> list[dict]:
    """A gap_watch-style trace from pick_gap's events.jsonl. pick_gap writes no timestamps, only each step's duration,
    so step k starts at t0 + the durations of the steps before it (the small gaps between steps are lost)."""
    graph = json.loads((run / "graph.json").read_text())
    rows = [{"t": t0, "event": "start", "step": 0, "task": label, "timing": "approximate"},
            {"t": t0, "event": "graph", "step": 0, "graph": graph, "skills": {}}]
    t = t0
    for e in _read_jsonl(run / "events.jsonl"):
        n = e["step"]
        if "end" in e:
            rows.append({"t": t, "event": "end", "step": n - 1, **{k: v for k, v in e.items() if k != "step"}})
            continue
        rows.append({"t": round(t, 3), "event": "step_start", "step": n, "node": e["node"], "skill": e.get("skill"),
                     "params": e.get("params", {})})
        t += float(e.get("seconds") or 0)
        rows.append({"t": round(t, 3), "event": "step_end", "step": n, **{k: v for k, v in e.items() if k != "step"}})
    if (run / "result.json").exists():
        rows.append({"t": round(t, 3), "event": "result", "step": 0, **json.loads((run / "result.json").read_text())})
    return _attach_frames(rows, run)


def _attach_frames(rows: list[dict], run: Path) -> list[dict]:
    """The harness saves NNN-<label>.jpg (and sort_table an overlay-NNN-<label>.jpg with its detections). Without a
    trace, a frame goes to the step that was running when the file was written: the executor starts when graph.json
    is written (the run directory is made before planning ends), so a frame's time into the executor is its mtime
    minus graph.json's. If the file times do not fit the run (copied without them), each frame goes to the next step,
    in order, whose skill or node starts with its label (locate -> locate_bins, find -> find_item)."""
    starts = [r for r in rows if r["event"] == "step_start"]
    ends = {r["step"]: r["t"] for r in rows if r["event"] == "step_end"}
    if not starts:
        return rows
    t0 = starts[0]["t"]
    total = max(ends.values(), default=t0) - t0
    base = (run / "graph.json").stat().st_mtime if (run / "graph.json").exists() else None
    out, i = list(rows), 0
    for f in sorted(run.glob("[0-9][0-9][0-9]-*.jpg")):
        label = f.stem.split("-", 1)[1]
        matches = lambda st: str(st.get("skill", "")).startswith(label) or str(st.get("node", "")).startswith(label)  # noqa: E731
        st = None
        if base is not None and -5 <= f.stat().st_mtime - base <= total + 5:
            at = t0 + f.stat().st_mtime - base
            st = next((x for x in starts if x["t"] <= at <= ends.get(x["step"], x["t"]) + 0.5 and matches(x)), None)
        if st is None:
            st = next((starts[j] for j in range(i, len(starts)) if matches(starts[j])), None)
        if st is None:
            continue
        i = starts.index(st) + 1
        shown = run / f"overlay-{f.name}"
        img = cv2.imread(str(shown if shown.exists() else f))
        if img is not None:
            out.append({"t": st["t"] + 0.01, "event": "frame", "step": st["step"], "label": label,
                        "file": (shown if shown.exists() else f).name, "size": [img.shape[1], img.shape[0]]})
    return sorted(out, key=lambda r: r["t"])


def _result(run: Path) -> dict | None:
    """pick_gap writes result.json; sort_table does not, so fall back to the end node in events.jsonl."""
    if (run / "result.json").exists():
        return json.loads((run / "result.json").read_text())
    ends = [e for e in _read_jsonl(run / "events.jsonl") if "end" in e or "fault" in e]
    if not ends:
        return None
    e = ends[-1]
    return {"status": e.get("end", "fault"), "reason": e.get("reason") or e.get("fault"), "steps": e["step"] - 1}


def _check_trace(trace: list[dict], run: Path) -> None:
    dirs = {Path(e["path"]).name for e in trace if e.get("event") == "run_directory"}
    if dirs and run.name not in dirs:
        raise PairingError(f"the trace belongs to run {sorted(dirs)}, not {run.name}")
    if not dirs:
        raise PairingError("the trace names no run directory; is it a gap_watch trace of this run?")


def _step_seconds(run: Path) -> float:
    return sum(float(e.get("seconds") or 0) for e in _read_jsonl(run / "events.jsonl"))


def _write(kind: str, ep_id: str, manifest: dict, trace: list[dict], run: Path, videos: dict[str, Path],
           fps: float | None, force: bool) -> Path:
    out = MEDIA / KIND_DIR[kind] / ep_id
    if out.exists():
        if not force:
            raise PairingError(f"{out} exists (pass --force to replace it)")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    try:
        frames = {}
        for camera, src in videos.items():
            frames[camera] = _to_h264(src, out / f"{camera}.mp4", fps)
        manifest["video_frames"] = frames
        for camera, n in frames.items():
            times = (manifest.get("times") or {}).get(camera)
            if times is not None and len(times) != n:
                raise PairingError(f"{camera}.mp4 has {n} frames but the recording logged {len(times)} samples")
        shutil.copytree(run, out / "run")
        (out / "trace.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in trace))
        (out / "episode.json").write_text(json.dumps(manifest, indent=1, default=str))
    except Exception:
        shutil.rmtree(out, ignore_errors=True)
        raise
    return out


def add_sim(recording: Path, run: Path, trace_file: Path | None, max_gap: float, force: bool,
            featured: bool = False) -> Path:
    summary = json.loads((recording / "summary.json").read_text())
    t0 = _recording_t0(summary)
    gap = abs(_run_start(run) - t0)
    if gap > max_gap:
        raise PairingError(f"run {run.name} starts {gap:.0f} s away from recording {recording.name} (limit {max_gap:.0f} s)")
    if _step_seconds(run) > summary["duration_s"] + max_gap:
        raise PairingError(f"run {run.name} has {_step_seconds(run):.0f} s of steps, longer than the {summary['duration_s']} s recording")
    if featured:  # one featured run per kind: the Sim page opens it when nothing is running live
        for other in (MEDIA / KIND_DIR["sim"]).glob("*/episode.json"):
            e = json.loads(other.read_text())
            if e.get("featured") and e.get("id") != recording.name:
                e["featured"] = False
                other.write_text(json.dumps(e, indent=1))
    if trace_file is not None:
        trace = _read_jsonl(trace_file)
        _check_trace(trace, run)
        timing = "exact"
    else:
        trace = _trace_from_events(run, t0, summary.get("label", ""))
        timing = "approximate"
    times: dict[str, list[float]] = {}
    for row in _read_jsonl(recording / "state.jsonl"):
        for camera in row.get("frames", {}):
            times.setdefault(camera, []).append(round(t0 + row["t"], 3))
    videos = {c: recording / f"{c}.mp4" for c in times if (recording / f"{c}.mp4").exists()}
    if not videos:
        raise PairingError(f"no videos in {recording}")
    manifest = {"kind": "sim", "id": recording.name, "label": summary.get("label"), "start": summary.get("start"),
                "duration_s": summary.get("duration_s"), "final_score": summary.get("final_score"),
                "result": _result(run), "cameras": list(videos), "t0": t0, "fps": summary.get("fps") or _video_fps(next(iter(videos.values()))), "times": times, "timing": timing,
                "station": summary.get("station"), "featured": featured,
                "source": {"recording": recording.name, "run": run.name, "trace": trace_file.name if trace_file else None},
                "checks": {"start_gap_s": round(gap, 1), "steps_s": round(_step_seconds(run), 1)}}
    return _write("sim", recording.name, manifest, trace, run, videos, manifest["fps"], force)


def add_real(video: Path, run: Path, trace_file: Path | None, offset: float, ep_id: str | None, force: bool,
             label: str = "") -> Path:
    if trace_file is not None:
        trace = _read_jsonl(trace_file)
        _check_trace(trace, run)
        start = next(e["t"] for e in trace if e.get("event") == "start")
        timing = "exact"
    else:
        start = _run_start(run)
        trace = _trace_from_events(run, start, label)
        timing = "approximate"
    cap = cv2.VideoCapture(str(video))
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30)
    cap.release()
    if _step_seconds(run) > duration + abs(offset) + 30:
        raise PairingError(f"run {run.name} has {_step_seconds(run):.0f} s of steps, longer than the {duration:.0f} s video")
    ep = ep_id or run.name
    manifest = {"kind": "real", "id": ep, "label": label or next((e.get("task") for e in trace if e.get("event") == "start"), ""),
                "start": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start)), "duration_s": round(duration, 1),
                "result": _result(run), "cameras": ["recording"], "t0": start + offset, "fps": None, "times": None, "timing": timing,
                "source": {"video": video.name, "run": run.name, "trace": trace_file.name if trace_file else None},
                "checks": {"offset_s": offset, "steps_s": round(_step_seconds(run), 1)}}
    return _write("real", ep, manifest, trace, run, {"recording": video}, None, force)


def pair_all(episodes: Path, runs: Path, traces: Path | None, max_gap: float, force: bool) -> None:
    """Every recorder episode under `episodes` that has a pick_gap run directory starting within max_gap of it."""
    run_dirs = [r for r in runs.iterdir() if r.is_dir() and (r / "graph.json").exists() and re.match(r"\d{8}-\d{6}$", r.name)]
    trace_of = {}
    for t in (traces.glob("*.jsonl") if traces else []):
        if t.is_symlink():
            continue
        for e in _read_jsonl(t):
            if e.get("event") == "run_directory":
                trace_of[Path(e["path"]).name] = t
    for summary in sorted(episodes.rglob("summary.json")):
        rec = summary.parent
        t0 = _recording_t0(json.loads(summary.read_text()))
        near = [r for r in run_dirs if abs(_run_start(r) - t0) <= max_gap]
        if len(near) != 1:
            print(f"skip {rec.name}: {len(near)} run directories start within {max_gap:.0f} s")
            continue
        try:
            out = add_sim(rec, near[0], trace_of.get(near[0].name), max_gap, force)
            print(f"added {out.relative_to(REPO)}  <- {near[0].name}{' + trace' if near[0].name in trace_of else ''}")
        except PairingError as error:
            print(f"skip {rec.name}: {error}")


@command_line.command
def sim(*, recording: Path | None = None, run: Path | None = None, trace: Path | None = None,
        pair_all_in: Path | None = None, runs: Path | None = None, traces: Path | None = None,
        featured: bool = False, max_gap: float = 5.0, force: bool = False) -> None:
    """Add a sim run: --recording + --run (+ --trace), or --pair-all-in <episodes dir> --runs <run dirs> [--traces]. --featured: the Sim page
    opens this run when nothing runs live."""
    try:
        if pair_all_in is not None:
            if runs is None:
                sys.exit("--pair-all-in needs --runs")
            pair_all(pair_all_in, runs, traces, max_gap, force)
        elif recording is not None and run is not None:
            print("added", add_sim(recording, run, trace, max_gap, force, featured).relative_to(REPO))
        else:
            sys.exit("give --recording and --run, or --pair-all-in and --runs")
    except PairingError as error:
        sys.exit(f"not added: {error}")


@command_line.command
def real(*, video: Path, run: Path, trace: Path | None = None, offset: float = 0.0, id: str | None = None,
         label: str = "", force: bool = False) -> None:
    """Add a real-arm run: --video + --run (+ --trace); --offset = seconds into the run at video time 0 (negative
    when the video starts before the run); --label = the task text when the run directory has none (sort_table)."""
    try:
        print("added", add_real(video, run, trace, offset, id, force, label).relative_to(REPO))
    except PairingError as error:
        sys.exit(f"not added: {error}")


if __name__ == "__main__":
    command_line()
