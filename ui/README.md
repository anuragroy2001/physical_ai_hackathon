# ui: live view for graph-as-policy runs

A web page that shows a `real_robot/gap` run (e.g. `pick_gap.py`) the way it executes: the policy graph Gemini
wrote, which node is running, and what the robot sees. Three tabs:

| Page | Left | Right |
|---|---|---|
| **Sim** (`/sim`) | live camera of the running sim (click a thumbnail to switch), the harness frame with SAM 3 boxes in the corner; after the run, its recording with a seek bar | policy graph, following the live run or the recording |
| **Real** (`/real`) | recording of a real-arm run, the harness frame in the corner | policy graph, following the video's clock |
| **3D reconstruction** (`/recon`) | 1. iPhone LiDAR scan video → fused table scene (three.js, drag to orbit) | 2. per object: Orbbec + SAM 3 → SAM 3D mesh → MuJoCo asset |

In the graph each node is a block: blue = perception, green = action. The running node glows; a finished step
flashes green (found / picked / ...) or red (missed / not_found / ...). Green routes are success outcomes, red
are failures; routes that were taken are drawn thick, the latest one animated. The run ends on a `✓` or `✕` node.

## Run it

```sh
cd real_robot
uv run python ../ui/server.py                                   # http://127.0.0.1:8900/
uv run python ../ui/gap_watch.py pick_gap.py "Put every tissue in the bowl."   # in a second terminal
```

`server.py` is read-only (no lease): it polls the station's cameras and arm state, reads the newest trace in
`ui/runs/`, and on the sim also the ground-truth scene (`sim_robot/episode.py`). Point it at another station with
`HEBBIAN_STATION_URL` / `HEBBIAN_MEDIA_SERVER` (and `HEBBIAN_SIM_DIR` for the sim scene).

`gap_watch.py` runs any `gap` harness script unchanged and writes `ui/runs/<time>.jsonl`: the Gemini planning call
(time, thought summary, the graph), each step's start and end, camera frames, raw SAM 3 detections, the visual
servo's trace and arm moves. Hooks are best effort: one that no longer fits is skipped with a warning. Options go
before the script: `--no-thoughts` sends Gemini exactly what the harness sends, `--trace PATH` picks the file.

Recording: with `sim_robot/tools/recorder.py` running on the same station, the Sim page switches to the run's
recording when the run ends (**● live / ▶ recording** above the video). The graph then follows the video: drag the
seek bar and it shows that moment. The recorder writes H.264 so browsers can play it, and puts `t0`, `fps` and
`station` in `summary.json`; the server matches a trace to the recording on the same station with the most time
overlap, and maps each video frame to the wall time it was taken (frames are not evenly spaced).

Replay: the graph card's **replay** button plays a finished run back in about 45 s; `/sim?at=120` shows the run as
it was 120 s in. `server.py --trace FILE` serves an older trace, `--run DIR` a `pick_gap` run directory without one.

## Real page input

Put a real run in `ui/real_input/` (not in git; `--real-dir` picks another folder):

```
ui/real_input/
  recording.mp4    the video (.mp4 / .webm / .mov, H.264 for browsers)
  trace.jsonl      gap_watch's trace of the run: timed, so the graph follows the video
  run/             or pick_gap's runs/<time>/ (graph.json, events.jsonl, frames): untimed; also gives the corner frames
  meta.json        optional: {"offset_s": 12.5} = seconds into the trace at video time 0
```

`/real?t=60` opens the video at 60 s. The page lists what is missing when the folder is incomplete.

## Files

| Path | What |
|---|---|
| `gap_watch.py` | launcher: runs a gap harness with logging hooks |
| `server.py` | HTTP server: pages, `/api/trace`, `/api/live`, `/api/real`, camera frames, run frames, video with range requests |
| `static/index.html`, `app.js`, `style.css` | the Sim and Real pages (one page, mode from the URL) |
| `static/recon.html`, `recon.js`, `recon.css` | the 3D reconstruction page. Presenting: `1` / `2` jump to a section, ← / → switch object, space pauses rotation. three.js comes from jsDelivr, so the page needs internet |
| `static/recon/`, `build_recon_assets.py` | the web copies it loads (GLB scene, object meshes, H.264 videos, ~23 MB); rebuild with `tooling/.venv/bin/python ui/build_recon_assets.py .` |
