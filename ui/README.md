# ui: live view for graph-as-policy runs

A web page that shows a `real_robot/gap` run (e.g. `pick_gap.py`) the way it executes: the policy graph Gemini
wrote, which node is running, and what the robot sees. Three tabs:

| Page | Left | Right |
|---|---|---|
| **Sim** (`/sim`) | live camera of the running sim (click a thumbnail to switch), the harness frame with SAM 3 boxes in the corner; after the run, its recording with a seek bar; or any recorded run from `media/sim_rollout` (episode picker) | policy graph of that run, following the live run or the video |
| **Real** (`/real`) | a recorded real-arm run from `media/real_video` (episode picker; newest first) | policy graph of that run, following the video |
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

## Recorded runs: media/

`media/sim_rollout/` and `media/real_video/<id>/` hold the runs the pages play: each run's video(s) next to that
run's own graph log, so a video is always shown with the graph that produced it. A run can sit directly in the folder
(`media/sim_rollout/` holds the featured sim run that way) or in a subfolder of its own. `ui/add_episode.py` puts them there and
refuses a pairing that does not hold (run and recording start more than 5 s apart, a trace that names another
run directory, steps longer than the video, a video whose frame count differs from the recorded samples):

```sh
cd real_robot
# sim: every recorder episode with the pick_gap run directory that started with it (+ gap_watch traces)
uv run python ../ui/add_episode.py sim --pair-all-in ../sim_robot/runs/episodes --runs runs --traces ../ui/runs
# real: the video + its run directory (+ trace); --offset = seconds into the run at video time 0
uv run python ../ui/add_episode.py real --video run3.mp4 --run runs/20261130-101500 --trace ../ui/runs/20261130-101450.jsonl
```

Each folder: `<camera>.mp4` (H.264), `trace.jsonl`, `run/` (pick_gap's run directory: graph.json, events.jsonl,
frames), `episode.json` (frame times, result, the pairing checks). A run that was not logged by `gap_watch.py` gets
a trace built from `events.jsonl` with step times summed from the step durations (`"timing": "approximate"`,
`~timing` in the picker). `/sim?ep=<id>` or `/real?ep=<id>&t=60` opens a run at a moment.

## Publish: GitHub Pages

The recorded runs and the 3D page also work without the server, as a static site:

```sh
cd real_robot && uv run python ../ui/build_site.py     # writes ui/_site/ (pages, static/, the runs in media/, api/*.json)
```

Live mode needs the server, so the static copy shows recorded runs only. To publish, commit the contents of
`ui/_site/` to the `gh-pages` branch and set Settings → Pages → Deploy from a branch → `gh-pages` / root (repo admin,
once). The site is then at `https://<owner>.github.io/<repo>/`.

## Files

| Path | What |
|---|---|
| `gap_watch.py` | launcher: runs a gap harness with logging hooks |
| `add_episode.py` | packs a run (video + its graph log) into `media/sim_rollout` or `media/real_video`, checking the pairing |
| `build_site.py` | static copy for GitHub Pages (recorded runs + 3D page, relative paths, no live mode) |
| `server.py` | HTTP server: pages, `/api/trace`, `/api/live`, `/api/episodes`, `/api/episode`, `/media/…` (range requests), camera and run frames |
| `static/index.html`, `app.js`, `style.css` | the Sim and Real pages (one page, mode from the URL) |
| `static/recon.html`, `recon.js`, `recon.css` | the 3D reconstruction page. Presenting: `1` / `2` jump to a section, ← / → switch object, space pauses rotation. three.js comes from jsDelivr, so the page needs internet |
| `static/recon/`, `build_recon_assets.py` | the web copies it loads (GLB scene, object meshes, H.264 videos, ~23 MB); rebuild with `tooling/.venv/bin/python ui/build_recon_assets.py .` |
