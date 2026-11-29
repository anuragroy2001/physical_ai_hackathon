# Plugging a harness into the tissue sim

The sim is a **RUA station** (rua 0.1.11), the same API the real SO-101 serves. A harness that runs on
the real arm runs on the sim unchanged, and the reverse. Nothing in the sim knows about any harness.

```
 any harness ──(RUA station API: StationClient / RobotTools / CLI)──► station ──► MuJoCo (sim)  or  real SO-101
      └──(sim only, optional: scene socket)──► reset / score / ground truth
```

## 1. Robot: the RUA station (same as the real arm)

- Start (from `sim_robot/`): `./sim_station.sh` then `./sim_tissue.sh` (station on http://127.0.0.1:8792;
  clients follow `HEBBIAN_STATION_URL` / `--server` if you move it).
- Cameras: `sim_ext` (external; the measured tripod camera pose, `scene/cameras/real_tripod.json`), `sim_wrist`, `sim_overview` (humans only). On the real station use its own
  names (`uv run hebbian-rua camera list` from `real_robot/`), so make camera names a harness setting.
- Arm: the station's single arm (`resolve_arm_name(None)`), profile `so101-mujoco-tissue` = sim-only SO-101
  with the soft-gripper + wrist-camera assembly (`sim_robot/scene/profiles/tissue.toml`).
- Take a lease (`station.holding_lease(...)`), enable the arm, then use RUA's tools or SDK calls. Release
  the lease when done; only one controller at a time.

## 2. Scene: sim only, optional

`sim_robot/episode.py` (stdlib only; work dir from `HEBBIAN_SIM_DIR`, default `/tmp/hebbian-station`): `reset_random(seed, balls)`, `reset_sort(seed, tissues, blocks)` (two-bin scene), `reset(bowl, balls, bowl_2=None, blocks=None)`, `score()` (`in_bowl`, `balls`; two-bin scenes add `blocks_in_bowl_2`, `blocks`, `wrong_bowl`), `state()`.
Or speak the socket directly: `/tmp/hebbian-station/scene.ctl.sock`, one JSON object per line:

| Request | Reply |
|---|---|
| `{"op": "state"}` | `balls` [[x, y, z]...], `ball_radius`, `ball_size_m` [x, y, z] (mesh tissues), `bowl` {centre, radius, height, model}, `blocks`, `block_size_m`, `bowl_2` (null without `--bowl-2-model`), `jaw`, `contacts`, `ext_camera` (K, R_wc, centre) |
| `{"op": "reset", "bowl": [x, y], "balls": [[x, y], ...], "bowl_2": [x, y], "blocks": [[x, y], ...]}` | same as state, after placing (the last two optional) |

Ground truth is for resetting and scoring only; a harness that reads it is not testing what the real arm can do.

## 3. What can be swapped without touching the harness

- Object models: `--ball-model` / `--bowl-model` (classes in `sim_robot/scene/scene_objects.py`).
- External camera pose: `--camera <json>` (pos + target or xyaxes, fovy).
- Table, lighting, colours, wrist-camera tilt, contact solver: `--env <json>` (`scene/environment.json` format).
- Task layout (where resets put things): `scene/task.json`.
- Sim -> real: point the harness at the real station and turn off the scene hooks.

The team agent (`real_robot/scripts/agent.sh`) runs against it unchanged.

## 4. Optional: show your harness's thinking in the live view

`tools/live_view.py` reads `sim_robot/runs/agent_trace/latest.jsonl` (a symlink to the current run) and shows the
agent's status, thoughts, plan, notes and recent tool calls. `tools/agent_watch.py` writes it for the official
agent; any harness can write the same file. One JSON object per line, all fields optional except `t` and `event`:

| event | fields |
|---|---|
| `start` | `task` |
| `model_request` | `turn`, `model` |
| `model_response` | `turn`, `seconds`, `steps`: list of `{"type": "thought"\|"text", "text"}` or `{"type": "call", "name", "arguments"}` |
| `tools_start` | `turn`, `calls`: list of `{"name", "arguments"}` |
| `tools_done` | `turn`, `seconds`, `results`: list of `{"name", "error", "text"}`, `plan`, `notes` |
| `model_error` | `turn`, `error` |
| `end` | |

`t` is Unix time in seconds; the page shows "waiting for the model N s" while the last event is `model_request`.
