# sim_robot: the tissue-ball task in simulation

A MuJoCo copy of the hackathon cell: the SO-101 picks crumpled tissues off the table and drops them into a bowl;
tissue and bowl positions change every run. It runs as a normal **RUA station**, the same API as the real arm, so
the team's agent (`real_robot/scripts/agent.sh`) or any other harness drives it without changes.

It reuses `real_robot/`'s uv env (`hebbian-rua==0.1.11`), its copy of the RUA MuJoCo fixture (`real_robot/sim`) and
its SO-101 assets: nothing extra to install. Run everything below from `sim_robot/`.

## Quick start

```sh
./sim_station.sh                                           # terminal 1: station on http://127.0.0.1:8792
./sim_tissue.sh                                            # terminal 2: the scene (after "plant sockets are ready")
uv run --project ../real_robot python tools/live_view.py   # terminal 3: watch at http://127.0.0.1:8800/
uv run --project ../real_robot python tools/recorder.py    # terminal 4: record every episode to runs/episodes/
```

Run the team agent against it (needs `GEMINI_API_KEY` in `real_robot/.env`). `tools/agent_watch.py` runs the
same official agent (`real_robot/agent_quickstart.py`, unchanged, same arguments) and also logs what it is
thinking, so the live view can show it while you wait:

```sh
uv run --project ../real_robot python tools/agent_watch.py --camera sim_ext --camera sim_wrist "Put every white tissue ball on the table into the bowl."
(cd ../real_robot && scripts/agent.sh --camera sim_ext --camera sim_wrist "Put every white tissue ball on the table into the bowl.")   # same agent, no trace
```

The live view (http://127.0.0.1:8800/) then shows, next to the cameras: the agent's status ("waiting for Gemini
37 s", "running action_sequence"), its thought summaries and text, its plan and notes, and recent tool calls
with results. The trace is also saved in `runs/agent_trace/<time>.jsonl`.

New random layout between runs (sim only):

```sh
uv run --project ../real_robot python -c "import episode; print(episode.reset_random(seed=1))"
```

Only one station can use port 8792 (the real arm's station uses it too). To run a second one, give it other
ports and point clients at them:

```sh
HEBBIAN_SIM_DIR=/tmp/sim2 ./sim_station.sh --http-address 127.0.0.1:8796 --media-address 127.0.0.1:8797
HEBBIAN_SIM_DIR=/tmp/sim2 ./sim_tissue.sh
export HEBBIAN_STATION_URL=http://127.0.0.1:8796 HEBBIAN_MEDIA_SERVER=http://127.0.0.1:8797 HEBBIAN_SIM_DIR=/tmp/sim2
```

## What is in the scene

| Thing | Model | Source |
|---|---|---|
| Arm | RUA's SO-101 with the soft gripper and wrist camera, coloured like the real one (white prints, black motors) | RUA fixture; colours tuned to real camera pixels |
| Table | 1.0 x 1.4 m wooden top (light generated wood grain, no reflection) with the black rail across it, legs, floor 0.727 m below | Lionel's LiDAR rebuild, `tooling/outputs/3d stray scanner capture/` |
| Tissues (up to 4) | SAM 3D mesh of a real crumpled tissue, scaled to 4.5 x 3.5 x 3.0 cm (real ones are 4-5 cm), 1.5 g, soft: no bounce, squashes in the gripper | `tooling/outputs/mujoco/ball_v1` |
| Bowl | SAM 3D mesh of the ribbed amber bowl, 14.0 x 13.8 x 6.4 cm, rendered partly transparent so the table shows through as on the real one (`--bowl-model metal` for the steel one, scaled to 11.3 x 12.9 x 5.4 cm) | `tooling/outputs/mujoco/plastic_bowl`, `metal_bowl` |
| Wooden block (`--blocks N`) | SAM 3D mesh of the wooden cube scaled to 3 cm, 16 g, light pine tint, rigid | `tooling/outputs/mujoco/wooden_cube` |
| Second bowl (`--bowl-2-model`) | any bowl model as `bowl_2`, for the two-bin sorting task below | |
| `sim_ext` camera | The real tripod camera: 66 cm in front of the base, 16.6 cm up, 23.5 deg down | tape measure + plane fit in the depth image |
| `sim_wrist` camera | On the gripper, as on the real arm | RUA fixture |
| `sim_overview` camera | A wide view for people (not on the real arm) | |
| `sim_overhead` camera (`--overhead`) | Straight down from 55 cm, for the team's table sorter (not a measured pose) | `scene/cameras/overhead.json` |

Lighting is configurable in `scene/environment.json` (`lighting`): a shadow-casting ceiling key light, a fill
light, window light from the side, the camera headlight, the shadow resolution and the background. After changing
lights, run `tools/tune_colours.py` so the colours match the real camera pixels again.

Two more sections there: `wrist_camera.pitch_up_deg` tilts the wrist camera from the model's mount (0 matches the
real arm: the fingertip point then projects to (0.49, 0.60) at the wrist-only harness's fine-servo pose, against its
real-arm `--grasp-pixel 0.51,0.60`), and `solver.noslip_iterations` gives the gripper static friction (MuJoCo's
soft contacts otherwise let the 1.5 g tissue creep out of a closed jaw during a slow lift). `solver.arena_mb` sizes
MuJoCo's contact memory (two bowls and a block overflowed the default). The gripper force is the station profile's
`[gripper] force_fraction` in `scene/profiles/tissue.toml` (0.5: at 0.3 the jaw stopped on the tissue without
gripping, at 0.7 it squashed it flat).

The bowl mesh is visual only: MuJoCo collides convex shapes, so its own hull would be a solid lid. Its collision
is a ring of invisible walls sized to the mesh.

Options for `./sim_tissue.sh`: `--balls N`, `--bowl-model plastic|metal|segmented`, `--ball-model sam3d|soft_sphere`,
`--blocks N`, `--bowl-2-model plastic|metal`, `--overhead`,
`--ball-params '{"scale": 0.65}'`, `--camera <json>` (another external camera pose), `--env <json>` (table, lighting, colours),
`--viewer` (MuJoCo's interactive window; drag objects with double-click + Ctrl-drag).

## Two-bin table sorting (the team's sort_table.py)

"Tidy the table: put the useful things in the yellow bowl and the rubbish in the metal rubbish bin." Tissues are
rubbish (metal bin, `bowl`, on the arm's right), the wooden block is useful (yellow bowl, `bowl_2`, on its left, where
the real arm's taught useful bin is):

```sh
./sim_tissue.sh --balls 2 --blocks 1 --bowl-model metal --bowl-2-model plastic --overhead
uv run --project ../real_robot python -c "import episode; print(episode.reset_sort(seed=43))"
uv run --project ../real_robot python tools/sim_calibration.py --out runs/sim_calibration.json
```

`episode.reset_sort` lays it out from `scene/task.json` (`layout_two_bowls`): bins left and right 20-25 cm out,
items 16-25 cm out within +-30 deg, kept out of the strip the folded arm hides from the overhead camera.
`tools/sim_calibration.py` writes sort_table's `calibration.json` by projecting the sim camera exactly (no A4 sheet;
2-10 mm against ground truth). Then run `real_robot/sort_table.py --camera sim_overhead --calibration
runs/sim_calibration.json`. `episode.score()` adds `blocks_in_bowl_2` and `wrong_bowl`.

What made it work in the sim (2026-11-29, `media/sim_rollout/`: both tissues in the metal bin, the block in the yellow
bowl, the sorter reported success itself): SAM 3 prompts "crumpled paper ball" (tissue; "tissue ball" scores 0 from
above), "small wooden cube", "yellow bowl", "stainless steel bowl" ("colander" scores 0), `--item-threshold 0.3`;
`--holding-opening 0` (a held tissue reads 0.001-0.004, an empty closed jaw 0.012); and the grasp shifted 1.4 cm
toward the moving finger (sort_table assumes the tool point is between the fingertips; see below).

## Swapping parts

Each part has one place to change, and nothing else needs to know:

| Part | How to swap | Who notices |
|---|---|---|
| Harness | anything that speaks the RUA station API (`agent.sh`, your own loop); `tools/agent_watch.py` adds a thinking trace to the official agent | nobody: the sim does not know which harness runs |
| Tissue / block / bowl model | add a class to `scene/scene_objects.py` (`SceneObject` contract), register it in `BALLS` / `BLOCKS` / `BOWLS`, pick it with `--ball-model` / `--block-model` / `--bowl-model` | nobody: harnesses and `episode.py` read sizes from the scene |
| Table, lighting, colours | edit `scene/environment.json` or pass `--env other.json` | nobody |
| External / overhead camera | `--camera <json>`, `scene/cameras/overhead.json` | harnesses see a different image; rerun `tools/sim_calibration.py` |
| Task layout | edit `scene/task.json` | `episode.reset_random`, `episode.reset_sort` and parking |

## For harness authors

The sim is a RUA station: take a lease, enable the arm, use RUA's tools or SDK, as on the real arm. Make camera names
a setting (`sim_ext`, `sim_wrist` here; the real station has its own). The sim-only extras are in `episode.py`
(standard library only): `reset_random(seed, balls)`, `reset_sort(seed, tissues, blocks)`, `reset(bowl, balls)`,
`score()`, `state()`. See
`SIM_INTERFACE.md`. Ground truth is for resetting and scoring, never for the policy.

## Things a policy has to know (they hold on the real arm too)

- **Reach is small.** Pointing straight down at 6 cm or higher, the SO-101 only reaches about x 0.16-0.24 m,
  |y| < 0.12 m (x forward from the base, y to its left).
- **Releasing over the bowl needs a tilted gripper.** The rim is 6.4 cm high and a held tissue hangs ~2.6 cm below
  the tool point, so release ~10 cm up or higher. Straight down tops out at ~8 cm; tilted 30-60 deg away from the base
  the arm reaches 13-15 cm anywhere 0.17-0.23 m out and 0-40 deg to either side. Off the line straight ahead the
  tilted jaw's yaw turns with the heading and the exact radial tilt is missed by a few degrees, so search yaws
  relative to the heading and accept ~0.15 rad orientation error (`checks/physics_check.py release_pose`; an absolute
  15-degree yaw grid made only bowls straight ahead look reachable).
- **The gripper is one-sided.** One finger is fixed, the other swings onto it. The tool point sits on the fixed
  finger: aim ~1.4 cm toward the moving finger to centre an object (grasp test: 3 cm block 0/3 at 0, 3/3 at 0.7 and
  1.4 cm). `real_robot/gap/sort.py` assumes the tool point is between the fingertips; the real station uses the same
  arm model, so check this on the real arm.
- **A squashed tissue lets the jaw close almost fully**, so the gripper opening does not tell you whether you hold
  one (held 0.001-0.004, empty 0.012). Check the wrist camera. White fingers can also pass for a white object in
  SAM 3, and a tissue inside the metal bin is hard to see from above, so vision checks give false results too.
- **The folded rest pose lies on the table in front of the base** (tool at x 0.16 m) and hides that strip from an
  overhead camera.
- **The tripod camera sees heights well but distance along x poorly**, and the bowl can hide what is behind it.
  Use `sim_wrist` too.
- **Little room.** Beside the 14 cm bowl, one or two tissues fit inside the reach band.

## Checking it

```sh
uv run --project ../real_robot python checks/physics_check.py
```

Last run (2026-11-29 late, gripper force 0.5, three runs): the first pick on a freshly started sim pressed the tissue
flat instead of lifting it (an intermittent first-pick miss, cause not found); the next two runs lifted it to 59 mm,
still held it at 13 cm right before release, dropped it in the bowl 3.3 cm from the centre; a drop does not bounce (it
lands on its side, origin at 17 mm, table contacts only); the bowl slides 64-65 mm when the jaw pushes it.

`tools/tune_colours.py` re-matches the table and arm colours to real camera pixels (targets in `scene/environment.json`).

## Files

| Path | What |
|---|---|
| `sim_station.sh`, `sim_tissue.sh` | start the station and the scene (they `cd` into `real_robot/` for its env and assets) |
| `episode.py` | sim-only reset / score / ground-truth state for any harness |
| `scene/tissue_sim.py` | the scene runner (replaces `real_robot/sim/run.py`): objects, table, cameras, scene socket |
| `scene/scene_objects.py` | one class per object model (`MeshTissueBall`, `MeshBowl`, plus primitive versions); add a class to swap in a better model |
| `scene/environment.py`, `scene/environment.json` | the cell: `table` (geometry, colour), `lighting` (lights, shadows, background), `colours` (arm colours and their real-pixel targets), `wrist_camera` (tilt), `solver` (noslip) |
| `scene/task.json` | task layouts (`layout`, `layout_two_bowls` with its keepout) and where unused objects park |
| `scene/cameras/real_tripod.json`, `scene/cameras/overhead.json` | the external and the optional overhead camera poses |
| `scene/profiles/tissue.toml` | station profile: `real_robot/sim/profiles/single.toml` + gripper force 0.3 / contact dwell 0.6 s (stock values cannot open the simulated jaw) |
| `tools/live_view.py` | read-only page with all cameras, positions and score, plus the agent's thinking when run via `agent_watch.py` |
| `tools/agent_watch.py` | runs the official agent unchanged and logs its thoughts, text, plan, notes and tool calls for the live view |
| `tools/recorder.py` | records every episode (one per control lease, any harness): frames, MP4 per camera, state rows, an `index.html` replay |
| `tools/tune_colours.py` | colour matching against the real captures |
| `tools/sim_calibration.py` | sort_table's `calibration.json` for a sim camera, computed exactly |
| `checks/physics_check.py` | rest, pick, place, drop and push checks with the real-size objects; `release_pose` |

## Not modelled

The tissue's shape change when squashed (it renders unchanged), tissue fibres catching on the fingers, the clear
glass look of the real bowl (approximated by a tinted, partly transparent scan), lighting changes in the room, and the
clutter on the real table (laptops, cables). Grip is idealised: with noslip a held tissue does not slip at all until
the grip gives. A finger closing inside the bowl rim kicks the bowl harder than a real one would (it can jump a few
cm), so keep the open moving finger outside the rim.
