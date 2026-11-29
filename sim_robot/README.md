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

Run the team agent against it (needs `GEMINI_API_KEY` in `real_robot/.env`):

```sh
(cd ../real_robot && scripts/agent.sh --camera sim_ext --camera sim_wrist "Put every white tissue ball on the table into the bowl.")
```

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
| Table | 1.0 x 1.4 m wooden top with the black rail across it, legs, floor 0.727 m below | Lionel's LiDAR rebuild, `tooling/outputs/3d stray scanner capture/` |
| Tissues (up to 4) | SAM 3D mesh of a real crumpled tissue, scaled to 6.2 x 4.8 x 4.1 cm, 1.5 g, soft: no bounce, squashes in the gripper | `tooling/outputs/mujoco/ball_v1` |
| Bowl | SAM 3D mesh of the ribbed amber bowl, 14.0 x 13.8 x 6.4 cm (`--bowl-model metal` for the steel one) | `tooling/outputs/mujoco/plastic_bowl` |
| `sim_ext` camera | The real tripod camera: 66 cm in front of the base, 16.6 cm up, 23.5 deg down | tape measure + plane fit in the depth image |
| `sim_wrist` camera | On the gripper, as on the real arm | RUA fixture |
| `sim_overview` camera | A wide view for people (not on the real arm) | |

The bowl mesh is visual only: MuJoCo collides convex shapes, so its own hull would be a solid lid. Its collision
is a ring of invisible walls sized to the mesh.

Options for `./sim_tissue.sh`: `--balls N`, `--bowl-model plastic|metal|segmented`, `--ball-model sam3d|soft_sphere`,
`--ball-params '{"scale": 0.65}'`, `--camera <json>` (another external camera pose), `--look <json>` (colours),
`--viewer` (MuJoCo's interactive window; drag objects with double-click + Ctrl-drag).

## For harness authors

The sim is a RUA station: take a lease, enable the arm, use RUA's tools or SDK, as on the real arm. Make camera names
a setting (`sim_ext`, `sim_wrist` here; the real station has its own). The sim-only extras are in `episode.py`
(standard library only): `reset_random(seed, balls)`, `reset(bowl, balls)`, `score()`, `state()`. See
`SIM_INTERFACE.md`. Ground truth is for resetting and scoring, never for the policy.

## Things a policy has to know (they hold on the real arm too)

- **Reach is small.** Pointing straight down at 6 cm or higher, the SO-101 only reaches about x 0.16-0.24 m,
  |y| < 0.12 m (x forward from the base, y to its left).
- **Releasing over the bowl needs a tilted gripper.** The rim is 6.4 cm high and a held tissue hangs ~2.6 cm below
  the tool point, so release ~10 cm up or higher. Straight down tops out at ~8 cm; tilted 30-60 deg away from the base
  (try jaw yaws with `preview_pose`) the arm reaches ~15 cm, but only when the bowl is within ~5 cm of the line
  straight ahead of the base. `reset_random` keeps the bowl there.
- **The gripper is one-sided.** One finger is fixed, the other swings onto it. The tool point sits on the fixed
  finger: aim ~1.4 cm toward the moving finger to centre a tissue between the open fingers.
- **A squashed tissue lets the jaw close almost fully**, so the gripper opening does not tell you whether you hold
  one. Check the wrist camera.
- **The tripod camera sees heights well but distance along x poorly**, and the bowl can hide what is behind it.
  Use `sim_wrist` too.
- **Little room.** Beside the 14 cm bowl, one or two tissues fit inside the reach band.

## Checking it

```sh
uv run --project ../real_robot python checks/physics_check.py
```

Last run (2026-11-29, real table, 0.75-scale tissue): tissue rests still; the gripper lifts it to 54 mm; a tilted
release drops it in the bowl 1 cm from the centre; no bounce on a drop; the bowl slides 65 mm when the jaw pushes it.

`tools/tune_appearance.py` re-matches the colours to real camera pixels (targets in `scene/appearance.json`).

## Files

| Path | What |
|---|---|
| `sim_station.sh`, `sim_tissue.sh` | start the station and the scene (they `cd` into `real_robot/` for its env and assets) |
| `episode.py` | sim-only reset / score / ground-truth state for any harness |
| `scene/tissue_sim.py` | the scene runner (replaces `real_robot/sim/run.py`): objects, table, cameras, scene socket |
| `scene/scene_objects.py` | one class per object model (`MeshTissueBall`, `MeshBowl`, plus primitive versions); add a class to swap in a better model |
| `scene/appearance.py`, `scene/appearance.json` | table geometry and colours, arm colours, background |
| `scene/cameras/real_tripod.json` | the external camera pose |
| `scene/profiles/tissue.toml` | station profile: `real_robot/sim/profiles/single.toml` + gripper force 0.3 / contact dwell 0.6 s (stock values cannot open the simulated jaw) |
| `tools/live_view.py` | read-only page with all cameras, positions and score |
| `tools/recorder.py` | records every episode (one per control lease, any harness): frames, MP4 per camera, state rows, an `index.html` replay |
| `tools/tune_appearance.py` | colour matching against the real captures |
| `checks/physics_check.py` | rest, pick, place, drop and push checks with the real-size objects |

## Not modelled

The tissue's shape change when squashed (it renders unchanged), tissue fibres catching on the fingers, the clear
glass look of the real bowl (rendered from its textured scan), lighting changes in the room, and the clutter on the
real table (laptops, cables).
