# Hebbian Hackathon: RUA + Gemini 4 (`real_robot/`)

Run all commands below from this `real_robot/` directory.

Robot-use agent built on [Hebbian RUA](https://github.com/Hebbian-Robotics/rua) (`hebbian-rua==0.1.11`)
and Google Gemini 4. Managed with **uv**. No Rust toolchain needed (prebuilt wheel).

## Setup
```sh
uv sync
cp .env.example .env   # then set GEMINI_API_KEY=...
```

## Run in simulation (3 terminals)
```sh
scripts/sim_station.sh                  # 1. station on http://127.0.0.1:8792
scripts/sim_mujoco.sh                   # 2. MuJoCo SO-101 (after "plant sockets are ready")
uv run python hello_robot.py            # 3a. scripted smoke test
scripts/agent.sh "Describe the robot state, then wave hello"   # 3b. Gemini agent
```
Default model is `gemini-4-carbon` (the hackathon model). Override with `GEMINI_MODEL=gemini-4-hydrogen` etc.
See `uv run agent_quickstart.py --help` for camera/arm options.

## Real SO-101 arm
```sh
scripts/install_calibration.sh   # once per laptop
scripts/real_station.sh          # station + wrist camera; snapshot: curl http://127.0.0.1:8792/cameras/wrist -o wrist.jpg
uv run python hello_robot.py     # slow test move -> back to rest -> torque off
```
Follow the RUA [getting-started guide](https://github.com/Hebbian-Robotics/rua/blob/v0.1.11/docs/getting-started.md),
then run `scripts/agent.sh --camera wrist "..."` against the real station.

## Live viewer
```sh
scripts/viewer.sh                # http://127.0.0.1:8790, for the station on the default port
```
A browser page that shows the arm's pose in 3D, each joint's measured and commanded angle
over time, and every station camera. It is read-only: it forwards the station's `/state`
and `/cameras` GET routes and nothing that can move the arm. Start the station first.
`--station http://127.0.0.1:8899` points it at a station on another port, and
`--host 0.0.0.0` lets teammates on the same network watch.

## Table sorter: Gemini decides useful vs rubbish

An overhead camera sees the table. SAM 3 finds the items and the two bins, Gemini labels
each item useful or rubbish (with a reason) from its crop, and the arm picks each one
straight down and drops it in its bin: glass bowl = useful, colander = rubbish. Gemini
also writes the skill graph from the instruction. Tested: detection and classification on
a real overhead frame; every pick and place move in MuJoCo. Not yet run on the real arm.

```
locate_bins → find_item → pick_item → place_item → verify_sorted ─┐
                  ▲  none_left → success   └ missed/unreachable ─┤
                  └──────────────────────────────────────────────┘
```

**Layout (the arm can only point straight down 10-25 cm from its base axis):**
items 10-25 cm from the middle of the base, spread out, not touching; bins on the left
and right about 20-25 cm out; overhead camera pointing straight down, seeing the base,
the items and both bins.

**1. Station with both cameras** (device numbers from `uv run rua camera-devices`):
```sh
WRIST_CAMERA=1 OVERHEAD_CAMERA=2 scripts/real_station.sh
scripts/viewer.sh        # optional, http://127.0.0.1:8790
```
**2. Calibrate the overhead camera (once per camera position).** Lay an A4 sheet flat,
long side pointing away from the arm, centred on its forward line, nothing pale touching
it. Measure the base axis to the sheet's near edge, then:
```sh
uv run python calibrate_a4.py --near-cm 12 --arm-side right
```
Open `calibration-check.jpg`: the red cross must sit on the middle of the base, the red
arrow point where the arm faces, the blue arrow to the arm's left. Remove the sheet. If
the sheet is not found, read its corners off `calibration-frame.jpg` and pass
`--pixels "u,v u,v u,v u,v"` (near-left, near-right, far-right, far-left).

**3. Check what it sees, without moving:**
```sh
uv run python sort_table.py --look-only
```
Check the overlay in `runs/sort-*/`: both bins outlined, every item labelled with a
sensible position in cm.

**4. Sort:**
```sh
uv run python sort_table.py "Tidy the table: keep the useful things, bin the rubbish."
```
Options: `--item "PROMPT=useful|rubbish@GRASP_CM"` (repeatable) for other objects,
`--useful-bin`/`--rubbish-bin` for other containers, `--criteria "..."` to steer Gemini,
`--classify fixed --graph default` to run without Gemini, `--plan-only` to print the graph.

## Graph-as-policy ball thrower
Gemini turns a spoken instruction into a graph of local skills, and that is all it does.
A local executor walks the graph. SAM 3 and table geometry judge the camera frames, and
the throw is a fixed local motion, so no language model sits in the perception or
motion path.

```
locate_bin → load_ball → throw → judge_landing ─ in ──→ verify_in_bin → success
                 ▲                    │ miss / unclear        │ rejected
                 └──── adjust_aim ←───┴───────────────────────┘
                           └ exhausted → failure
```

| Part | Does | Runs on |
|---|---|---|
| Planner | Writes the skill graph from the instruction | Gemini 4 |
| Executor | Walks the graph, stops on robot faults | local |
| Perception | Finds the bin and the new ball, measures the miss in cm | SAM 3 on the GPU |
| Aim | Rescales swing speed and heading from the measured miss | local arithmetic |
| Motion | Swing and timed release through the RUA station | local, RUA |

Setup, on the real arm (clear the space in front of, above and behind it first):

1. Mount a fixed camera that sees the bin and the landing area, as close to straight
   overhead as you can. A sideways view misplaces a tall bin (7 cm for a 10 cm bin in
   our test). `rua status` lists the station's camera names.
2. Calibrate the camera to the table. Lay an A4 sheet lengthwise in front of the arm
   and click its corners; see `calibrate_table.py --help` for the layout.
   ```sh
   uv run python calibrate_table.py --camera overhead
   ```
3. Calibrate the release. Tune `--release-seconds` until the ball leaves forward and
   slightly up; the probe prints the matching `--release-offset`.
   ```sh
   uv run python throw_probe.py --speed 1.0 --load-seconds 4
   uv run python throw_probe.py --speed 2.5 --repeat 5 --load-seconds 4
   ```
4. Run it. The prompts are plain descriptions SAM 3 segments by.
   ```sh
   uv run python throw_gap.py "Land a ball in the bin. Give up after six throws." \
       --camera overhead --bin-prompt "blue box" --ball-prompt "tissue ball" \
       --release-offset 0.0
   ```

Other modes:
- `--plan-only` prints the graph Gemini writes without touching a robot.
- `--graph default --perception scripted --scripted-landings short,long,in --camera sim_overview`
  is a dry run in simulation with no model or API key.
- `--perception gemini` has Gemini judge the frames instead (slower: 4 to 17 s a call).

A graph that fails validation is sent back to Gemini once for repair, then replaced by
the built-in default. Each run saves its graph (JSON and Mermaid), events, camera frames
and annotated SAM 3 overlays under `runs/`. SAM 3 loads from the Hugging Face cache
(`facebook/sam3`, a gated model) and needs about 2 GB of GPU memory.

## Layout
- `throw_gap.py`: graph-as-policy thrower entry point
- `gap/graph.py`: graph schema, validation and executor
- `gap/skills.py`: the six skills, aim correction and the default graph
- `gap/vision.py`: SAM 3 detection, camera-to-table calibration and landing geometry
- `gap/perception.py`: Gemini planner prompt, result types, and scripted and Gemini stand-ins for vision
- `calibrate_table.py`: click four known table points to calibrate the scene camera
- `gap/throwing.py`: the swing-and-release motion
- `throw_probe.py`: measures and calibrates the throw on its own
- `agent_quickstart.py`: RUA reference agent loop (Gemini Interactions); start customizing here
- `hello_robot.py`: scripted move example
- `viewer.py`, `viewer.html`: live browser view of the arm and cameras
- `sim/`: MuJoCo SO-101 fixture copied from RUA v0.1.11 (Apache-2.0)
- `scripts/robot_assets.py`: fetches checksum-pinned SO-101 assets into `robots/so101/`

## Arm calibration (team arm `5B90101464`)
`arms/5B90101464/` holds the calibration recorded on 2026-11-29 for **our** SO-101 (controller serial `5B90101464`).
On a new laptop, plug in the arm and run `scripts/install_calibration.sh`; `rua so101 list` should then show
`"registered": true`. Do **not** use these files with a different arm: recalibrate with `uv run rua so101 setup`.
If you recalibrate, copy the new files from `~/Library/Application Support/so101-setup/arms/5B90101464/` back here.
