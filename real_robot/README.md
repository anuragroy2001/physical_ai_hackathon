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

## Layout
- `agent_quickstart.py`: RUA reference agent loop (Gemini Interactions); start customizing here
- `hello_robot.py`: scripted move example
- `sim/`: MuJoCo SO-101 fixture copied from RUA v0.1.11 (Apache-2.0)
- `scripts/robot_assets.py`: fetches checksum-pinned SO-101 assets into `robots/so101/`

## Arm calibration (team arm `5B90101464`)
`arms/5B90101464/` holds the calibration recorded on 2026-11-29 for **our** SO-101 (controller serial `5B90101464`).
On a new laptop, plug in the arm and run `scripts/install_calibration.sh`; `rua so101 list` should then show
`"registered": true`. Do **not** use these files with a different arm: recalibrate with `uv run rua so101 setup`.
If you recalibrate, copy the new files from `~/Library/Application Support/so101-setup/arms/5B90101464/` back here.
