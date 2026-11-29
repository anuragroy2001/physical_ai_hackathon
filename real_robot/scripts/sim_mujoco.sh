#!/usr/bin/env bash
# Terminal 2: MuJoCo plant (start after the station logs "Simulator plant sockets are ready")
cd "$(dirname "$0")/.."
# The fixture defaults to OSMesa, which this machine lacks; EGL renders on its GPU.
export MUJOCO_GL="${MUJOCO_GL:-egl}"
uv run python scripts/robot_assets.py > /dev/null   # fetch pinned SO-101 assets once
cd sim && exec uv run python run.py --socket-directory /tmp/hebbian-station "$@"
