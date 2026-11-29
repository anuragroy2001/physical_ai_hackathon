#!/usr/bin/env bash
# Terminal 2: MuJoCo plant (start after the station logs "Simulator plant sockets are ready")
cd "$(dirname "$0")/.."
uv run python scripts/robot_assets.py > /dev/null   # fetch pinned SO-101 assets once
cd sim && exec uv run python run.py --socket-directory /tmp/hebbian-station "$@"
