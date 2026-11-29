#!/usr/bin/env bash
# Terminal 2: MuJoCo tissue-ball scene (start after the station logs "plant sockets are ready").
# Extra args go to tissue_sim.py: --viewer (interactive MuJoCo window), --balls N, --camera <json>,
# --ball-model/--bowl-model, --ball-params '{...}'. Uses real_robot's uv env and its copy of the RUA fixture.
SIM="$(cd "$(dirname "$0")" && pwd)"
cd "$SIM/../real_robot"
# Linux boxes without OSMesa need EGL (as in scripts/sim_mujoco.sh); macOS uses its own GL.
[ "$(uname)" = "Linux" ] && export MUJOCO_GL="${MUJOCO_GL:-egl}"
uv run python scripts/robot_assets.py > /dev/null   # fetch pinned SO-101 assets once
# --viewer opens MuJoCo's interactive window; on macOS that must run under mjpython.
PY=python
[[ "$(uname)" = "Darwin" && " $* " == *" --viewer "* ]] && PY=mjpython
exec uv run $PY "$SIM/scene/tissue_sim.py" "${HEBBIAN_SIM_DIR:-/tmp/hebbian-station}" "$@"
