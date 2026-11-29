#!/usr/bin/env bash
# Terminal 1: simulated RUA station with the tissue profile (as real_robot/scripts/sim_station.sh otherwise).
# Runs from real_robot/ (its uv env and the SO-101 assets live there). Extra args go to `rua serve`.
# A second station next to a running one: HEBBIAN_SIM_DIR=/tmp/other ./sim_station.sh
#   --http-address 127.0.0.1:8794 --media-address 127.0.0.1:8795, and point clients at it with
#   HEBBIAN_STATION_URL=http://127.0.0.1:8794 HEBBIAN_MEDIA_SERVER=http://127.0.0.1:8795.
SIM="$(cd "$(dirname "$0")" && pwd)"
cd "$SIM/../real_robot"
exec uv run rua serve --local-only-no-remote-cameras \
  --profile "$SIM/scene/profiles/tissue.toml" \
  --work-directory "${HEBBIAN_SIM_DIR:-/tmp/hebbian-station}" "$@"
