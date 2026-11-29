#!/usr/bin/env bash
# Live browser view of the arm and cameras: http://127.0.0.1:8790 (read-only, cannot move the arm).
# Start the station first. For a station on another port: scripts/viewer.sh --station http://127.0.0.1:8899
cd "$(dirname "$0")/.."
exec uv run python viewer.py "$@"
