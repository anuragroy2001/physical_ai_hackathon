#!/usr/bin/env bash
# Start the RUA station for the real SO-101 with the wrist camera (local mode: no LiveKit needed).
# Camera numbers can change when devices are plugged/unplugged: check with `uv run rua camera-devices`
# and override with WRIST_CAMERA=<device>. Add an overhead camera with OVERHEAD_CAMERA=<device>.
cd "$(dirname "$0")/.."
args=(--local-only-no-remote-cameras --no-recording --camera "wrist=${WRIST_CAMERA:-1}")
[ -n "${OVERHEAD_CAMERA:-}" ] && args+=(--camera "overhead=$OVERHEAD_CAMERA")
exec uv run rua serve "${args[@]}" "$@"
