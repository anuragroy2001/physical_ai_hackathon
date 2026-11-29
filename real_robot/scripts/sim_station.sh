#!/usr/bin/env bash
# Terminal 1: simulated RUA station (no hardware needed)
cd "$(dirname "$0")/.."
exec uv run rua serve --local-only-no-remote-cameras \
  --profile "$PWD/sim/profiles/single.toml" \
  --work-directory /tmp/hebbian-station "$@"
