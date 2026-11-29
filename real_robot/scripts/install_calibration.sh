#!/usr/bin/env bash
# Install this repo's SO-101 calibration(s) where the RUA station looks for them.
# Only valid for the physical arm whose controller serial matches the folder name.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -n "${SO101_SETUP_DIRECTORY:-}" ]; then
  DEST="$SO101_SETUP_DIRECTORY/arms"
elif [ "$(uname)" = Darwin ]; then
  DEST="$HOME/Library/Application Support/so101-setup/arms"
else
  # rua reads the Linux registry from the config directory, not the data directory.
  DEST="${XDG_CONFIG_HOME:-$HOME/.config}/so101-setup/arms"
fi
for arm in arms/*/; do
  serial="$(basename "$arm")"
  if [ -e "$DEST/$serial" ]; then
    echo "skip $serial: already installed at $DEST/$serial (remove it first to replace)"; continue
  fi
  mkdir -p "$DEST/$serial" && cp "$arm"setup.toml "$arm"calibration.json "$DEST/$serial/"
  echo "installed $serial -> $DEST/$serial"
done
uv run rua so101 list
