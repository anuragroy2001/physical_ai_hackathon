#!/usr/bin/env bash
# Terminal 3: run the Gemini 4 robot-use agent. Usage: scripts/agent.sh "Wave hello"
# Override the model with GEMINI_MODEL=gemini-4-hydrogen scripts/agent.sh "..."
cd "$(dirname "$0")/.."
exec uv run --env-file .env agent_quickstart.py --provider gemini \
  --model "${GEMINI_MODEL:-gemini-4-carbon}" "$@"
