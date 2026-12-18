#!/bin/bash
# Double-click to open the residential orientation-group count page (http://127.0.0.1:5003).
# No API key needed: house crops come from the cached Nearmap z21 tiles. Close this window to stop.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
PYTHON="$ROOT/.venv-macos/bin/python"
[[ -x "$PYTHON" ]] || PYTHON="$(command -v python3)"
( sleep 5; open "http://127.0.0.1:5003" ) &
"$PYTHON" count_residential.py "$@"
