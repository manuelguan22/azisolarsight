#!/bin/bash
# Double-click to open the commercial per-array truth page (http://127.0.0.1:5002).
# The API key is only needed for "Rescan (R)"; it is asked here, kept in this Terminal session only,
# never written to disk. Close this window (or press Ctrl+C) to stop the page.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
PYTHON="$ROOT/.venv-macos/bin/python"
[[ -x "$PYTHON" ]] || PYTHON="$(command -v python3)"
if ! "$PYTHON" -c 'import flask, cv2, numpy, PIL' >/dev/null 2>&1; then
  echo "Installing missing packages..."
  "$PYTHON" -m pip install -r requirements.txt opencv-python
fi
if [[ -z "${ROBOFLOW_API_KEY:-}" ]]; then
  read -rs -p "Paste ROBOFLOW_API_KEY for region rescan (Enter = skip, page works without it): " KEY; echo
  [[ -n "$KEY" ]] && export ROBOFLOW_API_KEY="$KEY"
  unset KEY
fi
( sleep 20; open "http://127.0.0.1:5002" ) &
"$PYTHON" annotate_commercial.py "$@"

