#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

VENV="$ROOT/.venv-macos"
PYTHON="$VENV/bin/python"

if [[ ! -x "$PYTHON" ]]; then
  if [[ -x "/Library/Frameworks/Python.framework/Versions/3.10/bin/python3.10" ]]; then
    BASE_PYTHON="/Library/Frameworks/Python.framework/Versions/3.10/bin/python3.10"
  elif command -v python3.10 >/dev/null 2>&1; then
    BASE_PYTHON="$(command -v python3.10)"
  else
    echo "Python 3.10 is required. Install Python 3.10 or later, then try again."
    read -r -p "Press Return to close."
    exit 1
  fi

  echo "Preparing an isolated project environment..."
  "$BASE_PYTHON" -m venv "$VENV"
fi

if ! "$PYTHON" -c 'import certifi, numpy, PIL' >/dev/null 2>&1; then
  echo "Installing project dependencies. This may take several minutes..."
  "$PYTHON" -m pip install --upgrade pip
  "$PYTHON" -m pip install -r requirements.txt
fi

read -r -s -p "Enter your Nearmap API key (input hidden): " NEARMAP_API_KEY
echo
if [[ -z "$NEARMAP_API_KEY" ]]; then
  echo "No key entered. Nothing was requested from Nearmap."
  read -r -p "Press Return to close."
  exit 1
fi
export NEARMAP_API_KEY
trap 'unset NEARMAP_API_KEY' EXIT

echo "Requesting the preview map..."
"$PYTHON" scan_sites.py --preview

echo "Opening the preview image..."
open "$ROOT/data/sites/aoi_overview.png"
read -r -p "Preview opened. Press Return to close."
