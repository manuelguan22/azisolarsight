#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

VENV="$ROOT/.venv-macos"
PYTHON="$VENV/bin/python"

if [[ ! -x "$PYTHON" ]]; then
  echo "Project Python environment is missing. Run preview_sites.command first."
  read -r -p "Press Return to close."
  exit 1
fi

if ! "$PYTHON" -c 'import certifi, inference_sdk, numpy, PIL, scipy.linalg' >/dev/null 2>&1; then
  echo "Installing or repairing project dependencies..."
  "$PYTHON" -m pip install -r requirements.txt
fi

read -r -s -p "Enter your Nearmap API key (input hidden): " NEARMAP_API_KEY
echo
if [[ -z "$NEARMAP_API_KEY" ]]; then
  echo "No Nearmap key entered."
  read -r -p "Press Return to close."
  exit 1
fi

read -r -s -p "Enter your Roboflow API key (input hidden): " ROBOFLOW_API_KEY
echo
if [[ -z "$ROBOFLOW_API_KEY" ]]; then
  echo "No Roboflow key entered."
  read -r -p "Press Return to close."
  exit 1
fi

export NEARMAP_API_KEY ROBOFLOW_API_KEY
trap 'unset NEARMAP_API_KEY ROBOFLOW_API_KEY' EXIT

echo "Downloading a fresh preview for the selected scan area..."
"$PYTHON" scan_sites.py --preview
open "$ROOT/data/sites/aoi_overview.png"
echo "Check that the red box includes both residential rooftops and the warehouse area."
read -r -p "Press Return to start scanning and model runs, or Ctrl+C to stop: "

echo "Collecting up to 60 residential and 20 commercial array sites..."
"$PYTHON" scan_sites.py --max-residential 60 --max-commercial 20

echo "Running all configured Roboflow workflows; estimates only, no ground-truth errors..."
"$PYTHON" benchmark_workflows.py --images data/sites

echo "Opening the benchmark summary..."
open "$ROOT/output/benchmark/summary.csv"
read -r -p "Benchmark complete. Press Return to close."
