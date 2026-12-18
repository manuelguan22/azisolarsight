#!/bin/bash
# Double-click to rerun the commercial benchmark with standardised input: every station at Nearmap
# zoom 21, large stations split into overlapping tiles (benchmark_tiled.py), then the two-step
# evaluation (eval_arrays.py) into output/eval_arrays_tiled/.
# Keys are asked here, kept in this Terminal session only and never written to disk.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
PYTHON="$ROOT/.venv-macos/bin/python"
[[ -x "$PYTHON" ]] || PYTHON="$(command -v python3)"
if ! "$PYTHON" -c 'import cv2, numpy, PIL, shapely, certifi, inference_sdk' >/dev/null 2>&1; then
  echo "Installing missing packages..."
  "$PYTHON" -m pip install -r requirements.txt opencv-python
fi
if [[ -z "${ROBOFLOW_API_KEY:-}" ]]; then
  read -rs -p "Paste ROBOFLOW_API_KEY: " KEY; echo
  export ROBOFLOW_API_KEY="$KEY"; unset KEY
fi
if [[ -z "${NEARMAP_API_KEY:-}" ]]; then
  read -rs -p "Paste NEARMAP_API_KEY (needed for a few zoom-21 map tiles): " KEY; echo
  export NEARMAP_API_KEY="$KEY"; unset KEY
fi
"$PYTHON" benchmark_tiled.py "$@"
"$PYTHON" eval_arrays.py --raw output/benchmark_tiled/raw --out output/eval_arrays_tiled
echo
echo "Single crop (output/eval_arrays/step1_detection.csv):"; cat output/eval_arrays/step1_detection.csv
echo
echo "Standardised zoom 21 (output/eval_arrays_tiled/step1_detection.csv):"; cat output/eval_arrays_tiled/step1_detection.csv
echo
echo "Finished. You can close this window."
