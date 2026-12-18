"""Sweep confidence x zoom, compute azimuth MAE vs true north (0 deg), plot heatmap.

Ground truth: solar panels in the southern hemisphere face true north, so the
reference azimuth is 0 deg (== 360 deg). For each run we take every detected
panel's azimuth_deg and compute the mean absolute angular distance from 0.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
PY = sys.executable
INITIAL = ROOT / "initial.py"

LAT = -33.917297
LON = 151.233465
CONFIDENCES = [0.5, 0.6, 0.7, 0.8, 0.9]
ZOOMS = [17, 18, 19, 20, 21]
GROUND_TRUTH_AZIMUTH = 0.0


def angular_distance_deg(a: float, b: float) -> float:
    d = (a - b) % 360.0
    return 360.0 - d if d > 180.0 else d


def run_dir_for(zoom: int, conf: float) -> Path:
    coord = f"{LAT}_{LON}"
    name = f"zoom{zoom}_1024x1024_conf{conf}"
    return ROOT / "output" / coord / name


def run_pipeline(zoom: int, conf: float) -> None:
    cmd = [
        str(PY), str(INITIAL),
        "--lat", str(LAT), "--lon", str(LON),
        "--zoom", str(zoom), "--confidence", str(conf),
    ]
    print(f"  running zoom={zoom} conf={conf} ...", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
    if proc.returncode != 0:
        print(f"    FAILED: {proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else 'unknown'}")


def mae_for(zoom: int, conf: float) -> tuple[float | None, int]:
    az_path = run_dir_for(zoom, conf) / "azimuths.json"
    if not az_path.exists():
        run_pipeline(zoom, conf)
    if not az_path.exists():
        return None, 0
    data = json.loads(az_path.read_text(encoding="utf-8"))
    azimuths = [
        float(d["azimuth_deg"])
        for d in data.get("detections", [])
        if isinstance(d.get("azimuth_deg"), (int, float))
    ]
    if not azimuths:
        return None, 0
    errors = [angular_distance_deg(a, GROUND_TRUTH_AZIMUTH) for a in azimuths]
    return float(np.mean(errors)), len(errors)


def main() -> None:
    mae = np.full((len(CONFIDENCES), len(ZOOMS)), np.nan)
    counts = np.zeros((len(CONFIDENCES), len(ZOOMS)), dtype=int)

    for i, conf in enumerate(CONFIDENCES):
        for j, zoom in enumerate(ZOOMS):
            m, n = mae_for(zoom, conf)
            if m is not None:
                mae[i, j] = m
            counts[i, j] = n
            print(f"conf={conf} zoom={zoom}: MAE={m if m is None else round(m, 2)} (n={n})")

    # --- Markdown table ---
    lines = ["| conf \\ zoom | " + " | ".join(str(z) for z in ZOOMS) + " |",
             "|---" * (len(ZOOMS) + 1) + "|"]
    for i, conf in enumerate(CONFIDENCES):
        cells = []
        for j in range(len(ZOOMS)):
            v = mae[i, j]
            cells.append("N/A" if np.isnan(v) else f"{v:.2f}")
        lines.append(f"| {conf} | " + " | ".join(cells) + " |")
    table_md = "\n".join(lines)
    (ROOT / "output" / "azimuth_mae_table.md").write_text(table_md, encoding="utf-8")

    # --- CSV ---
    csv_lines = ["conf/zoom," + ",".join(str(z) for z in ZOOMS)]
    for i, conf in enumerate(CONFIDENCES):
        row = [("" if np.isnan(mae[i, j]) else f"{mae[i, j]:.4f}") for j in range(len(ZOOMS))]
        csv_lines.append(f"{conf}," + ",".join(row))
    (ROOT / "output" / "azimuth_mae_table.csv").write_text("\n".join(csv_lines), encoding="utf-8")

    # --- Heatmap ---
    fig, ax = plt.subplots(figsize=(7.5, 6))
    masked = np.ma.masked_invalid(mae)
    cmap = plt.cm.viridis_r.copy()
    cmap.set_bad(color="lightgray")
    im = ax.imshow(masked, cmap=cmap, aspect="auto")

    ax.set_xticks(range(len(ZOOMS)))
    ax.set_xticklabels(ZOOMS)
    ax.set_yticks(range(len(CONFIDENCES)))
    ax.set_yticklabels(CONFIDENCES)
    ax.set_xlabel("Zoom")
    ax.set_ylabel("Confidence")
    ax.set_title("Azimuth MAE vs true north (deg)\n-33.917297, 151.233465")

    for i in range(len(CONFIDENCES)):
        for j in range(len(ZOOMS)):
            v = mae[i, j]
            if np.isnan(v):
                txt, color = "N/A", "black"
            else:
                txt = f"{v:.1f}\n(n={counts[i, j]})"
                color = "white" if v > np.nanmean(masked) else "black"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=9)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("MAE (degrees)")
    fig.tight_layout()
    out_png = ROOT / "output" / "azimuth_mae_heatmap.png"
    fig.savefig(out_png, dpi=150)
    print("\n" + table_md)
    print(f"\nSaved: {out_png}")


if __name__ == "__main__":
    main()
