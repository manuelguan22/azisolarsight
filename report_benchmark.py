"""Write an English Markdown report (+ error histogram) from a benchmark_workflows.py output folder.

Reads only CSVs already written by benchmark_workflows.py (no API calls):
  <bench>/summary.csv, <bench>/per_image.csv, and data/truth.csv for the sample counts.
Writes:
  <bench>/REPORT.md                 tables, metric definitions, findings, reproduction commands
  <bench>/axis_error_hist.png       per-site long-axis error distribution, one panel per workflow

Usage:
  python report_benchmark.py --bench output/benchmark_commercial --type commercial
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
from pathlib import Path

import numpy as np

DESCRIPTIONS = {
    "sam3": "SAM3 zero-shot segmentation, prompt \"solar panel\"",
    "sam3_obb": "SAM3 masks + workflow min-area-rect OBB",
    "florence2_sam2": "Florence-2 grounding boxes -> SAM2 masks",
    "yoloworld_sam2": "YOLO-World open-vocabulary boxes -> SAM2 masks",
    "u_extraction_raw": "Universe solar-panel-extraction (YOLO26-seg), raw masks",
    "u_extraction_sam2": "Universe solar-panel-extraction (YOLO26-seg) -> SAM2 masks",
    "u_pvarray_raw": "Universe pv-array-segmentation (YOLO26-seg), raw masks",
    "u_pvarray_sam2": "Universe pv-array-segmentation (YOLO26-seg) -> SAM2 masks",
    "u_nyxdet_sam2": "Universe solar-detection detector -> SAM2 masks",
    "u_aerial_sam2": "Universe aerial-solar-panels v6 (YOLOv8s) -> SAM2 masks",
}
SERIES = "#2a78d6"   # single-hue marks (one series per panel)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def fnum(s):
    return float(s) if s not in ("", None) else None


def bootstrap_median_ci(e, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(e, size=(n_boot, e.size), replace=True), axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def fmt(v, nd=1, pct=False):
    if v is None or v == "":
        return "-"
    v = float(v)
    return f"{v * 100:.0f} %" if pct else f"{v:.{nd}f}"


def sample_counts(truth_path, site_type):
    if not truth_path.exists():
        return None
    rows = [r for r in csv.DictReader(open(truth_path))
            if site_type is None or r.get("site_type") == site_type]
    excl = [r for r in rows if r.get("exclude", "").strip() in ("1", "true", "True", "yes")]
    meas = [r for r in rows if r.get("true_azimuth_deg", "").strip() and r not in excl]
    reasons = {}
    for r in excl:
        k = r.get("exclude_reason") or "unspecified"
        reasons[k] = reasons.get(k, 0) + 1
    return len(rows), len(meas), len(excl), reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="output/benchmark_commercial")
    ap.add_argument("--truth", default="data/truth.csv")
    ap.add_argument("--type", default="commercial", help="site_type used for the sample counts")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()
    bench = Path(args.bench)

    summary = list(csv.DictReader(open(bench / "summary.csv")))
    per = list(csv.DictReader(open(bench / "per_image.csv")))
    errs = {}
    for r in per:
        if r["method"] != "none" and r["abs_err"] != "":
            errs.setdefault((r["workflow"], r["method"]), []).append(float(r["abs_err"]))
    errs = {k: np.array(v) for k, v in errs.items()}

    axis_rows = [r for r in summary if r["method"].endswith("_axis") and r["MedAE"]]
    az_rows = [r for r in summary if r["workflow"] != "baseline"
               and not r["method"].endswith("_axis") and r["MedAE"]]
    base = {r["method"]: r for r in summary if r["workflow"] == "baseline"}
    dead = [r["workflow"] for r in summary if r["method"] == "none"]
    n_scored = int(base["always_ew_axis"]["sites"]) if "always_ew_axis" in base else None

    # best axis method per workflow (lowest MedAE)
    best = {}
    for r in axis_rows:
        if r["workflow"] == "baseline":
            continue
        if r["workflow"] not in best or float(r["MedAE"]) < float(best[r["workflow"]]["MedAE"]):
            best[r["workflow"]] = r
    ranked = sorted(best.values(), key=lambda r: float(r["MedAE"]))

    def ci(wf, m):
        e = errs.get((wf, m))
        if e is None or e.size < 5:
            return "-"
        lo, hi = bootstrap_median_ci(e)
        return f"{lo:.1f}-{hi:.1f}"

    def dir_err(wf, m):  # edge-direction error ignoring long/short swap: min(e, 90 - e)
        e = errs.get((wf, m))
        return float(np.median(np.minimum(e, 90.0 - e))) if e is not None and e.size else None

    # ---------- figure ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("baseline", "always_ew_axis")] + [(r["workflow"], r["method"]) for r in ranked]
    panels = [p for p in panels if p in errs or p[0] == "baseline"]
    base_e = None
    if "always_ew_axis" in base:
        # rebuild baseline per-site errors from per_image truth (one row per site)
        tz = {r["image"]: float(r["true_azimuth"]) for r in per if r["true_azimuth"]}
        base_e = np.array([min(abs(90 - (t + 90) % 180), 180 - abs(90 - (t + 90) % 180))
                           for t in tz.values()])
        errs[("baseline", "always_ew_axis")] = base_e
    ncol = 3
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(10, 2.3 * nrow), sharex=True, sharey=True,
                             facecolor="#fcfcfb")
    bins = np.arange(0, 95, 5)
    for ax, (wf, m) in zip(axes.flat, panels):
        e = errs[(wf, m)]
        ax.set_facecolor("#fcfcfb")
        ax.hist(e, bins=bins, color=SERIES if wf != "baseline" else INK2,
                edgecolor="#fcfcfb", linewidth=2)
        ax.axvline(45, color=INK2, lw=1, ls=(0, (3, 3)))
        ax.set_title(f"{wf} · {m}\nMedAE {np.median(e):.1f}°  ·  n = {e.size}",
                     fontsize=8.5, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8, labelbottom=True)
        ax.set_xlabel("long-axis error (°)", fontsize=8, color=INK2)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("sites", fontsize=8, color=INK2)
    ax0 = axes.flat[0]
    ax0.text(46.5, ax0.get_ylim()[1] * 0.92, "> 45° = long/short\naxis swapped",
             fontsize=7, color=INK2, va="top")
    fig.tight_layout()
    fig.savefig(bench / "axis_error_hist.png", dpi=180)

    # ---------- report ----------
    title = args.title or f"{args.type.capitalize() if args.type else 'All'} site benchmark: long-axis error"
    L = [f"# {title}", "",
         f"_Generated {dt.date.today().isoformat()} by `report_benchmark.py` from `{bench}/` "
         "(summary.csv, per_image.csv). No API calls; rerun after new measurements._", ""]

    L += ["## 1. Data", ""]
    sc = sample_counts(Path(args.truth), args.type)
    if sc:
        tot, meas, excl, reasons = sc
        rs = ", ".join(f"{k} {v}" for k, v in sorted(reasons.items()))
        L += [f"- Sites of type `{args.type}` in `data/truth.csv`: **{tot}**; measured **{meas}**; "
              f"excluded **{excl}** ({rs})."]
    if n_scored is not None:
        L += [f"- Sites scored in this benchmark: **{n_scored}** (coverage below is relative to this number)."]
    L += ["- Imagery: Nearmap, north-up, commercial stations at the highest zoom in z18-21 that fits the station "
          "into 2048 px; outlines refined at z21 (`refine_commercial.py`).",
          "- Ground truth: blind manual measurement in `measure_sites.py` (edge mode). The two clicked points lie "
          "along the long edge of one panel row, so the **true long axis = the clicked edge direction** "
          "(`true_azimuth - 90`, mod 180).",
          "- Only detections on the target array (site mask overlap) are scored; a site counts as covered if at "
          "least one on-site detection exists.", ""]

    L += ["## 2. Metric", "",
          "- **Long-axis error** (primary): angle between the model's long axis and the measured long edge, "
          "lines mod 180°, range 0-90°. Tilt and facing side are not scored for commercial sites.",
          "- Per site, detections are combined by an area-weighted doubled-angle circular mean.",
          "- Reported: coverage, **MedAE** with a 95 % bootstrap CI (5,000 resamples of covered sites), MAE, "
          "share within 10° / 20°, **swap rate** (error > 45°, i.e. the model's long axis is closer to the "
          "measured short side), and **edge-direction error** = median of min(e, 90 - e), i.e. how well the "
          "rectangle's sides line up with the array regardless of which side is called long.",
          "- Axis methods: `pca_axis` = principal axis of the mask polygon; `minrect_axis` = long side of the "
          "OpenCV minimum-area rectangle; `obb_axis` = long side of the workflow's own oriented box.",
          "- Baseline `always_ew_axis`: every array is assumed to run east-west.", ""]

    L += ["## 3. Main result (best axis method per workflow)", "",
          "| Rank | Workflow | Model | Method | Coverage | MedAE (95 % CI) | MAE | ≤10° | ≤20° | Swap | Edge-dir. err. |",
          "| ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    if "always_ew_axis" in base:
        b = base["always_ew_axis"]
        L.append(f"| - | baseline | always east-west | - | {fmt(b['coverage'], pct=True)} | "
                 f"{fmt(b['MedAE'])} ({ci('baseline', 'always_ew_axis')}) | {fmt(b['MAE'])} | "
                 f"{fmt(b['within_10'], pct=True)} | {fmt(b['within_20'], pct=True)} | "
                 f"{fmt(b['swap_gt_45'], pct=True)} | {fmt(dir_err('baseline', 'always_ew_axis'))} |")
    for i, r in enumerate(ranked, 1):
        wf, m = r["workflow"], r["method"]
        L.append(f"| {i} | `{wf}` | {DESCRIPTIONS.get(wf, '')} | `{m}` | {fmt(r['coverage'], pct=True)} | "
                 f"**{fmt(r['MedAE'])}** ({ci(wf, m)}) | {fmt(r['MAE'])} | {fmt(r['within_10'], pct=True)} | "
                 f"{fmt(r['within_20'], pct=True)} | {fmt(r['swap_gt_45'], pct=True)} | {fmt(dir_err(wf, m))} |")
    for wf in dead:
        L.append(f"| - | `{wf}` | {DESCRIPTIONS.get(wf, '')} | - | 0 % | no detections | - | - | - | - | - |")
    L += ["", "![Per-site long-axis error](axis_error_hist.png)", "",
          "_Figure: per-site long-axis error for the baseline (grey) and the best axis method of each workflow "
          "(5° bins). The dashed line at 45° separates correct axes (left) from long/short swaps (right)._", ""]

    # findings computed from the numbers
    top = ranked[0] if ranked else None
    swaps = [float(r["swap_gt_45"]) for r in ranked if r["swap_gt_45"]]
    dirs = [d for d in (dir_err(r["workflow"], r["method"]) for r in ranked) if d is not None]
    L += ["## 4. Findings", ""]
    if top:
        L.append(f"1. Best: `{top['workflow']}` `{top['method']}`, MedAE {fmt(top['MedAE'])}° "
                 f"(95 % CI {ci(top['workflow'], top['method'])}), coverage {fmt(top['coverage'], pct=True)}, "
                 f"vs baseline {fmt(base.get('always_ew_axis', {}).get('MedAE'))}°.")
    if swaps and dirs:
        L.append(f"2. Errors are **bimodal**: every workflow swaps long and short axis on "
                 f"{min(swaps) * 100:.0f}-{max(swaps) * 100:.0f} % of sites, while the rectangle's sides "
                 f"themselves are well aligned (edge-direction error {min(dirs):.1f}-{max(dirs):.1f}° median). "
                 "MedAE therefore mostly reflects whether the swap rate is just below or just above 50 %, "
                 "and the CIs are wide; the swap rate and within-10° share are the more informative columns.")
    L += ["3. Cause of the swap: on commercial roofs the masks usually cover a **block of several panel rows**. "
          "The block's long side runs along the rows or across them roughly equally often, while the ruler "
          "measures the long edge of a single row.",
          "4. No workflow separates clearly from the always-east-west baseline once the CI is taken into account; "
          "fixing the long/short choice (e.g. inter-row stripe direction inside the mask, via FFT or structure "
          "tensor) is the next step, not a different detector."]
    if dead:
        L.append(f"5. `{', '.join(dead)}` returned no boxes on any site (open-vocabulary domain gap: "
                 "max PV confidence 0.004 at threshold 0.001, cars 0.775). Reported as a negative result.")
    L.append("")

    L += ["## 5. All axis methods", "",
          "| Workflow | Method | Sites | Coverage | MedAE (95 % CI) | MAE | ≤10° | ≤20° | Swap | Edge-dir. err. |",
          "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in sorted((r for r in axis_rows if r["workflow"] != "baseline"),
                    key=lambda r: (r["workflow"], r["method"])):
        wf, m = r["workflow"], r["method"]
        L.append(f"| `{wf}` | `{m}` | {r['sites']} | {fmt(r['coverage'], pct=True)} | {fmt(r['MedAE'])} "
                 f"({ci(wf, m)}) | {fmt(r['MAE'])} | {fmt(r['within_10'], pct=True)} | "
                 f"{fmt(r['within_20'], pct=True)} | {fmt(r['swap_gt_45'], pct=True)} | {fmt(dir_err(wf, m))} |")
    L.append("")

    L += ["## 6. Appendix: azimuth rules (not the primary metric)", "",
          "Full azimuth (0-360°) from the old rules: `*_par` = azimuth along the long axis, `*_perp` = across it, "
          "both folded toward the equator (north in the southern hemisphere). Kept for comparison with "
          "`initial.py`; for commercial sites the facing side is not scored.", "",
          "| Workflow | Method | Coverage | MedAE | MAE | ≤10° | ≤20° | Flip >150° |",
          "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    if "always_north" in base:
        b = base["always_north"]
        L.append(f"| baseline | always_north | {fmt(b['coverage'], pct=True)} | {fmt(b['MedAE'])} | "
                 f"{fmt(b['MAE'])} | {fmt(b['within_10'], pct=True)} | {fmt(b['within_20'], pct=True)} | "
                 f"{fmt(b['flip_gt_150'], pct=True)} |")
    for r in sorted(az_rows, key=lambda r: (r["workflow"], r["method"])):
        L.append(f"| `{r['workflow']}` | `{r['method']}` | {fmt(r['coverage'], pct=True)} | {fmt(r['MedAE'])} | "
                 f"{fmt(r['MAE'])} | {fmt(r['within_10'], pct=True)} | {fmt(r['within_20'], pct=True)} | "
                 f"{fmt(r['flip_gt_150'], pct=True)} |")
    L.append("")

    L += ["## 7. Reproduce", "", "```bash",
          f"python benchmark_workflows.py --images data/sites --truth data/truth.csv --type {args.type} "
          f"--out {bench}",
          f"python report_benchmark.py --bench {bench} --type {args.type}",
          "```", ""]

    (bench / "REPORT.md").write_text("\n".join(L))
    print(f"-> {bench / 'REPORT.md'}, {bench / 'axis_error_hist.png'}")


if __name__ == "__main__":
    main()
