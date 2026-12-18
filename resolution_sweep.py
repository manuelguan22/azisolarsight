"""Resolution sensitivity: how do detection and azimuth degrade with coarser imagery?

Simulates lower-resolution map sources (e.g. Google satellite, typically ~0.15-0.30 m/px effective in
Sydney suburbs) by degrading the Nearmap site crops to target ground sample distances (GSD), runs the
same Roboflow workflows and scores against the same truth. No imagery from another provider is
needed (avoids their licence terms); a real image from another source can later be placed on the
curve with image_clarity.py (effective GSD).

Modes
  down : the coarse image is sent as is (fewer pixels; what a lower-zoom tile delivers)
  up   : the coarse image is upsampled back to the native size (over-zoomed tiles: many pixels, little detail)
Scores per workflow x target GSD
  detection : station hit rate, pixel recall / precision / IoU against the yellow scan outline
              (or the reviewed per-array truth when it exists for that station)
  azimuth   : long-axis error (minrect_axis, pca_axis) vs the station truth in truth.csv
Every degraded image also gets its measured effective GSD (image_clarity.py) so results can be read
against effective rather than nominal resolution.

Usage
  python resolution_sweep.py --dry-run                     # make degraded images + clarity only
  python resolution_sweep.py --workflows u_aerial_sam2,sam3 --gsd 0.10,0.15,0.20,0.30,0.50
  python resolution_sweep.py --limit 5                     # quick check on 5 stations
API cost: (#stations) x (#GSD levels) x (#workflows) calls; results are cached under
output/resolution/raw/, the native level reuses output/benchmark_commercial/raw/.
Degraded Nearmap images stay in output/resolution/images/ (licensed: never publish).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np

import array_truth as at
import image_clarity as ic
from benchmark_workflows import (WORKFLOWS, _find_preds, _minrect_axis, _pca_axis, _bearing, axis_err,
                                 axis_mean, detector_found_nothing, on_site, prefetch, run_one, truth_axis,
                                 load_site_mask)


def build_images(sites, gsds, mode, out_dir):
    """Degraded copies per target GSD; returns {(tag, site_id): (path, factor, eff_gsd)}."""
    made = {}
    for s in sites:
        sid, g0 = s["site_id"], float(s["gsd_m"])
        src = cv2.imread(str(at.SITES / f"{sid}.png"), cv2.IMREAD_COLOR)
        ref = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
        for g in gsds:
            f = g / g0
            if f < 1.0 - 1e-6:
                continue  # cannot sharpen: target finer than the native crop
            tag = "native" if abs(f - 1) < 1e-6 else f"{mode}_g{g:.3f}"
            p = out_dir / "images" / tag / f"{sid}.png"
            if tag != "native" and not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(p), ic.degrade(src, f, back_up=(mode == "up")))
            path = at.SITES / f"{sid}.png" if tag == "native" else p
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            eff = ic.effective_factor(img, ref) * g0
            made[(tag, sid)] = (path, f, g, eff)
    return made


def score_site(preds, scale, sid, rec, true_az, shape):
    """Detection + long-axis scores for one site / level; polygons are scaled back to native pixels."""
    h, w = shape
    polys = []
    for p in preds:
        pts = np.array([[q["x"], q["y"]] for q in p.get("points", [])], float) * scale
        if len(pts) >= 3:
            polys.append(pts)
    if rec:  # reviewed per-array truth
        gt = at.rasterize([a["points"] for a in at.gt_arrays(rec)], (h, w))
    else:
        m = cv2.imread(str(at.SITES / "masks" / f"{sid}_mask.png"), cv2.IMREAD_GRAYSCALE)
        gt = m > 0
    grown = load_site_mask(at.SITES / "masks", sid)
    on = [p for p in polys if grown is None or on_site(p, grown)]
    pred = at.rasterize(on, (h, w))
    tp, fp, fn = int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())
    out = {"n_det": len(on), "hit": int(tp > 0), "tp": tp, "fp": fp, "fn": fn}
    for name, fn_ax in (("minrect_axis", _minrect_axis), ("pca_axis", _pca_axis)):
        vals = [(_bearing(a) % 180.0, at.polygon_area(p)) for p in on if (a := fn_ax(p)) is not None]
        if vals and true_az is not None:
            v = np.array(vals)
            out[name] = round(axis_err(axis_mean(v[:, 0], v[:, 1]), truth_axis(true_az)), 2)
        else:
            out[name] = ""
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", default="commercial", choices=["commercial", "residential"])
    ap.add_argument("--workflows", default="u_aerial_sam2,sam3")
    ap.add_argument("--gsd", default="0.10,0.15,0.20,0.30,0.50", help="target GSDs in m/px (native always added)")
    ap.add_argument("--mode", default="down", choices=["down", "up"])
    ap.add_argument("--limit", type=int, help="only the first N measured stations")
    ap.add_argument("--out", default="output/resolution")
    ap.add_argument("--native-raw", default="output/benchmark_commercial/raw",
                    help="benchmark cache reused for the native level")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="only build degraded images and clarity numbers")
    a = ap.parse_args()

    st = at.load_station_truth()
    sites = [s for s in at.load_sites(a.type)
             if st.get(s["site_id"], {}).get("true_azimuth_deg") and st[s["site_id"]].get("exclude") not in ("1", "true")]
    if a.limit:
        sites = sites[:a.limit]
    out = Path(a.out)
    gsds = sorted({float(x) for x in a.gsd.split(",")} | {float(s["gsd_m"]) for s in sites})
    made = build_images(sites, gsds, a.mode, out)
    tags = sorted({t for t, _ in made}, key=lambda t: (t != "native", t))
    print(f"{len(sites)} stations, levels: {', '.join(tags)}")
    with open(out / f"clarity_{a.mode}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["level", "site_id", "factor", "nominal_gsd_m", "effective_gsd_m"])
        for (t, sid), (_, fac, g, eff) in sorted(made.items()):
            w.writerow([t, sid, round(fac, 3), round(g, 4), round(eff, 4)])
    if a.dry_run:
        print(f"dry run: images + {out}/clarity_{a.mode}.csv written, no API calls")
        return

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit("Set ROBOFLOW_API_KEY in this terminal first.")
    from inference_sdk import InferenceHTTPClient

    def make_client():
        return InferenceHTTPClient(api_url=os.environ.get("ROBOFLOW_API_URL", "https://serverless.roboflow.com"),
                                   api_key=api_key)

    client = make_client()
    reviewed = at.reviewed_sites()
    rows = []
    for key in a.workflows.split(","):
        wf, field = WORKFLOWS[key]
        for tag in tags:
            cache = Path(a.native_raw) / wf if tag == "native" else out / "raw" / wf / tag
            cache.mkdir(parents=True, exist_ok=True)
            items = [(sid, v) for (t, sid), v in made.items() if t == tag]
            prefetch(make_client, wf, [v[0] for _, v in items], cache, a.workers)
            for sid, (path, fac, g, eff) in items:
                try:
                    res = run_one(client, wf, path, cache)
                    preds = [] if detector_found_nothing(res) else (_find_preds(res, field) or [])
                except Exception as e:
                    print(f"[{key} {tag}] {sid}: {e}")
                    preds = []
                h, w = cv2.imread(str(at.SITES / f"{sid}.png"), cv2.IMREAD_GRAYSCALE).shape
                scale = fac if a.mode == "down" and tag != "native" else 1.0
                sc = score_site(preds, scale, sid, reviewed.get(sid), float(st[sid]["true_azimuth_deg"]), (h, w))
                rows.append({"workflow": key, "level": tag, "site_id": sid, "nominal_gsd_m": round(g, 4),
                             "effective_gsd_m": round(eff, 4), **sc})
    with open(out / f"per_site_{a.mode}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    summ = []
    for key in a.workflows.split(","):
        for tag in tags:
            r = [x for x in rows if x["workflow"] == key and x["level"] == tag]
            if not r:
                continue
            tp, fp, fn = (sum(x[k] for x in r) for k in ("tp", "fp", "fn"))
            e = np.array([x["minrect_axis"] for x in r if x["minrect_axis"] != ""], float)
            summ.append({"workflow": key, "level": tag,
                         "nominal_gsd_m": round(float(np.median([x["nominal_gsd_m"] for x in r])), 3),
                         "effective_gsd_m": round(float(np.median([x["effective_gsd_m"] for x in r])), 3),
                         "sites": len(r), "hit_rate": round(np.mean([x["hit"] for x in r]), 3),
                         "pixel_recall": round(tp / max(1, tp + fn), 3), "pixel_precision": round(tp / max(1, tp + fp), 3),
                         "pixel_IoU": round(tp / max(1, tp + fp + fn), 3),
                         "axis_MedAE": round(float(np.median(e)), 2) if e.size else "",
                         "axis_within_10": round(float((e <= 10).mean()), 3) if e.size else ""})
    with open(out / f"summary_{a.mode}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader(); w.writerows(summ)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for key in a.workflows.split(","):
        r = sorted((x for x in summ if x["workflow"] == key), key=lambda x: x["effective_gsd_m"])
        xs = [x["effective_gsd_m"] for x in r]
        ax[0].plot(xs, [x["pixel_IoU"] for x in r], marker="o", label=key)
        ax[1].plot(xs, [x["axis_MedAE"] if x["axis_MedAE"] != "" else np.nan for x in r], marker="o", label=key)
    ax[0].set(xlabel="effective GSD (m/px)", ylabel="pixel IoU", title="Detection")
    ax[1].set(xlabel="effective GSD (m/px)", ylabel="long-axis MedAE (deg)", title="Azimuth axis")
    for x in ax:
        x.grid(alpha=0.3); x.legend()
    fig.tight_layout(); fig.savefig(out / f"resolution_curve_{a.mode}.png", dpi=150)
    print(f"done -> {out}/summary_{a.mode}.csv, resolution_curve_{a.mode}.png")


if __name__ == "__main__":
    main()
