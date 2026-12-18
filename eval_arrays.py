"""Two-step evaluation on the per-array commercial truth (data/truth_arrays.json, reviewed stations only).

Step 1 - detection: how well does each workflow find the PV arrays?
    pixel precision / recall / IoU (pooled over stations, inside the station region = all station
    outlines grown by 3 m, so PV on neighbouring buildings is not counted as a false positive),
    array recall (share of truth arrays with >= 50 % of their area covered), station hit rate.
Step 2 - azimuth extraction: for each workflow x azimuth method, the detections are matched to
    truth arrays (largest overlap) and scored per DIRECTION GROUP (one azimuth unit; primary) and
    per array. Workflows with their own angle output (sam3_obb = SAM3 + minAreaRect block) are the
    "combined packages" and appear as method obb_*.
90-degree matching (research benchmark, user decision 2026-11-15): every model only delivers a line
    (the long axis); whether the azimuth is perpendicular or parallel to it depends on the mount and
    on how the rows are cut into blocks. When the user supplies the azimuth (error checking of a
    reported azimuth) a 90 / 180 deg rotation is a matter of matching, so each group is also scored
    after rotating the same estimate by the best multiple of 90 deg (error in [0, 45]); the rotation
    needed to match (0 / 90 / 180 deg) is reported. The unmatched scores stay the primary "tell the azimuth"
    result; *_m90 columns use the truth to pick the rotation and are labelled as such.
Truth set: --set archived (default: stations archived as final on the annotation page) or reviewed.
Only cached raw results are read (no API calls): run benchmark_workflows.py first so that
output/benchmark_commercial/raw holds every workflow for the reviewed stations.

Caveat: truth outlines start from the SAM3 scan outlines (corrected by hand), so pixel-level scores
are biased towards SAM3-like boundaries; array recall and azimuth errors are less affected.

Usage: python eval_arrays.py [--raw output/benchmark_commercial/raw] [--out output/eval_arrays]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import array_truth as at
from benchmark_workflows import (WORKFLOWS, _ang, _find_preds, axis_err, axis_mean, azimuths,
                                 cache_file, circ_mean, detector_found_nothing, image_manifest, truth_axis)


def load_preds(raw_dir: Path, key: str, sid: str):
    """Prediction list from the cache, or None if this workflow was never run on the site."""
    wf, field = WORKFLOWS[key]
    f = cache_file(raw_dir / wf, at.SITES / f"{sid}.png")
    if not f.exists():
        return None
    import json

    res = json.loads(f.read_text())
    return [] if detector_found_nothing(res) else (_find_preds(res, field) or [])


def site_size(sid: str) -> tuple[int, int]:
    """(width, height) of a site crop: from the image, or from image_manifest.csv when the
    licensed image is not present (public clone of the repository)."""
    p = at.SITES / f"{sid}.png"
    if p.exists():
        from PIL import Image
        return Image.open(p).size
    r = image_manifest(at.SITES)[sid]
    return int(r["width_px"]), int(r["height_px"])


def station_region(rec, shape, gsd):
    import cv2

    allp = [a["points"] for a in rec["arrays"]]
    m = at.rasterize(allp, shape).astype(np.uint8)
    r = max(1, int(round(3.0 / gsd))) if gsd else 40
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0


def err(method, est, true_az):
    return axis_err(est, truth_axis(true_az)) if method.endswith("_axis") else _ang(est, true_az)


def stats_row(e, e90=None, rot=None):
    e = np.asarray(e, float)
    out = {"n": e.size, "MedAE": round(float(np.median(e)), 2), "MAE": round(float(e.mean()), 2),
           "within_10": round(float((e <= 10).mean()), 3), "within_20": round(float((e <= 20).mean()), 3)}
    if e90 is not None and len(e90):
        e90, rot = np.asarray(e90, float), np.asarray(rot, int)
        out |= {"MedAE_m90": round(float(np.median(e90)), 2), "within_10_m90": round(float((e90 <= 10).mean()), 3),
                "rot0": round(float((rot == 0).mean()), 3), "rot90": round(float((rot == 90).mean()), 3),
                "rot180": round(float((rot == 180).mean()), 3)}
    return out


def match90(method, est, true_az):
    """The unit's estimate rotated by the best multiple of 90 deg: (error in [0, 45], rotation 0/90/180).

    Same estimate as the unmatched score, so the matched error is never larger; this mirrors the
    planned user-side step (one arrow per array, rotated by the user in 90-degree steps)."""
    target = truth_axis(true_az) if method.endswith("_axis") else true_az
    d = abs(est - target) % 90.0
    e90 = min(d, 90.0 - d)
    if method.endswith("_axis"):
        rot = 90 if axis_err(est, target) > 45 else 0
    else:
        rot = int(round(_ang(est, target) / 90.0)) * 90  # 0, 90 (incl. 270) or 180
    return e90, rot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="output/benchmark_commercial/raw")
    ap.add_argument("--out", default="output/eval_arrays")
    ap.add_argument("--truth", default=str(at.ARRAYS_JSON))
    ap.add_argument("--workflows", default=",".join(k for k in WORKFLOWS if k != "yoloworld_sam2"))
    ap.add_argument("--set", default="archived", choices=["archived", "reviewed"],
                    help="truth set: stations archived as final (default) or all reviewed")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import json
    from PIL import Image

    raw_truth = json.loads(Path(a.truth).read_text()) if Path(a.truth).exists() else {}
    data = (at.archived_sites if a.set == "archived" else at.reviewed_sites)(raw_truth)
    if not data:
        raise SystemExit(f"No {a.set} stations in the per-array truth yet: run annotate_commercial.py first.")
    meta = {r["site_id"]: r for r in at.load_sites("commercial")}
    keys = a.workflows.split(",")
    n_seam = sum(bool(r.get("seam")) for r in data.values())
    print(f"{len(data)} {a.set} stations ({n_seam} with an image seam), workflows: {', '.join(keys)}")

    det_rows, grp_err, arr_err, per_unit = [], {}, {}, []
    per_station = []   # step 1 per station (to compare subsets, e.g. stations by crop zoom)
    grp_m90: dict = {}
    for key in keys:
        tp = fp = fn = 0
        n_arr = n_arr_hit = n_st = n_st_hit = n_missing = 0
        for sid, rec in sorted(data.items()):
            gt = at.gt_arrays(rec)
            if not gt:
                continue
            preds = load_preds(raw, key, sid)
            if preds is None:
                n_missing += 1
                continue
            w, h = site_size(sid)
            gsd = float(meta.get(sid, {}).get("gsd_m") or 0)
            lat = float(meta[sid]["lat"]) if sid in meta else -33.7
            region = station_region(rec, (h, w), gsd)
            label = np.zeros((h, w), np.int32)  # truth array index + 1 (later arrays win overlaps)
            for j, g in enumerate(gt):
                label[at.rasterize([g["points"]], (h, w))] = j + 1
            gt_all = label > 0
            gt_px = np.bincount(label.ravel(), minlength=len(gt) + 1)
            polys = [np.array([[q["x"], q["y"]] for q in p.get("points", [])], float) for p in preds]
            polys = [p for p in polys if len(p) >= 3]
            pm = [at.rasterize([p], (h, w)) & region for p in polys]
            pred_all = np.any(pm, axis=0) if pm else np.zeros((h, w), bool)
            tp += int((pred_all & gt_all).sum()); fp += int((pred_all & ~gt_all).sum())
            fn += int((~pred_all & gt_all).sum())
            n_st += 1; n_st_hit += bool((pred_all & gt_all).any())
            cov = np.bincount(label[pred_all], minlength=len(gt) + 1)
            s_arr = s_hit = 0
            for j in range(1, len(gt) + 1):
                if gt_px[j]:
                    s_arr += 1; s_hit += int(cov[j] >= 0.5 * gt_px[j])
            n_arr += s_arr; n_arr_hit += s_hit
            per_station.append([key, sid, meta.get(sid, {}).get("zoom", ""), int((pred_all & gt_all).any()), s_arr, s_hit,
                                int((pred_all & gt_all).sum()), int((pred_all & ~gt_all).sum()), int((~pred_all & gt_all).sum())])
            # step 2: assign each detection to the truth array it overlaps most
            by_arr: dict[int, list] = {}
            for p, m in zip(polys, pm):
                ov = np.bincount(label[m], minlength=len(gt) + 1)[1:]
                j = int(np.argmax(ov)) if ov.size else -1
                if j < 0 or ov[j] < 0.2 * max(1, m.sum()):
                    continue
                for meth, az in azimuths(p, None, lat).items():
                    by_arr.setdefault(j, {}).setdefault(meth, []).append((az, float(m.sum())))
            groups: dict[str, dict] = {}
            for j, g in enumerate(gt):
                if g["azimuth"] is None or j not in by_arr:
                    continue
                for meth, vals in by_arr[j].items():
                    v = np.array(vals)
                    est = axis_mean(v[:, 0], v[:, 1]) if meth.endswith("_axis") else circ_mean(v[:, 0], v[:, 1])
                    arr_err.setdefault((key, meth), []).append(err(meth, est, g["azimuth"]))
                    groups.setdefault((g["group"], g["azimuth"]), {}).setdefault(meth, []).extend(vals)
            for (gid, taz), mv in groups.items():
                for meth, vals in mv.items():
                    v = np.array(vals)
                    est = axis_mean(v[:, 0], v[:, 1]) if meth.endswith("_axis") else circ_mean(v[:, 0], v[:, 1])
                    e = err(meth, est, taz)
                    e90, rot = match90(meth, est, taz)
                    grp_err.setdefault((key, meth), []).append(e)
                    grp_m90.setdefault((key, meth), []).append((e90, rot))
                    per_unit.append([key, sid, gid, meth, round(est, 2), taz, round(e, 2), round(e90, 2), rot])
        iou = tp / max(1, tp + fp + fn)
        det_rows.append({"workflow": key, "stations": n_st, "not_cached": n_missing,
                         "station_hit": round(n_st_hit / max(1, n_st), 3),
                         "array_recall_50": round(n_arr_hit / max(1, n_arr), 3),
                         "pixel_precision": round(tp / max(1, tp + fp), 3),
                         "pixel_recall": round(tp / max(1, tp + fn), 3), "pixel_IoU": round(iou, 3)})

    det_rows.sort(key=lambda r: -r["pixel_IoU"])
    with open(out / "step1_detection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(det_rows[0]))
        w.writeheader(); w.writerows(det_rows)

    with open(out / "step1_per_station.csv", "w", newline="") as f:   # pooled sums of these rows = step1_detection.csv
        w = csv.writer(f)
        w.writerow(["workflow", "site_id", "crop_zoom", "station_hit", "arrays", "arrays_hit_50", "tp_px", "fp_px", "fn_px"])
        w.writerows(per_station)

    # baseline per direction group: always north (azimuth) / east-west rows (axis)
    units = {(sid, g["id"]): float(g["azimuth"]) for sid, rec in data.items() for g in rec.get("groups", [])
             if g.get("azimuth") not in (None, "") and any(x["group"] == g["id"] for x in at.gt_arrays(rec))}
    rows = [{"workflow": "baseline", "method": "always_north", "level": "group",
             **stats_row([_ang(0.0, t) for t in units.values()])},
            {"workflow": "baseline", "method": "always_ew_axis", "level": "group",
             **stats_row([axis_err(90.0, truth_axis(t)) for t in units.values()])}]
    for level, d in (("group", grp_err), ("array", arr_err)):
        for (key, meth), e in sorted(d.items()):
            m = grp_m90.get((key, meth), []) if level == "group" else []
            rows.append({"workflow": key, "method": meth, "level": level,
                         **stats_row(e, [x[0] for x in m], [x[1] for x in m])})
    for r in rows:
        if r["level"] == "group":
            r["coverage"] = round(r["n"] / max(1, len(units)), 3)
    with open(out / "step2_azimuth.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["workflow", "method", "level", "n", "coverage", "MedAE", "MAE",
                                          "within_10", "within_20", "MedAE_m90", "within_10_m90",
                                          "rot0", "rot90", "rot180"])
        w.writeheader(); w.writerows(rows)
    with open(out / "step2_per_group.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["workflow", "site_id", "group", "method", "est", "true_azimuth", "abs_err",
                    "abs_err_m90", "rotation_to_match"])
        w.writerows(per_unit)
    print(f"{len(units)} direction groups. Best detector by pixel IoU: {det_rows[0]['workflow']}")
    print(f"done -> {out}/step1_detection.csv, step1_per_station.csv, step2_azimuth.csv, step2_per_group.csv")


if __name__ == "__main__":
    main()
