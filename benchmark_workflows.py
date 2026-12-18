"""Benchmark several Roboflow detection workflows on the same image set.

Each workflow only returns panel polygons (or OBB rects). Azimuth is computed
here with the SAME code for every model, so differences come from the detector.
Without an independent truth CSV, outputs are estimates only and are not accuracy scores.

Input
-----
--images  folder of north-up images (png/jpg)
--truth   optional CSV with columns: image,true_azimuth_deg[,lat]
          (azimuth: 0 = north, 90 = east, clockwise; lat < 0 = southern hemisphere)

Output (in --out, default output/benchmark/)
------
detections.csv   one row per panel x workflow x azimuth method
per_image.csv    site-level estimated azimuth; truth and error fields are blank without --truth
summary.csv      estimate coverage; error metrics are blank without independent --truth

Usage
-----
export ROBOFLOW_API_KEY=...
python benchmark_workflows.py --images data/sites --truth data/truth.csv
python benchmark_workflows.py --images data/sites  # estimates only; no error claims

Only measured (non-excluded) sites are sent to the workflows, and raw results are cached per image,
so rerunning after measuring more sites only calls the API for the new ones. --workers N fetches
uncached raw results N at a time before scoring.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

WORKSPACE = "manuel-guan-s-workspace"
# key: (Roboflow workflow id, output field to read)
WORKFLOWS = {
    # zero-shot foundation models
    "sam3": ("pv-bench-sam3-seg", "predictions"),
    "sam3_obb": ("pv-bench-obb-sam3-minarearect", "predictions"),
    "yoloworld_sam2": ("pv-bench-yolo-world-sam2", "predictions"),
    "florence2_sam2": ("pv-bench-florence-2-sam2", "predictions"),
    # pretrained Roboflow Universe models (no training needed), refined with SAM2
    "u_extraction_sam2": ("pv-bench-universe-solar-panel-extraction-yolo26-seg-sam2", "predictions"),
    "u_pvarray_sam2": ("pv-bench-universe-pv-array-segmentation-yolo26-seg-sam2", "predictions"),
    "u_nyxdet_sam2": ("pv-bench-universe-solar-detection-detector-sam2", "predictions"),
    # brad-dwyer/aerial-solar-panels v6 (YOLOv8s object detection, axis-aligned boxes) + SAM2
    "u_aerial_sam2": ("pv-bench-universe-aerial-solar-panels-yolov8s-sam2", "predictions"),
    # same Universe models, raw output (coarse box-like masks) for comparison
    "u_extraction_raw": ("pv-bench-universe-solar-panel-extraction-yolo26-seg-sam2", "raw"),
    "u_pvarray_raw": ("pv-bench-universe-pv-array-segmentation-yolo26-seg-sam2", "raw"),
}


# ---------- geometry ----------
def _pca_axis(points: np.ndarray) -> float | None:
    """Angle (rad, image coords, y down) of the polygon's principal (long) axis."""
    if len(points) < 3:
        return None
    # densify by filling the polygon so vertex spacing doesn't bias PCA
    from PIL import Image, ImageDraw

    x0, y0 = points.min(0).astype(int) - 1
    w, h = (points.max(0) - points.min(0)).astype(int) + 3
    if w < 3 or h < 3:
        return None
    img = Image.new("1", (int(w), int(h)), 0)
    ImageDraw.Draw(img).polygon([tuple(p) for p in (points - [x0, y0])], fill=1)
    ys, xs = np.nonzero(np.array(img))
    if xs.size < 20:
        return None
    dx, dy = xs - xs.mean(), ys - ys.mean()
    return 0.5 * math.atan2(2 * (dx * dy).mean(), (dx * dx).mean() - (dy * dy).mean())


def _hull(points: np.ndarray) -> np.ndarray:
    pts = sorted(set(map(tuple, points.tolist())))
    if len(pts) < 3:
        return np.array(pts, float)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1], float)


def _minrect_axis(points: np.ndarray) -> float | None:
    """Angle (rad) of the long side of the minimum-area rotated rectangle."""
    hull = _hull(points)
    if len(hull) < 3:
        return None
    best = None
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]
        if not e.any():
            continue
        a = math.atan2(e[1], e[0])
        c, s = math.cos(a), math.sin(a)
        r = hull @ np.array([[c, -s], [s, c]])
        w, h = np.ptp(r[:, 0]), np.ptp(r[:, 1])
        if best is None or w * h < best[0]:
            best = (w * h, a if w >= h else a + math.pi / 2)
    return best[1] if best else None


def _rect_axis(rect: list) -> float | None:
    """Long-side angle from a 4-corner rect returned by the OBB workflow."""
    r = np.asarray(rect, float)
    if r.shape != (4, 2):
        return None
    e1, e2 = r[1] - r[0], r[2] - r[1]
    e = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
    return math.atan2(e[1], e[0])


def _bearing(axis_rad: float) -> float:
    """Image-axis angle -> compass bearing (north-up image, y down)."""
    return (90.0 + math.degrees(axis_rad)) % 360.0


def _ang(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return 360.0 - d if d > 180.0 else d


def _toward_equator(bearing: float, lat: float | None) -> float:
    target = 0.0 if (lat is None or lat < 0) else 180.0
    c = [bearing % 360.0, (bearing + 180.0) % 360.0]
    return min(c, key=lambda x: _ang(x, target))


def azimuths(points: np.ndarray, rect, lat):
    """Return {method: azimuth} for one panel polygon.

    *_par : azimuth parallel to long axis   (what initial.py currently does)
    *_perp: azimuth perpendicular to long axis (row/ridge convention)
    *_axis: the long axis itself as a line bearing in [0, 180) (no facing side); scored against the
            measured array edge (ruler edge clicks run along the long axis), error in [0, 90]
    """
    out = {}
    axes = {"pca": _pca_axis(points), "minrect": _minrect_axis(points)}
    if rect is not None:
        axes["obb"] = _rect_axis(rect)
    for name, ax in axes.items():
        if ax is None:
            continue
        b = _bearing(ax)
        out[f"{name}_par"] = _toward_equator(b, lat)
        out[f"{name}_perp"] = _toward_equator(b + 90.0, lat)
        out[f"{name}_axis"] = b % 180.0
    return out


def _area(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def circ_mean(angles, weights) -> float:
    a = np.radians(angles)
    return math.degrees(math.atan2((np.sin(a) * weights).sum(), (np.cos(a) * weights).sum())) % 360.0


def axis_mean(angles, weights) -> float:
    """Weighted mean of line bearings (period 180 deg) via the doubled-angle trick."""
    return circ_mean(np.asarray(angles) * 2.0, weights) / 2.0 % 180.0


def axis_err(a: float, b: float) -> float:
    """Angle between two lines (bearings mod 180), in [0, 90]."""
    d = abs(a - b) % 180.0
    return 180.0 - d if d > 90.0 else d


def truth_axis(true_az: float) -> float:
    """Measured array edge as a line bearing: the ruler azimuth is perpendicular to the clicked edge."""
    return (true_az + 90.0) % 180.0


def score(method: str, est: float, true_az: float) -> float:
    return axis_err(est, truth_axis(true_az)) if method.endswith("_axis") else _ang(est, true_az)


def load_site_latitudes(images_dir: Path) -> dict[str, float]:
    """Load site coordinates written by scan_sites.py for estimates without truth labels."""
    sites_file = images_dir / "sites.csv"
    if not sites_file.exists():
        return {}
    with sites_file.open(newline="", encoding="utf-8") as f:
        return {
            Path(row["image"]).stem: float(row["lat"])
            for row in csv.DictReader(f)
            if row.get("image") and row.get("lat")
        }


def load_site_types(images_dir: Path) -> dict[str, str]:
    """{image stem: type_guess} from sites.csv (empty if there is none)."""
    sites_file = images_dir / "sites.csv"
    if not sites_file.exists():
        return {}
    with sites_file.open(newline="", encoding="utf-8") as f:
        return {Path(r["image"]).stem: r.get("type_guess", "") for r in csv.DictReader(f) if r.get("image")}


# ---------- one array = one site ----------
def load_site_mask(mask_dir: Path, stem: str, grow_px: int = 15):
    """Target-array mask for a site image, grown by ~1 m to tolerate outline differences."""
    f = mask_dir / f"{stem}_mask.png"
    if not f.exists():
        return None
    from PIL import Image, ImageFilter

    m = Image.open(f).convert("L")
    for _ in range(max(1, grow_px // 4)):
        m = m.filter(ImageFilter.MaxFilter(9))
    return np.array(m) > 0


def on_site(points: np.ndarray, mask: np.ndarray, min_overlap: float = 0.2) -> bool:
    """True if the detection belongs to the target array.

    Either its centroid lies on the (grown) site mask, or at least `min_overlap` of its area does.
    The overlap rule matters when the scan outline covers only part of the array: a model that
    segments the whole array as one polygon then still counts, although its centroid may be off-mask.
    """
    cx, cy = points.mean(0)
    x, y = int(round(cx)), int(round(cy))
    if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x]:
        return True
    from PIL import Image, ImageDraw

    canvas = Image.new("L", (mask.shape[1], mask.shape[0]), 0)
    ImageDraw.Draw(canvas).polygon([tuple(q) for q in points.tolist()], fill=1)
    det = np.array(canvas, bool)
    n = det.sum()
    return bool(n) and (det & mask).sum() / n >= min_overlap


# ---------- workflow I/O ----------
def _find_preds(node, key="predictions"):
    """Return the prediction list under workflow output `key`."""
    if isinstance(node, list):
        node = node[0] if node else {}
    if isinstance(node, dict) and key in node:
        out = node[key]
        if isinstance(out, dict) and isinstance(out.get("predictions"), list):
            return out["predictions"]
        if isinstance(out, list):
            return out
    return _walk_preds(node)


def _walk_preds(node):
    if isinstance(node, dict):
        if isinstance(node.get("predictions"), list):
            return node["predictions"]
        for v in node.values():
            r = _walk_preds(v)
            if r is not None:
                return r
    elif isinstance(node, list):
        for v in node:
            r = _walk_preds(v)
            if r is not None:
                return r
    return None


MANIFEST_NAME = "image_manifest.csv"   # site_id, sha1_12, width_px, height_px (no imagery; for clones without images)


def image_manifest(sites_dir: Path) -> dict[str, dict]:
    """Rows of <sites_dir>/image_manifest.csv keyed by image stem ({} if the file does not exist)."""
    f = sites_dir / MANIFEST_NAME
    if not f.exists():
        return {}
    with open(f, newline="") as fh:
        return {r["site_id"]: r for r in csv.DictReader(fh)}


def cache_file(cache_dir: Path, image_path: Path) -> Path:
    """Raw-result cache keyed by name + image content, so a regenerated dataset never reuses stale results.

    The licensed site images are not distributed with the repository; when an image is absent, its
    content hash is taken from image_manifest.csv in the same folder (written by
    `python benchmark_workflows.py --write-manifest`), so cached results can still be evaluated."""
    if image_path.exists():
        digest = hashlib.sha1(image_path.read_bytes()).hexdigest()[:12]
    else:
        row = image_manifest(image_path.parent).get(image_path.stem)
        if row is None:
            raise FileNotFoundError(f"{image_path} is missing and not listed in {image_path.parent / MANIFEST_NAME}")
        digest = row["sha1_12"]
    return cache_dir / f"{image_path.stem}_{digest}.json"


def write_manifest(sites_dir: Path) -> Path:
    """Write <sites_dir>/image_manifest.csv for every site_*.png (content hash + size)."""
    from PIL import Image

    rows = []
    for p in sorted(sites_dir.glob("site_*.png")):
        w, h = Image.open(p).size
        rows.append([p.stem, hashlib.sha1(p.read_bytes()).hexdigest()[:12], w, h])
    out = sites_dir / MANIFEST_NAME
    with open(out, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["site_id", "sha1_12", "width_px", "height_px"])
        wr.writerows(rows)
    return out


def run_one(client, workflow_id, image_path, cache_dir: Path):
    cache = cache_file(cache_dir, image_path)
    if cache.exists():
        return json.loads(cache.read_text())
    try:
        res = client.run_workflow(
            workspace_name=WORKSPACE, workflow_id=workflow_id, images={"image": str(image_path)}
        )
    except Exception as e:
        # the OBB (minAreaRect) block raises "Mask missing" when SAM3 finds nothing: a miss, not a failure
        if "Mask missing" not in str(e):
            raise
        res = [{"predictions": {"predictions": []}}]
    cache.write_text(json.dumps(res))
    return res


def prefetch(make_client, workflow_id, images, cache_dir: Path, workers: int):
    """Fill the raw cache for uncached images in parallel; failures are left for the scoring pass."""
    todo = [p for p in images if not cache_file(cache_dir, p).exists()]
    if not todo:
        return
    local = threading.local()

    def one(p):
        if not hasattr(local, "c"):
            local.c = make_client()
        run_one(local.c, workflow_id, p, cache_dir)

    print(f"[{workflow_id}] {len(todo)} uncached images, {workers} workers")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, p): p for p in todo}
        for k, f in enumerate(as_completed(futs), start=1):
            try:
                f.result()
            except Exception as e:  # retried (and reported) in the scoring pass
                print(f"[{workflow_id}] {futs[f].name}: {e}")
            if k % 100 == 0 or k == len(todo):
                print(f"[{workflow_id}] {k}/{len(todo)}")


def detector_found_nothing(res) -> bool:
    """True if a detector -> SAM2 workflow got zero boxes from the detector.

    SAM2 without box prompts still returns low-confidence fragments; those are not detections.
    """
    node = res[0] if isinstance(res, list) and res else res
    if not isinstance(node, dict):
        return False
    # detector output: "boxes" (YOLO-World / Florence-2 workflows) or "raw" (Universe workflows)
    det = node.get("boxes", node.get("raw"))
    return isinstance(det, dict) and det.get("predictions") == []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--truth", help="optional independent ground-truth CSV; omit for estimates only")
    ap.add_argument("--out", default="output/benchmark")
    ap.add_argument("--masks", default="data/sites/masks",
                    help="site masks from scan_sites.py; only detections on the target array count")
    ap.add_argument("--workflows", default=",".join(WORKFLOWS), help="comma list of keys")
    ap.add_argument("--workers", type=int, default=4, help="parallel workflow calls for uncached images")
    ap.add_argument("--type", choices=["residential", "commercial"],
                    help="only sites of this type_guess in sites.csv (report residential / commercial separately)")
    ap.add_argument("--write-manifest", action="store_true",
                    help="only write <images>/image_manifest.csv (hash + size of every site image), no API call")
    args = ap.parse_args()
    if args.write_manifest:
        print(f"written {write_manifest(Path(args.images))}")
        return

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit("Set ROBOFLOW_API_KEY in this terminal before running the benchmark.")

    images_dir = Path(args.images)
    if not images_dir.is_dir():
        raise SystemExit(f"Image directory does not exist: {images_dir}")

    from inference_sdk import InferenceHTTPClient

    def make_client():
        return InferenceHTTPClient(
            api_url=os.environ.get("ROBOFLOW_API_URL", "https://serverless.roboflow.com"),
            api_key=api_key,
        )

    client = make_client()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    images = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    site_latitudes = load_site_latitudes(images_dir)
    if site_latitudes:  # skip overview/preview images that are not sites
        images = [p for p in images if p.stem in site_latitudes]
    if args.type:
        types = load_site_types(images_dir)
        images = [p for p in images if types.get(p.stem) == args.type]
    truth: dict[str, tuple[float, float | None]] = {}
    if args.truth:
        with open(args.truth, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("exclude") in ("1", "true", "True") or not r.get("true_azimuth_deg"):
                    continue  # excluded or not measured yet
                lat = float(r["lat"]) if r.get("lat") else site_latitudes.get(Path(r["image"]).stem)
                truth[Path(r["image"]).stem] = (float(r["true_azimuth_deg"]), lat)
        images = [p for p in images if p.stem in truth]
        print(f"{len(images)} images with independent ground truth")
    else:
        missing_latitudes = [p.name for p in images if p.stem not in site_latitudes]
        if missing_latitudes:
            sample = ", ".join(missing_latitudes[:5])
            raise SystemExit(
                "Estimates without --truth require latitude metadata in "
                f"{images_dir / 'sites.csv'}; missing for: {sample}"
            )
        print(f"{len(images)} images; estimates only (no ground-truth errors will be reported)")

    keys = args.workflows.split(",")
    if args.workers > 1:
        for wf in dict.fromkeys(WORKFLOWS[k][0] for k in keys):  # each workflow once
            cache_dir = out / "raw" / wf
            cache_dir.mkdir(parents=True, exist_ok=True)
            prefetch(make_client, wf, images, cache_dir, args.workers)

    det_rows, site_rows = [], []
    for key in keys:
        wf, field = WORKFLOWS[key]
        cache_dir = out / "raw" / wf  # shared by keys that read the same workflow
        cache_dir.mkdir(parents=True, exist_ok=True)
        for img in images:
            true_az, lat = truth[img.stem] if args.truth else (None, site_latitudes.get(img.stem))
            try:
                res = run_one(client, wf, img, cache_dir)
                preds = [] if detector_found_nothing(res) else (_find_preds(res, field) or [])
            except Exception as e:  # keep going, record as a miss
                print(f"[{key}] {img.name}: {e}")
                preds = []
            site_mask = load_site_mask(Path(args.masks), img.stem)
            per_method: dict[str, list] = {}
            for p in preds:
                pts = np.array([[q["x"], q["y"]] for q in p.get("points", [])], float)
                if len(pts) < 3:
                    continue
                if site_mask is not None and not on_site(pts, site_mask):
                    continue  # panel belongs to a neighbouring array, not this site
                area = _area(pts)
                for m, az in azimuths(pts, p.get("rect"), lat).items():
                    per_method.setdefault(m, []).append((az, area))
                    det_rows.append([key, img.name, m, round(az, 2), round(area, 1),
                                     p.get("confidence"),
                                     round(score(m, az, true_az), 2) if true_az is not None else ""])
            for m, vals in per_method.items():
                a = np.array(vals)
                est = axis_mean(a[:, 0], a[:, 1]) if m.endswith("_axis") else circ_mean(a[:, 0], a[:, 1])
                error = round(score(m, est, true_az), 2) if true_az is not None else ""
                site_rows.append([
                    key, img.name, m, len(vals), round(est, 2),
                    true_az if true_az is not None else "", error,
                ])
            if not per_method:
                site_rows.append([
                    key, img.name, "none", 0, "",
                    true_az if true_az is not None else "", "",
                ])

    with open(out / "detections.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["workflow", "image", "method", "azimuth", "area_px", "confidence", "abs_err"])
        w.writerows(det_rows)
    with open(out / "per_image.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["workflow", "image", "method", "n_panels", "est_azimuth", "true_azimuth", "abs_err"])
        w.writerows(site_rows)

    # Error metrics require an independent ground-truth value for every scored site.
    n_img = len(images)
    groups: dict[tuple, list] = {}
    for wf_, _, m, n, _, _, err in site_rows:
        if m != "none":
            groups.setdefault((wf_, m), []).append(float(err) if err != "" else None)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        # flip_gt_150: azimuth methods only (180 deg flips); swap_gt_45: axis methods only
        # (long / short axis confusion: model long axis closer to the measured short side)
        w.writerow(["workflow", "method", "sites", "coverage", "MedAE", "MAE",
                    "within_10", "within_20", "flip_gt_150", "swap_gt_45"])

        def row(name, m, e, n_sites):
            ax = m.endswith("_axis")
            w.writerow([name, m, n_sites, round(n_sites / max(n_img, 1), 3),
                        round(float(np.median(e)), 2), round(float(e.mean()), 2),
                        round(float((e <= 10).mean()), 3), round(float((e <= 20).mean()), 3),
                        "" if ax else round(float((e > 150).mean()), 3),
                        round(float((e > 45).mean()), 3) if ax else ""])

        if truth:  # trivial baselines on every scored site: north-facing azimuth / east-west rows
            tz = [truth[p.stem][0] for p in images]
            row("baseline", "always_north", np.array([_ang(0.0, t) for t in tz]), len(tz))
            row("baseline", "always_ew_axis", np.array([axis_err(90.0, truth_axis(t)) for t in tz]), len(tz))
        for (wf_, m), errors in sorted(groups.items()):
            e = np.array([error for error in errors if error is not None], dtype=float)
            if e.size:
                row(wf_, m, e, len(errors))
            else:
                w.writerow([wf_, m, len(errors), round(len(errors) / max(n_img, 1), 3),
                            "", "", "", "", "", ""])
        for key in args.workflows.split(","):  # workflows that found nothing on any site
            if not any(g[0] == key for g in groups):
                w.writerow([key, "none", 0, 0.0, "", "", "", "", "", ""])
    print(f"done -> {out}/summary.csv")


if __name__ == "__main__":
    main()
