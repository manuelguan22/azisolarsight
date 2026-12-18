"""Standardised benchmark input: every commercial station is analysed at Nearmap zoom 21.

Why: benchmark_workflows.py sends ONE crop per station. Large stations were cut at zoom 20 or 19 so
that the crop fits into 2048 px, i.e. at half / a quarter of the resolution of the other stations,
and SAM3-type models miss more of them (README, "Resolution sensitivity"). This script removes that
confound with one fixed rule (the same rule a later tool can apply to any uploaded site):

    1. Ground sampling distance is always zoom 21 (about 0.062 m/px at Marsden Park).
    2. A station whose zoom-21 crop is at most MAX_PX (2048) px on both sides is sent as one image.
    3. A larger station is split, per axis, into the fewest equal tiles of at most MAX_PX px that
       overlap by at least OVERLAP px (192 px, about 12 m, the overlap of the zoom-21 building rescan).
    4. Every workflow runs on every tile with its stored default settings.
    5. Tile results are shifted into station coordinates. Two polygons from different tiles that share
       at least 30 % of the smaller one are the same object seen twice: they are replaced by their
       union (highest confidence). Polygons of one tile are never fused with each other.

Output (default output/benchmark_tiled/): the merged result of every station is written in the SAME
pixel coordinates and the SAME raw-cache format as benchmark_workflows.py, so the evaluation needs
no change:

    python eval_arrays.py --raw output/benchmark_tiled/raw --out output/eval_arrays_tiled

Stations that already were zoom-21 single crops are copied from the existing raw cache (no API call).
tiling.csv lists, per station, the old zoom, the zoom-21 size, the tile grid and the registration score.

The crop's position is not stored in sites.csv (lat / lon there is the outline centroid), so each
large crop is located by template matching against the cached zoom-20 scan imagery (score ~1.0).

Usage (keys only from the environment; nothing is written to disk)
    export ROBOFLOW_API_KEY=...        # workflows on the tiles
    export NEARMAP_API_KEY=...         # only for zoom-21 tiles that are not in data/nearmap_cache
    python benchmark_tiled.py --dry-run          # plan + registration + imagery check, no Roboflow call
    python benchmark_tiled.py [--workers 4] [--workflows sam3,u_aerial_sam2]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from shapely.ops import unary_union

import array_truth as at
import benchmark_workflows as B
import scan_sites as S

ROOT = Path(__file__).resolve().parent
REF_Z = 21            # standard zoom
MAX_PX = 2048         # largest image side sent to a workflow (same limit as the single crops)
OVERLAP = 192         # minimum tile overlap in zoom-21 px (~12 m)
GRID_OVERLAP = {20: 128, 21: 192}   # global-grid overlaps of the cached scan / rescan imagery
CACHE = ROOT / "data" / "nearmap_cache"


# ---------------- the standard rule ----------------
def plan_axis(length: int, max_px: int = MAX_PX, overlap: int = OVERLAP) -> list[tuple[int, int]]:
    """[(start, size), ...] along one axis: one piece if it fits, else the fewest equal tiles <= max_px
    with at least `overlap` px shared by neighbours; first and last tile touch the image edges."""
    if length <= max_px:
        return [(0, length)]
    n = math.ceil((length - overlap) / (max_px - overlap))
    size = min(max_px, math.ceil((length + (n - 1) * overlap) / n))
    return [(round(i * (length - size) / (n - 1)), size) for i in range(n)]


def plan_tiles(w: int, h: int, max_px: int = MAX_PX, overlap: int = OVERLAP):
    """Tiles (x, y, w, h) of an image of w x h px under the standard rule."""
    return [(x, y, tw, th) for y, th in plan_axis(h, max_px, overlap) for x, tw in plan_axis(w, max_px, overlap)]


# ---------------- imagery from the global-grid cache ----------------
def grid_image(x0: float, y0: float, w: int, h: int, z: int, allow_fetch: bool = True):
    """Image of the world-pixel box (x0, y0, w, h) at zoom z, stitched from the global-grid static maps
    used by the scan (zoom 20) and the building rescan (zoom 21), so cached tiles are reused.
    Returns (image, n_missing); missing tiles (no cache and no key / dry run) stay black."""
    stride = S.TILE - GRID_OVERLAP[z]
    out = Image.new("RGB", (w, h))
    missing = 0
    for ty in range(math.floor((y0 - S.TILE) / stride) + 1, math.floor((y0 + h) / stride) + 1):
        for tx in range(math.floor((x0 - S.TILE) / stride) + 1, math.floor((x0 + w) / stride) + 1):
            lat, lon = S.px_latlon(tx * stride + S.TILE / 2, ty * stride + S.TILE / 2, z)
            f = CACHE / f"z{z}_{lat:.7f}_{lon:.7f}_{S.TILE}x{S.TILE}.png"
            if not f.exists() and not (allow_fetch and (os.environ.get("NEARMAP_API_KEY") or os.environ.get("MAP_API_KEY"))):
                missing += 1
                continue
            out.paste(S.fetch(lat, lon, z, CACHE), (int(round(tx * stride - x0)), int(round(ty * stride - y0))))
    return out, missing


def locate_crop(row: dict) -> tuple[float, float, float]:
    """World-pixel position (zoom 21) of the top-left corner of a site crop, by template matching the
    crop against the zoom-20 scan imagery around the outline centroid. Returns (x21, y21, score)."""
    zs = int(row["zoom"])
    crop = cv2.imread(str(at.SITES / row["image"]), cv2.IMREAD_GRAYSCALE)
    k20 = 2 ** (20 - zs)                      # crop px -> zoom-20 px
    templ = crop if k20 == 1 else cv2.resize(crop, None, fx=k20, fy=k20, interpolation=cv2.INTER_LINEAR)
    th, tw = templ.shape
    cx, cy = S.world_px(float(row["lat"]), float(row["lon"]), 20)
    pad = 160
    rx0, ry0 = int(cx - tw - pad), int(cy - th - pad)
    # the search window may reach beyond the scanned suburb: uncached tiles stay black, the score decides
    ref, _ = grid_image(rx0, ry0, 2 * tw + 2 * pad, 2 * th + 2 * pad, 20, allow_fetch=False)
    res = cv2.matchTemplate(cv2.cvtColor(np.array(ref), cv2.COLOR_RGB2GRAY), templ, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    return (rx0 + loc[0]) * 2.0, (ry0 + loc[1]) * 2.0, float(score)


# ---------------- merging tile results ----------------
def _poly(points):
    if len(points) < 3:
        return None
    g = Polygon(points).buffer(0)
    return None if g.is_empty else g


def merge_polygons(items, min_share: float = 0.3):
    """items: [(points [(x, y)...], confidence, class, tile index)] in station px -> [(points, confidence, class)].
    Two polygons are the same object seen twice only if they come from DIFFERENT tiles and their overlap is
    at least `min_share` of the smaller one; such groups are replaced by their union (highest confidence).
    Polygons of the same tile are never fused with each other, exactly as in the single-crop benchmark."""
    geoms = [(g, c, cl, t) for g, c, cl, t in ((_poly(p), c, cl, t) for p, c, cl, t in items) if g is not None]
    parent = list(range(len(geoms)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(geoms)):
        for j in range(i + 1, len(geoms)):
            a, b = geoms[i], geoms[j]
            if a[3] != b[3] and a[0].intersects(b[0]) and a[0].intersection(b[0]).area >= min_share * min(a[0].area, b[0].area):
                parent[find(i)] = find(j)
    groups: dict[int, list] = {}
    for i in range(len(geoms)):
        groups.setdefault(find(i), []).append(geoms[i])
    out = []
    for members in groups.values():
        conf, cls = max(((c, cl) for _, c, cl, _ in members), key=lambda s: s[0] or 0)
        u = members[0][0] if len(members) == 1 else unary_union([g for g, _, _, _ in members])
        big = max(S.parts(u), key=lambda q: q.area)      # a union of overlapping pieces is one part; keep the largest otherwise
        out.append((list(big.exterior.coords)[:-1], conf, cls))
    return out


def shift_pred(p: dict, dx: float, dy: float) -> dict:
    q = dict(p)
    if "x" in q and "y" in q:
        q["x"], q["y"] = q["x"] + dx, q["y"] + dy
    if q.get("points"):
        q["points"] = [{"x": a["x"] + dx, "y": a["y"] + dy} for a in q["points"]]
    q.pop("rect", None)
    return q


def station_result(tile_results, k: float, with_rect: bool) -> list:
    """Combine the raw results of all tiles of one station into one raw result in crop coordinates.
    tile_results: [(x, y, raw)] with (x, y) the tile's offset in zoom-21 station px; k = zoom-21 px per crop px."""
    fields: dict[str, list] = {}
    for ti, (x, y, raw) in enumerate(tile_results):
        node = raw[0] if isinstance(raw, list) and raw else raw
        if not isinstance(node, dict):
            continue
        for key, val in node.items():
            preds = val.get("predictions") if isinstance(val, dict) else None
            if isinstance(preds, list):
                fields.setdefault(key, []).extend({**shift_pred(p, x, y), "_tile": ti} for p in preds)
    out = {}
    for key, preds in fields.items():
        with_pts = [p for p in preds if p.get("points")]
        if with_pts:      # masks: merge duplicates from overlapping tiles
            merged = merge_polygons([([(a["x"], a["y"]) for a in p["points"]], p.get("confidence"), p.get("class", ""), p["_tile"]) for p in with_pts])
            new = []
            for pts, conf, cls in merged:
                a = np.array(pts, float) / k
                d = {"points": [{"x": float(u), "y": float(v)} for u, v in a], "confidence": conf, "class": cls,
                     "x": float(a[:, 0].mean()), "y": float(a[:, 1].mean())}
                if with_rect and key == "predictions":
                    d["rect"] = cv2.boxPoints(cv2.minAreaRect(a.astype(np.float32))).tolist()
                new.append(d)
            out[key] = {"predictions": new}
        else:             # boxes only (detector output): kept to tell "nothing detected" from "detected"
            out[key] = {"predictions": [{**{a: b for a, b in p.items() if a != "_tile"}, **{c: p[c] / k for c in ("x", "y", "width", "height") if c in p}} for p in preds]}
    for key in ("predictions",):
        out.setdefault(key, {"predictions": []})
    return [out]


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="output/benchmark_tiled")
    ap.add_argument("--base-raw", default="output/benchmark_commercial/raw", help="existing single-crop raw cache (zoom-21 stations are copied from here)")
    ap.add_argument("--workflows", default=",".join(k for k in B.WORKFLOWS if not k.endswith("_raw")), help="comma list of workflow keys")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-px", type=int, default=MAX_PX)
    ap.add_argument("--overlap", type=int, default=OVERLAP)
    ap.add_argument("--dry-run", action="store_true", help="plan, registration and imagery check only; no Roboflow call")
    args = ap.parse_args()

    out = ROOT / args.out
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    wf_ids = list(dict.fromkeys(B.WORKFLOWS[k][0] for k in args.workflows.split(",")))
    truth = at.archived_sites()
    rows = [r for r in at.load_sites("commercial") if r["site_id"] in truth]
    large = [r for r in rows if int(r["zoom"]) < REF_Z]
    print(f"{len(rows)} archived commercial stations: {len(rows) - len(large)} single zoom-21 crops, {len(large)} to tile at zoom {REF_Z}")

    plans, log = [], []
    for r in rows:
        zs, w, h = int(r["zoom"]), int(r["width_px"]), int(r["height_px"])
        if zs == REF_Z:
            log.append([r["site_id"], zs, w, h, 1, 1, w, h, "", 0])
            continue
        k = 2 ** (REF_Z - zs)
        x21, y21, score = locate_crop(r)
        tiles = plan_tiles(w * k, h * k, args.max_px, args.overlap)
        nx, ny = len(plan_axis(w * k, args.max_px, args.overlap)), len(plan_axis(h * k, args.max_px, args.overlap))
        miss = 0
        files = []
        for i, (tx, ty, tw, th) in enumerate(tiles):
            f = out / "tiles" / f"{r['site_id']}_t{i:02d}.png"
            if not f.exists():
                img, m = grid_image(x21 + tx, y21 + ty, tw, th, REF_Z, allow_fetch=not args.dry_run)
                miss += m
                if not m:
                    img.save(f)
            files.append((tx, ty, f))
        log.append([r["site_id"], zs, w * k, h * k, nx, ny, tiles[0][2], tiles[0][3], round(score, 4), miss])
        plans.append(dict(row=r, k=k, tiles=files))
        print(f"  {r['site_id']}: z{zs} {w}x{h} -> z21 {w * k}x{h * k}, {nx}x{ny} tiles of {tiles[0][2]}x{tiles[0][3]}, "
              f"registration {score:.3f}" + (f", {miss} zoom-21 map tiles not cached" if miss else ""))
        if score < 0.8:   # correct matches score 0.87-0.99 (the crop and the scan tiles are different Nearmap requests)
            raise SystemExit(f"{r['site_id']}: crop not located (score {score:.2f}); stop")
    with open(out / "tiling.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["site_id", "zoom_single_crop", "width_z21", "height_z21", "tiles_x", "tiles_y", "tile_w", "tile_h", "registration_score", "map_tiles_missing"])
        wr.writerows(log)
    n_tiles = sum(len(p["tiles"]) for p in plans)
    print(f"{n_tiles} tiles x {len(wf_ids)} workflows = {n_tiles * len(wf_ids)} workflow calls (cached ones are skipped); plan -> {out / 'tiling.csv'}")
    if args.dry_run:
        return

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit("Set ROBOFLOW_API_KEY in this terminal before running (or use --dry-run).")
    from inference_sdk import InferenceHTTPClient
    local = threading.local()

    def client():
        if not hasattr(local, "c"):
            local.c = InferenceHTTPClient(api_url=os.environ.get("ROBOFLOW_API_URL", "https://serverless.roboflow.com"), api_key=api_key)
        return local.c

    jobs = [(wf, f) for wf in wf_ids for p in plans for _, _, f in p["tiles"]]
    for wf in wf_ids:
        (out / "tiles_raw" / wf).mkdir(parents=True, exist_ok=True)
        (out / "raw" / wf).mkdir(parents=True, exist_ok=True)
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(lambda j: B.run_one(client(), j[0], j[1], out / "tiles_raw" / j[0]), j): j for j in jobs}
        for n, fu in enumerate(as_completed(futs), start=1):
            try:
                fu.result()
            except Exception as e:
                failed.append(futs[fu])
                print(f"[{futs[fu][0]}] {futs[fu][1].name}: {str(e).replace(api_key, '[redacted]')}")
            if n % 20 == 0 or n == len(jobs):
                print(f"workflow calls {n}/{len(jobs)}")
    if failed:
        raise SystemExit(f"{len(failed)} workflow calls failed; rerun to retry them (finished calls are cached). No station result written.")

    for wf in wf_ids:
        base = ROOT / args.base_raw / wf
        for r in rows:                      # zoom-21 single crops: reuse the existing result unchanged
            if int(r["zoom"]) == REF_Z:
                src = B.cache_file(base, at.SITES / r["image"])
                if src.exists():
                    shutil.copyfile(src, out / "raw" / wf / src.name)
        for p in plans:
            res = [(tx, ty, json.loads(B.cache_file(out / "tiles_raw" / wf, f).read_text())) for tx, ty, f in p["tiles"]]
            merged = station_result(res, p["k"], with_rect="obb" in wf)
            B.cache_file(out / "raw" / wf, at.SITES / p["row"]["image"]).write_text(json.dumps(merged))
    print(f"done -> {out / 'raw'}\nnext: python eval_arrays.py --raw {args.out}/raw --out output/eval_arrays_tiled")


if __name__ == "__main__":
    main()
