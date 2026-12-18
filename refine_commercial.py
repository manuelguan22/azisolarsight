"""Refine commercial station outlines so (nearly) every panel / array on the roof is in the site mask.

The suburb scan runs SAM3 at zoom 20 with confidence 0.4; on large warehouse roofs that misses
rows of panels, so station outlines (yellow) are often incomplete. This script rescans each
commercial station's whole OSM building (fallback: the old outline + 10 m) at zoom 21 with a lower
confidence (default 0.25), keeps detections lying mostly on that region, merges them with the old
outline, and re-cuts the crop / mask / overlay at the station's auto zoom.

PV check (applied to every new detection AND every part of the old outline, so false positives
from the original scan are removed too). A region looks like PV if
  texture >= --min-texture (5)   AND   (dark share >= --min-dark (0.3)  OR  blue (B-R) >= --min-blue (10))
- texture = mean |gray - 5x5 box mean| of the region (dark pixels if it is mostly dark):
  module grids are textured, shadows are uniform (roof-step shadow 3.8; PV 5.4-21).
- dark share = share of pixels with gray < 90: black / dark-blue modules (0.5-0.96).
- blue = mean(B - R): light-blue or sun-glinted modules are bright but bluish (+15 to +33);
  bare metal / concrete roofs are neutral or brownish (e.g. -18).
Calibrated on stations 5637, 2662, 4608, 0848, 6649, 3519, 2571 (see README).
"""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from shapely.affinity import scale
from shapely.geometry import Polygon
from shapely.ops import transform, unary_union
from shapely.strtree import STRtree

import scan_sites as S

REF_Z = 21
ROOT = S.ROOT
SITES = ROOT / "data" / "sites"
BACKUP = ROOT / "data" / "sites_commercial_pre_refine"


def buildings_at(z, suburb):
    """OSM buildings {id: geom (world px at z)}; same Overpass query (and cache) as scan_sites.py."""
    area = transform(lambda x, y: S.world_px(y, x, S.SCAN_Z), S.suburb_boundary(suburb))
    minx, miny, maxx, maxy = area.bounds
    n_lat, w_lon = S.px_latlon(minx, miny, S.SCAN_Z)
    s_lat, e_lon = S.px_latlon(maxx, maxy, S.SCAN_Z)
    b, _ = S.osm_polygons(S.osm_features(s_lat, w_lon, n_lat, e_lon), z)
    return {x["id"]: x["geom"] for x in b}


def old_outline(row, z):
    """Current site mask -> polygon in world px at zoom z.

    sites.csv lat/lon is the outline centroid, so the crop origin = centroid - mask centroid.
    """
    zs = int(row["zoom"])
    m = cv2.imread(str(SITES / "masks" / f"{row['site_id']}_mask.png"), cv2.IMREAD_GRAYSCALE) > 0
    mo = cv2.moments(m.astype(np.uint8), binaryImage=True)
    cx, cy = mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]
    wx, wy = S.world_px(float(row["lat"]), float(row["lon"]), zs)
    ox, oy, f = wx - cx, wy - cy, 2 ** (z - zs)
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = [Polygon([((ox + x) * f, (oy + y) * f) for x, y in c[:, 0]]).buffer(0) for c in cs if len(c) >= 3]
    return unary_union(polys)


def pv_look(poly, tiles, stride, cache, dark_gray):
    """(dark share, texture, blue B-R) of the polygon's zoom-21 pixels (from the cached scan tiles)."""
    n = dark = 0
    tex_dark = tex_all = blue = 0.0
    for t in tiles:
        tb = S.tile_box(t, stride)
        if not tb.intersects(poly):
            continue
        lat, lon = S.px_latlon(t[0] * stride + S.TILE / 2, t[1] * stride + S.TILE / 2, REF_Z)
        f = cache / f"z{REF_Z}_{lat:.7f}_{lon:.7f}_{S.TILE}x{S.TILE}.png"
        if not f.exists():
            continue
        rgb = Image.open(f).convert("RGB")
        gray = rgb.convert("L")
        img = np.array(gray).astype(float)
        a = np.array(rgb).astype(float)
        texture = np.abs(img - np.array(gray.filter(ImageFilter.BoxBlur(2))).astype(float))
        m = Image.new("L", (S.TILE, S.TILE), 0)
        d = ImageDraw.Draw(m)
        for q in S.parts(poly.intersection(tb)):
            d.polygon([(x - t[0] * stride, y - t[1] * stride) for x, y in q.exterior.coords], fill=1)
        sel = np.array(m, bool)
        v, tx = img[sel], texture[sel]
        d = v < dark_gray
        n += v.size
        dark += int(d.sum())
        tex_dark += float(tx[d].sum())
        tex_all += float(tx.sum())
        blue += float((a[..., 2][sel] - a[..., 0][sel]).sum())
    if not n:
        return None, None, None
    tex = tex_dark / dark if dark / n >= 0.5 else tex_all / n
    return dark / n, tex, blue / n


def overlay(crop, mask, thick):
    prev = crop.copy()
    edge = mask.filter(ImageFilter.FIND_EDGES).point(lambda v: 255 if v > 0 else 0)
    if thick:
        edge = edge.filter(ImageFilter.MaxFilter(3))
    prev.paste((255, 220, 0), mask=edge)
    return prev


def side_by_side(a, b, label_a, label_b, max_w=2400):
    h = max(a.height, b.height)
    out = Image.new("RGB", (a.width + b.width + 20, h + 40), (30, 30, 30))
    out.paste(a, (0, 40))
    out.paste(b, (a.width + 20, 40))
    d = ImageDraw.Draw(out)
    d.text((10, 10), label_a, fill=(255, 255, 255))
    d.text((a.width + 30, 10), label_b, fill=(255, 255, 255))
    if out.width > max_w:
        out = out.resize((max_w, int(out.height * max_w / out.width)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suburb", default="Marsden Park, New South Wales, Australia")
    ap.add_argument("--confidence", type=float, default=0.25, help="SAM3 confidence for the rescan")
    ap.add_argument("--overlap-px", type=int, default=192, help="zoom-21 tile overlap (192 px = ~12 m)")
    ap.add_argument("--min-on-roof", type=float, default=0.5,
                    help="keep a detection if at least this share of it lies on the station region")
    ap.add_argument("--min-dark", type=float, default=0.3,
                    help="keep a detection / old outline part only if this share of its pixels is dark")
    ap.add_argument("--dark-gray", type=int, default=90, help="gray level below which a pixel counts as dark")
    ap.add_argument("--min-texture", type=float, default=5.0,
                    help="min mean local texture (rejects uniform shadows)")
    ap.add_argument("--min-blue", type=float, default=10.0,
                    help="min mean B-R for bright PV (light-blue / sun-glinted modules)")
    ap.add_argument("--min-piece-m2", type=float, default=1.0, help="drop detections smaller than this")
    ap.add_argument("--no-building-buffer-m", type=float, default=10.0,
                    help="region for stations without an OSM building: old outline + this")
    ap.add_argument("--margin-m", type=float, default=8.0)
    ap.add_argument("--max-px", type=int, default=2048)
    ap.add_argument("--min-zoom", type=int, default=18)
    ap.add_argument("--gap-m", type=float, default=0.6, help="for counting arrays in the new outline")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sites", default="", help="comma list of site_ids (default: all commercial)")
    ap.add_argument("--include-excluded", action="store_true", help="also refine sites excluded in truth.csv")
    ap.add_argument("--apply", action="store_true", help="write into data/sites (after a backup)")
    args = ap.parse_args()

    with open(SITES / "sites.csv", newline="") as f:
        all_rows = list(csv.DictReader(f))
    truth = {}
    if (ROOT / "data" / "truth.csv").exists():
        with open(ROOT / "data" / "truth.csv", newline="") as f:
            truth = {r["image"]: r for r in csv.DictReader(f)}
    want = set(filter(None, args.sites.split(",")))
    rows = [r for r in all_rows if r["type_guess"] == "commercial" and (not want or r["site_id"] in want)
            and (args.include_excluded or not truth.get(r["image"], {}).get("exclude"))]
    print(f"{len(rows)} commercial stations to refine")

    blds = buildings_at(REF_Z, args.suburb)
    stride = S.TILE - args.overlap_px
    plans = []
    for r in rows:
        lat = float(r["lat"])
        res = S.gsd(lat, REF_Z)
        old = old_outline(r, REF_Z)
        region = None
        b = blds.get(r["osm_building"])
        region = (b.buffer(3 / res).union(old) if b is not None
                  else old.buffer(args.no_building_buffer_m / res))
        plans.append(dict(row=r, lat=lat, res=res, old=old, region=region, tiles=S.tiles_for(region, stride),
                          source="osm_building" if b is not None else "outline_buffer"))
    tiles = sorted({t for p in plans for t in p["tiles"]})
    print(f"{len(tiles)} zoom-{REF_Z} tiles (confidence {args.confidence})")

    det_cache = ROOT / "data" / f"refine_detections_z{REF_Z}_c{args.confidence:g}"
    det = S.scan_tiles(tiles, stride, REF_Z, ROOT / "data" / "nearmap_cache", det_cache, None,
                       args.confidence, args.workers)
    pieces = []
    for (tx, ty), polys in det.items():
        for pts, _c in polys:
            p = Polygon([(tx * stride + x, ty * stride + y) for x, y in pts]).buffer(0)
            pieces.extend(S.parts(p))
    tree = STRtree(pieces) if pieces else None

    review = ROOT / "output" / "refine_review"
    review.mkdir(parents=True, exist_ok=True)
    if args.apply:
        for sub in ("", "masks", "previews"):
            (BACKUP / sub).mkdir(parents=True, exist_ok=True)
        if not (BACKUP / "sites.csv").exists():
            shutil.copy2(SITES / "sites.csv", BACKUP / "sites.csv")
    by_id = {r["site_id"]: r for r in all_rows}
    report = []
    for p in plans:
        r, res, region = p["row"], p["res"], p["region"]
        sid = r["site_id"]
        cache = S.ROOT / "data" / "nearmap_cache"

        def dark_enough(q):  # looks like PV: textured AND (dark OR bluish); not bare roof, not shadow
            fr, tx, bl = pv_look(q, p["tiles"], stride, cache, args.dark_gray)
            if fr is None:  # no imagery: cannot judge, keep
                return True
            return tx >= args.min_texture and (fr >= args.min_dark or bl >= args.min_blue)

        old_parts = S.parts(p["old"])
        old_keep = [q for q in old_parts if dark_enough(q)]
        kept = []
        if tree is not None:
            for i in tree.query(region, predicate="intersects"):
                q = pieces[int(i)]
                if (q.area * res * res >= args.min_piece_m2
                        and q.intersection(region).area >= args.min_on_roof * q.area and dark_enough(q)):
                    kept.append(q)
        if not old_keep and not kept:  # nothing passes: keep the old outline rather than an empty site
            old_keep = old_parts
        dropped_old = sum(q.area for q in old_parts if q not in old_keep) * res * res
        new = unary_union(old_keep + kept)
        g20 = scale(new, 2 ** (S.SCAN_Z - REF_Z), 2 ** (S.SCAN_Z - REF_Z), origin=(0, 0))
        c = g20.centroid
        lat, lon = S.px_latlon(c.x, c.y, S.SCAN_Z)
        zs = S.auto_zoom(g20, lat, args.margin_m, args.max_px, args.min_zoom)
        crop, mask, rs = S.cut_site(g20, zs, args.margin_m, lat, S.ROOT / "data" / "nearmap_cache", None)
        new_prev = overlay(crop, mask, zs < 20)
        old_prev = Image.open(SITES / "previews" / f"{sid}_overlay.png").convert("RGB")
        a_old, a_new = p["old"].area * res * res, new.area * res * res
        side_by_side(old_prev, new_prev, f"{sid} before: {a_old:.0f} m2, z{r['zoom']}",
                     f"after: {a_new:.0f} m2, z{zs} (region: {p['source']})").save(review / f"{sid}.png")
        report.append((sid, a_old, a_new, r["zoom"], zs))
        if dropped_old > 1:
            print(f"{sid}: dropped {dropped_old:.0f} m2 of non-PV-looking area from the old outline")
        if args.apply:
            for src, dst in ((SITES / f"{sid}.png", BACKUP / f"{sid}.png"),
                             (SITES / "masks" / f"{sid}_mask.png", BACKUP / "masks" / f"{sid}_mask.png"),
                             (SITES / "previews" / f"{sid}_overlay.png",
                              BACKUP / "previews" / f"{sid}_overlay.png")):
                if not dst.exists():  # keep the original from the first refine
                    shutil.copy2(src, dst)
            crop.save(SITES / f"{sid}.png")
            mask.save(SITES / "masks" / f"{sid}_mask.png")
            new_prev.save(SITES / "previews" / f"{sid}_overlay.png")
            minx, miny, maxx, maxy = g20.bounds
            r20 = S.gsd(lat, S.SCAN_Z)
            by_id[sid].update(
                lat=round(lat, 7), lon=round(lon, 7), area_m2=round(a_new, 1),
                n_arrays=len(S.parts(new.buffer(args.gap_m / res / 2, resolution=2))),
                extent_w_m=round((maxx - minx) * r20, 1), extent_h_m=round((maxy - miny) * r20, 1),
                zoom=zs, gsd_m=round(rs, 4), width_px=crop.width, height_px=crop.height,
                refine=f"z{REF_Z}_c{args.confidence:g}_{p['source']}")
        print(f"{sid}: {a_old:7.0f} -> {a_new:7.0f} m2  z{r['zoom']} -> z{zs}  ({p['source']})")

    if args.apply:
        fields = list(all_rows[0].keys()) + (["refine"] if "refine" not in all_rows[0] else [])
        with open(SITES / "sites.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(all_rows)
    grew = sum(1 for _, a, b, _, _ in report if b > a * 1.05)
    print(f"{len(report)} stations; {grew} grew by >5 %; before/after images -> {review}"
          + ("" if args.apply else "  (review only; rerun with --apply to write data/sites)"))


if __name__ == "__main__":
    main()
