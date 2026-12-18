"""Scan a suburb (or a square area) in Nearmap imagery, find PV systems, and cut one image per site.

Site definition
---------------
- residential: one PV array (panels closer than --gap-m; normally one roof face), zoom-21 crop.
- commercial : one *station* = all arrays on the same OSM building footprint (fallback: commercial
  arrays closer than --station-gap-m), cropped at the highest zoom in [--min-zoom, 21] that fits
  the whole station (plus margin) into --max-px pixels.

Pipeline
--------
1. Area: OSM suburb boundary (--suburb, default Marsden Park NSW) or a square (--center/--size-m).
   Default: every tile touching the area (all PV in the suburb). --builtup-only keeps only tiles
   touching OSM built-up land: residential / industrial / commercial / retail landuse, or any OSM
   building + 30 m.
2. --preview: overview map with the area outline (red) and the tiles to scan (yellow). Check it first.
3. Scan the tiles at zoom 20 (1024 px Nearmap static maps on a global grid, so caches are reused)
   with the SAM3 workflow, --workers requests in parallel. Neighbouring tiles overlap by
   --overlap-px (default 128 px = ~16 m), so a panel cut by one tile edge is seen whole in the
   next tile; overlapping detections are merged by polygon union.
4. Vector grouping: panels -> arrays (--gap-m) -> installations (--install-gap-m).
5. Classify each array with OSM: building tag / footprint area, then landuse, then installation area.
6. Sample: every commercial station (default) + residential arrays (one per installation) up to
   --total-sites in all. --all: every station and every residential array becomes a site, in a
   seeded random order, so any measured prefix is a random sample of all PV in the area.
7. Crop, target mask, outline preview, street address (OSM Nominatim), sites.csv, sites_map.png,
   blank rows in data/truth.csv; measure each site with measure_sites.py.
8. Inventory of every array found (not only the sampled sites): all_arrays.csv, all_arrays.geojson,
   all_arrays_map.png.

Usage (run where NEARMAP_API_KEY and ROBOFLOW_API_KEY are set)
-----
python scan_sites.py --preview
python scan_sites.py                      # whole suburb; all commercial stations + residential up to 100 sites
python scan_sites.py --all --no-geocode   # every array/station in the suburb is a site (full truth)
python scan_sites.py --center=-33.7204,150.8306 --size-m 1500   # square area
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import random
import re
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import certifi
from PIL import Image, ImageDraw, ImageFilter
from shapely.geometry import Point, Polygon, box, shape
from shapely.ops import transform, unary_union
from shapely.prepared import prep
from shapely.strtree import STRtree

TILE = 1024  # px per Nearmap static map request
WORKSPACE = "manuel-guan-s-workspace"
DETECT_WORKFLOW = "pv-bench-sam3-seg"
ROOT = Path(__file__).resolve().parent


# ---------------- Web Mercator helpers ----------------
def world_px(lat: float, lon: float, z: int) -> tuple[float, float]:
    n = 256 * 2**z
    x = (lon + 180.0) / 360.0 * n
    s = math.sin(math.radians(lat))
    y = (0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * n
    return x, y


def px_latlon(x: float, y: float, z: int) -> tuple[float, float]:
    n = 256 * 2**z
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return lat, lon


def gsd(lat: float, z: int) -> float:
    """Metres per pixel."""
    return 156543.03392 * math.cos(math.radians(lat)) / 2**z


# ---------------- Nearmap ----------------
def nearmap_url(lat, lon, z, w=TILE, h=TILE, date=None):
    key = os.environ.get("NEARMAP_API_KEY") or os.environ.get("MAP_API_KEY")
    if not key:
        raise SystemExit("Set NEARMAP_API_KEY first")
    host = os.environ.get("NEARMAP_HOST") or "au0.nearmap.com"
    q = {"center": f"{lat},{lon}", "size": f"{w}x{h}", "zoom": str(z), "httpauth": "false", "apikey": key}
    if date:
        q["date"] = date
    return f"https://{host}/staticmap?{urllib.parse.urlencode(q)}"


def fetch(lat, lon, z, cache: Path, date=None, w=TILE, h=TILE) -> Image.Image:
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / f"z{z}_{lat:.7f}_{lon:.7f}_{w}x{h}.png"
    if f.exists():
        return Image.open(f).convert("RGB")
    api_key = os.environ.get("NEARMAP_API_KEY") or os.environ.get("MAP_API_KEY") or ""
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    tries = 6  # network errors back off 2, 4, 8, 16, 32 s (survives short Wi-Fi / DNS drops)
    for attempt in range(tries):
        try:
            req = urllib.request.Request(nearmap_url(lat, lon, z, w, h, date), headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60, context=ssl_context) as r:
                img = Image.open(io.BytesIO(r.read())).convert("RGB")
            img.save(f)
            return img
        except urllib.error.HTTPError as e:
            if e.code in {401, 403}:
                raise RuntimeError(
                    f"Nearmap rejected the API key (HTTP {e.code}). "
                    "Check that it is active and authorized for Static Maps."
                ) from None
            if attempt == tries - 1:
                raise RuntimeError(
                    f"Nearmap request failed at {lat},{lon} z{z}: HTTP {e.code} {e.reason}"
                ) from None
            time.sleep(2 ** (attempt + 1))
        except Exception as e:  # retry, then give up loudly
            if attempt == tries - 1:
                safe_error = str(e).replace(api_key, "[redacted]") if api_key else str(e)
                raise RuntimeError(
                    f"Nearmap request failed at {lat},{lon} z{z}: {safe_error}"
                ) from None
            time.sleep(2 ** (attempt + 1))


def mosaic(cx_px, cy_px, w_px, h_px, z, cache, date=None):
    """Stitch TILE-sized static maps covering a box given in world pixels at zoom z.

    Returns (image, x0, y0) where (x0, y0) is the world-pixel of the image's top-left.
    """
    nx, ny = max(1, math.ceil(w_px / TILE)), max(1, math.ceil(h_px / TILE))
    x0, y0 = cx_px - nx * TILE / 2, cy_px - ny * TILE / 2
    out = Image.new("RGB", (nx * TILE, ny * TILE))
    tiles = []
    for j in range(ny):
        for i in range(nx):
            tx, ty = x0 + (i + 0.5) * TILE, y0 + (j + 0.5) * TILE
            lat, lon = px_latlon(tx, ty, z)
            out.paste(fetch(lat, lon, z, cache, date), (i * TILE, j * TILE))
            tiles.append((i, j, lat, lon))
    return out, x0, y0, tiles


# ---------------- detection ----------------
def detect_polygons(client, img: Image.Image, tmp: Path, confidence: float):
    img.save(tmp)
    res = client.run_workflow(
        workspace_name=WORKSPACE, workflow_id=DETECT_WORKFLOW,
        images={"image": str(tmp)}, parameters={"confidence": confidence},
    )
    node = res[0] if isinstance(res, list) else res
    preds = (node.get("predictions") or {}).get("predictions", []) if isinstance(node, dict) else []
    out = []
    for p in preds:
        pts = [(q["x"], q["y"]) for q in p.get("points", [])]
        if len(pts) >= 3:
            out.append((pts, float(p.get("confidence", 0))))
    return out


def parts(geom):
    """Polygons of a Polygon / MultiPolygon / GeometryCollection."""
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    return [g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon"]


# ---------------- OpenStreetMap ----------------
OSM_DIR = ROOT / "data" / "osm"
UA = {"User-Agent": "unsw-pv-azimuth-thesis/0.1 (research)"}
# building tags that are never treated as commercial / non-residential
RES_TAGS = {"house", "residential", "detached", "semidetached_house", "terrace", "apartments",
            "bungalow", "static_caravan", "garage", "garages", "shed", "carport", "roof", "hut"}
# building tags that are always non-residential ("commercial" in this project)
NONRES_TAGS = {"warehouse", "industrial", "commercial", "retail", "office", "supermarket",
               "manufacture", "factory", "hangar", "school", "kindergarten", "university",
               "college", "hospital", "public", "civic", "government", "church", "sports_centre",
               "sports_hall", "data_center", "transportation", "train_station", "service"}
COMMERCIAL_LANDUSE = {"industrial", "commercial", "retail"}


def http_json(url, data=None):
    ctx = ssl.create_default_context(cafile=certifi.where())
    req = urllib.request.Request(url, data=data, headers=UA)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=240, context=ctx) as r:
                return json.load(r)
        except Exception:
            if attempt == 2:
                raise
            time.sleep(10)


def cached_json(name, fn):
    OSM_DIR.mkdir(parents=True, exist_ok=True)
    f = OSM_DIR / name
    if f.exists():
        return json.loads(f.read_text())
    d = fn()
    f.write_text(json.dumps(d))
    return d


def suburb_boundary(name):
    """Administrative boundary (lon/lat shapely geometry) from OSM Nominatim."""
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    url = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode(
        {"q": name, "format": "jsonv2", "polygon_geojson": 1, "limit": 5})
    for x in cached_json(f"boundary_{slug}.json", lambda: http_json(url)):
        if x.get("type") == "administrative" and x["geojson"]["type"] in ("Polygon", "MultiPolygon"):
            return shape(x["geojson"])
    raise SystemExit(f"No administrative boundary found in OSM for {name!r}")


def osm_features(s, w, n, e):
    q = f"""[out:json][timeout:240];
(way["building"]({s},{w},{n},{e});
 relation["building"]({s},{w},{n},{e});
 way["landuse"~"^(residential|industrial|commercial|retail)$"]({s},{w},{n},{e});
 relation["landuse"~"^(residential|industrial|commercial|retail)$"]({s},{w},{n},{e}););
out geom;"""
    data = urllib.parse.urlencode({"data": q}).encode()
    return cached_json(f"overpass_{s:.4f}_{w:.4f}_{n:.4f}_{e:.4f}.json",
                       lambda: http_json("https://overpass-api.de/api/interpreter", data))


def osm_polygons(data, z):
    """-> (buildings, landuse): lists of {id, tags, geom} with geometry in world px at zoom z."""
    buildings, landuse = [], []
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        if el["type"] == "way":
            rings = [el.get("geometry", [])]
        else:  # relation: closed outer members only
            rings = [m.get("geometry", []) for m in el.get("members", []) if m.get("role") == "outer"]
        for g in rings:
            if len(g) < 4 or (g[0]["lat"], g[0]["lon"]) != (g[-1]["lat"], g[-1]["lon"]):
                continue
            poly = Polygon([world_px(p["lat"], p["lon"], z) for p in g]).buffer(0)
            if poly.is_empty:
                continue
            item = dict(id=f"{el['type']}/{el['id']}", tags=tags, geom=poly)
            (buildings if "building" in tags else landuse).append(item)
    return buildings, landuse


def reverse_address(lat, lon, cache: dict):
    """Street address from OSM Nominatim (cached; at most one request per second)."""
    k = f"{lat:.6f},{lon:.6f}"
    if k not in cache:
        url = ("https://nominatim.openstreetmap.org/reverse?format=jsonv2&zoom=18&addressdetails=1&"
               f"lat={lat}&lon={lon}")
        try:
            a = http_json(url).get("address", {})
            street = " ".join(x for x in (a.get("house_number"), a.get("road")) if x)
            place = a.get("suburb") or a.get("town") or a.get("city") or ""
            cache[k] = ", ".join(x for x in (street, f"{place} NSW {a.get('postcode', '')}".strip()) if x)
        except Exception as e:
            print(f"address lookup failed at {k}: {e}")
            return ""
        time.sleep(1.1)
    return cache[k]


# ---------------- scanning ----------------
# Tile (tx, ty) covers world px [tx*stride, tx*stride + TILE) at scan zoom; stride = TILE - overlap,
# so neighbours overlap by `overlap` px. The grid is anchored at world px 0, so caches are reused
# by any later run with the same overlap (overlap 0 = the original non-overlapping grid).
def tile_box(t, stride):
    return box(t[0] * stride, t[1] * stride, t[0] * stride + TILE, t[1] * stride + TILE)


def tiles_for(area, stride, keep=None):
    """Global-grid tiles (tx, ty) at scan zoom that touch `area` (and `keep`, if given)."""
    pa, pk = prep(area), prep(keep) if keep is not None else None
    minx, miny, maxx, maxy = area.bounds
    out = []
    for ty in range(math.floor((miny - TILE) / stride), math.floor(maxy / stride) + 1):
        for tx in range(math.floor((minx - TILE) / stride), math.floor(maxx / stride) + 1):
            b = tile_box((tx, ty), stride)
            if pa.intersects(b) and (pk is None or pk.intersects(b)):
                out.append((tx, ty))
    return out


def scan_tiles(tiles, stride, z, cache, det_cache, date, confidence, workers):
    """Run SAM3 on every tile; returns {(tx, ty): [(points, conf), ...]} for tiles that succeeded."""
    from inference_sdk import InferenceHTTPClient

    local = threading.local()

    def client():
        if not hasattr(local, "c"):
            local.c = InferenceHTTPClient(
                api_url=os.environ.get("ROBOFLOW_API_URL", "https://serverless.roboflow.com"),
                api_key=os.environ["ROBOFLOW_API_KEY"])
        return local.c

    def one(t):
        tx, ty = t
        lat, lon = px_latlon(tx * stride + TILE / 2, ty * stride + TILE / 2, z)
        jf = det_cache / f"z{z}_{lat:.7f}_{lon:.7f}.json"
        if jf.exists():
            return t, json.loads(jf.read_text())
        img = fetch(lat, lon, z, cache, date)
        tmp = det_cache / f"_tmp_{tx}_{ty}.png"
        polys = detect_polygons(client(), img, tmp, confidence)
        tmp.unlink(missing_ok=True)
        jf.write_text(json.dumps(polys))
        return t, polys

    det_cache.mkdir(parents=True, exist_ok=True)
    out, failed = {}, []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, t): t for t in tiles}
        for k, f in enumerate(as_completed(futs), start=1):
            try:
                t, polys = f.result()
                out[t] = polys
            except Exception as e:  # keep going; the tile counts as not scanned
                failed.append(futs[f])
                print(f"tile {futs[f]} failed: {e}")
            if k % 25 == 0 or k == len(tiles):
                print(f"tiles {k}/{len(tiles)} ({sum(len(v) for v in out.values())} panels so far)")
    if failed:
        print(f"{len(failed)} tiles failed; rerun to retry them (successful tiles are cached)")
    return out


def overview(area, tiles, stride, cache, date, sites=None, max_side=3072, dot=5):
    """Low-zoom map of the area: outline red, scanned tiles yellow, sites as dots."""
    minx, miny, maxx, maxy = area.bounds
    zo = 17
    while zo > 12 and max(maxx - minx, maxy - miny) * 2 ** (zo - SCAN_Z) > max_side:
        zo -= 1
    s = 2 ** (zo - SCAN_Z)
    img, x0, y0, _ = mosaic((minx + maxx) / 2 * s, (miny + maxy) / 2 * s,
                            (maxx - minx) * s, (maxy - miny) * s, zo, cache, date)
    d = ImageDraw.Draw(img, "RGBA")

    def f(x, y):
        return x * s - x0, y * s - y0

    for t in tiles:
        x0t, y0t, x1t, y1t = tile_box(t, stride).bounds
        d.rectangle([*f(x0t, y0t), *f(x1t, y1t)], outline=(255, 220, 0, 150))
    for p in parts(area):
        d.line([f(*c) for c in p.exterior.coords], fill=(255, 0, 0, 255), width=3)
    for st in sites or []:
        x, y = f(*st["xy"])
        col = (255, 40, 40, 255) if st["type"] == "commercial" else (0, 220, 255, 255)
        d.ellipse([x - dot, y - dot, x + dot, y + dot], fill=col, outline=(0, 0, 0, 255))
    return img


# ---------------- site crops ----------------
def cut_site(geom, zs, margin_m, lat, cache, date):
    """Crop around `geom` (world px at scan zoom) at zoom zs; returns (crop, mask, gsd)."""
    rs = gsd(lat, zs)
    k = 2 ** (zs - SCAN_Z)
    m = margin_m / rs
    minx, miny, maxx, maxy = geom.bounds
    x0, y0, x1, y1 = minx * k - m, miny * k - m, maxx * k + m, maxy * k + m
    cw, ch = int(math.ceil(x1 - x0)), int(math.ceil(y1 - y0))
    img, ix0, iy0, _ = mosaic((x0 + x1) / 2, (y0 + y1) / 2, cw, ch, zs, cache, date)
    left, top = int(round(x0 - ix0)), int(round(y0 - iy0))
    crop = img.crop((left, top, left + cw, top + ch))
    ox, oy = ix0 + left, iy0 + top
    mask = Image.new("L", crop.size, 0)
    d = ImageDraw.Draw(mask)
    for p in parts(geom):
        d.polygon([(x * k - ox, y * k - oy) for x, y in p.exterior.coords], fill=255)
        for hole in p.interiors:
            d.polygon([(x * k - ox, y * k - oy) for x, y in hole.coords], fill=0)
    return crop, mask, rs


def auto_zoom(geom, lat, margin_m, max_px, min_zoom):
    """Highest zoom (<= 21) whose crop of geom + margin fits into max_px."""
    minx, miny, maxx, maxy = geom.bounds
    side_m = max(maxx - minx, maxy - miny) * gsd(lat, SCAN_Z) + 2 * margin_m
    for zs in range(21, min_zoom - 1, -1):
        if side_m / gsd(lat, zs) <= max_px:
            return zs
    return min_zoom


# ---------------- inventory ----------------
def write_inventory(arrays, z, res, out, area, tiles, stride, cache, date):
    """Every array found in the scan (not only sampled sites): CSV, GeoJSON (WGS84) and a dot map."""
    rows, feats = [], []
    for i, a in enumerate(sorted(arrays, key=lambda a: (a["geom"].centroid.y, a["geom"].centroid.x))):
        g, c = a["geom"], a["geom"].centroid
        lat, lon = px_latlon(c.x, c.y, z)
        minx, miny, maxx, maxy = g.bounds
        station = ""
        if a["commercial"]:
            station = a["building"]["id"] if a["building"] is not None else a["station"]
        row = dict(
            array_id=f"arr_{i:05d}", lat=round(lat, 7), lon=round(lon, 7),
            type_guess="commercial" if a["commercial"] else "residential",
            class_source=a["class_source"], station=station,
            osm_building=a["building"]["id"] if a["building"] is not None else "",
            building_tag=a["building_tag"], landuse=a["landuse"],
            area_m2=round(g.area * res * res, 1), installation=a["inst"], inst_area_m2=a["inst_area_m2"],
            extent_w_m=round((maxx - minx) * res, 1), extent_h_m=round((maxy - miny) * res, 1),
            edge=int(a["edge"]), site_id=a.get("site_id", ""))
        rows.append(row)
        ll = transform(lambda x, y: tuple(reversed(px_latlon(x, y, z))), g.simplify(0.5))
        feats.append({"type": "Feature", "properties": row, "geometry": ll.__geo_interface__})
    if not rows:
        return
    with open(out / "all_arrays.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / "all_arrays.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    marks = [dict(xy=(a["geom"].centroid.x, a["geom"].centroid.y),
                  type="commercial" if a["commercial"] else "residential") for a in arrays]
    overview(area, tiles, stride, cache, date, marks, dot=2).save(out / "all_arrays_map.png")
    n_com = sum(r["type_guess"] == "commercial" for r in rows)
    print(f"inventory: {len(rows)} arrays ({len(rows) - n_com} residential, {n_com} commercial) "
          f"-> all_arrays.csv / .geojson / all_arrays_map.png")


# ---------------- main ----------------
SCAN_Z = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suburb", default="Marsden Park, New South Wales, Australia",
                    help="OSM suburb name; ignored when --center is given")
    ap.add_argument("--center", default=None, help="LAT,LON of a square area (use --center=-33.7,...)")
    ap.add_argument("--size-m", type=float, default=1500, help="square side length in metres")
    ap.add_argument("--builtup-only", action=argparse.BooleanOptionalAction, default=False,
                    help="scan only tiles touching OSM built-up land (default: the whole area)")
    ap.add_argument("--overlap-px", type=int, default=128,
                    help="overlap between neighbouring scan tiles in zoom-20 px (128 = ~16 m; 0 = none)")
    ap.add_argument("--site-zoom", type=int, default=21, help="zoom of residential array crops")
    ap.add_argument("--min-zoom", type=int, default=18, help="lowest zoom for commercial stations")
    ap.add_argument("--max-px", type=int, default=2048, help="max side of a commercial station crop")
    ap.add_argument("--date", default=None, help="Nearmap survey date YYYY-MM-DD (same survey for all)")
    ap.add_argument("--confidence", type=float, default=0.4)
    ap.add_argument("--workers", type=int, default=4, help="parallel SAM3 requests while scanning")
    ap.add_argument("--gap-m", type=float, default=0.6, help="panels closer than this join one array")
    ap.add_argument("--min-area-m2", type=float, default=6.0, help="drop arrays smaller than ~3 modules")
    ap.add_argument("--install-gap-m", type=float, default=4.0,
                    help="arrays closer than this form one installation (residential sampling unit)")
    ap.add_argument("--station-gap-m", type=float, default=15.0,
                    help="commercial arrays without an OSM building closer than this form one station")
    ap.add_argument("--commercial-building-m2", type=float, default=1000.0,
                    help="untagged OSM building footprint above this = commercial")
    ap.add_argument("--commercial-m2", type=float, default=150.0,
                    help="fallback without OSM data: installation panel area above this = commercial")
    ap.add_argument("--total-sites", type=int, default=100,
                    help="residential arrays fill the dataset up to this many sites")
    ap.add_argument("--all", action="store_true",
                    help="every station and every array becomes a site (shuffled order; ignores the limits below)")
    ap.add_argument("--max-commercial", type=int, default=-1, help="-1 = every commercial station")
    ap.add_argument("--max-residential", type=int, default=-1, help="-1 = fill up to --total-sites")
    ap.add_argument("--margin-m", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-geocode", action="store_true", help="skip street address lookup")
    ap.add_argument("--out", default=str(ROOT / "data" / "sites"))
    ap.add_argument("--preview", action="store_true", help="only download the overview map")
    ap.add_argument("--append", action="store_true",
                    help="add sites to an existing sites.csv / truth.csv instead of starting over")
    args = ap.parse_args()

    z = SCAN_Z
    if not 0 <= args.overlap_px < TILE // 2:
        raise SystemExit(f"--overlap-px must be in [0, {TILE // 2})")
    stride = TILE - args.overlap_px
    out = Path(args.out)
    cache = ROOT / "data" / "nearmap_cache"
    (out / "masks").mkdir(parents=True, exist_ok=True)
    (out / "previews").mkdir(parents=True, exist_ok=True)
    truth = ROOT / "data" / "truth.csv"
    if not args.append and not args.preview and truth.exists():
        with open(truth, newline="") as f:
            if any(r.get("true_azimuth_deg") for r in csv.DictReader(f)):
                raise SystemExit("data/truth.csv already holds measurements; archive it or use --append")

    # ---- 1. area ----
    if args.center:
        lat0, lon0 = map(float, args.center.split(","))
        cx, cy = world_px(lat0, lon0, z)
        half = args.size_m / gsd(lat0, z) / 2
        area = box(cx - half, cy - half, cx + half, cy + half)
        area_name = f"square {args.size_m:.0f} m at {lat0},{lon0}"
    else:
        area = transform(lambda x, y: world_px(y, x, z), suburb_boundary(args.suburb))
        area_name = args.suburb
    minx, miny, maxx, maxy = area.bounds
    n_lat, w_lon = px_latlon(minx, miny, z)
    s_lat, e_lon = px_latlon(maxx, maxy, z)
    lat0 = (n_lat + s_lat) / 2
    res = gsd(lat0, z)
    buildings, landuse = osm_polygons(osm_features(s_lat, w_lon, n_lat, e_lon), z)
    print(f"area: {area_name}, {area.area * res * res / 1e6:.2f} km2; "
          f"OSM: {len(buildings)} buildings, {len(landuse)} landuse polygons")
    keep = None
    if args.builtup_only:
        keep = unary_union([lu["geom"] for lu in landuse] +
                           [b["geom"].buffer(30 / res, resolution=2) for b in buildings])
    tiles = tiles_for(area, stride, keep)
    print(f"{len(tiles)} tiles at zoom {z} ({'built-up only' if keep is not None else 'whole area'}, "
          f"overlap {args.overlap_px} px = {args.overlap_px * res:.1f} m)")

    # ---- 2. preview ----
    ov_name = "aoi_overview.png"
    if args.preview:
        overview(area, tiles, stride, cache, args.date).save(out / ov_name)
        print(f"overview -> {out / ov_name} (red = area, yellow = tiles to scan)")
        return

    # ---- 3. scan ----
    det = scan_tiles(tiles, stride, z, cache, ROOT / "data" / "scan_detections", args.date,
                     args.confidence, args.workers)
    scanned = unary_union([tile_box(t, stride) for t in det])
    core = prep(scanned.buffer(-3))
    panel_list = []
    for (tx, ty), polys in det.items():
        for pts, _c in polys:
            p = Polygon([(tx * stride + x, ty * stride + y) for x, y in pts]).buffer(0)
            panel_list.extend(parts(p))

    # ---- 4. arrays and installations ----
    # union merges the same panel seen in two overlapping tiles (a cut-off copy is a subset of the whole one)
    panels = unary_union(panel_list)
    panel_parts = parts(panels)
    print(f"{len(panel_list)} panel polygons from tiles -> {len(panel_parts)} after merging overlaps")
    ptree = STRtree(panel_parts)
    arrays = []
    parea = prep(area)
    for comp in parts(panels.buffer(args.gap_m / res / 2, resolution=2)):
        geom = unary_union([panel_parts[i] for i in ptree.query(comp, predicate="intersects")])
        # tiles overhang the area outline: keep only arrays whose centre lies inside the area
        if geom.area * res * res >= args.min_area_m2 and parea.contains(geom.representative_point()):
            arrays.append(dict(geom=geom, edge=not core.contains(geom)))
    inst_parts = parts(unary_union([a["geom"].buffer(args.install_gap_m / res / 2, resolution=2)
                                    for a in arrays]))
    itree = STRtree(inst_parts)
    for a in arrays:
        idx = itree.query(a["geom"].representative_point(), predicate="within")
        a["inst"] = int(idx[0]) if len(idx) else -1
    inst_area = {}
    for a in arrays:
        inst_area[a["inst"]] = inst_area.get(a["inst"], 0.0) + a["geom"].area * res * res
    for a in arrays:
        a["inst_area_m2"] = round(inst_area[a["inst"]], 1)

    # ---- 5. classify with OSM ----
    btree = STRtree([b["geom"] for b in buildings]) if buildings else None
    ltree = STRtree([lu["geom"] for lu in landuse]) if landuse else None
    for a in arrays:
        g = a["geom"]
        a.update(building=None, building_tag="", landuse="")
        if btree is not None:
            hits = btree.query(g, predicate="intersects")
            if len(hits):
                a["building"] = buildings[max(hits, key=lambda i: buildings[i]["geom"].intersection(g).area)]
        if ltree is not None:
            hits = ltree.query(g.representative_point(), predicate="within")
            if len(hits):
                a["landuse"] = landuse[int(hits[0])]["tags"].get("landuse", "")
        b = a["building"]
        if b is not None:
            tag = b["tags"].get("building", "yes")
            a["building_tag"] = tag
            big = b["geom"].area * res * res >= args.commercial_building_m2
            a["commercial"] = tag in NONRES_TAGS or (tag not in RES_TAGS and big)
            a["class_source"] = "osm_building"
        elif a["landuse"]:
            a["commercial"] = a["landuse"] in COMMERCIAL_LANDUSE
            a["class_source"] = "osm_landuse"
        else:
            a["commercial"] = a["inst_area_m2"] >= args.commercial_m2
            a["class_source"] = "area_rule"

    # ---- 6. stations (commercial) ----
    stations = {}
    loose = [a for a in arrays if a["commercial"] and a["building"] is None]
    if loose:
        sparts = parts(unary_union([a["geom"].buffer(args.station_gap_m / res / 2, resolution=2)
                                    for a in loose]))
        stree = STRtree(sparts)
        for a in loose:
            idx = stree.query(a["geom"].representative_point(), predicate="within")
            a["station"] = f"cluster/{int(idx[0]) if len(idx) else id(a)}"
    for a in arrays:
        if a["commercial"]:
            key = a["building"]["id"] if a["building"] is not None else a["station"]
            stations.setdefault(key, []).append(a)
    residential = [a for a in arrays if not a["commercial"]]
    print(f"{len(arrays)} arrays: {len(residential)} residential in "
          f"{len({a['inst'] for a in residential})} installations; "
          f"{len(arrays) - len(residential)} commercial in {len(stations)} stations")

    # ---- 7. sample ----
    old_rows = []
    if args.append and (out / "sites.csv").exists():
        with open(out / "sites.csv", newline="") as f:
            old_rows = list(csv.DictReader(f))
    old_xy = [world_px(float(r["lat"]), float(r["lon"]), z) for r in old_rows]

    def taken(geom):  # already a site from an overlapping earlier run (centre within ~2 m)
        return any(geom.distance(Point(x, y)) < 2 / res for x, y in old_xy)

    rnd = random.Random(args.seed)
    com = [dict(key=k, arrays=v, geom=unary_union([a["geom"] for a in v])) for k, v in sorted(stations.items())]
    com = [s for s in com if not any(a["edge"] for a in s["arrays"]) and not taken(s["geom"])]
    if 0 <= args.max_commercial < len(com) and not args.all:
        com = rnd.sample(com, args.max_commercial)
    n_res = args.max_residential if args.max_residential >= 0 else max(0, args.total_sites - len(com))
    pool = [a for a in residential if not a["edge"]]
    rnd.shuffle(pool)
    res_sites, used = [], set()
    for a in pool:
        if len(res_sites) >= n_res and not args.all:
            break
        if (args.all or a["inst"] not in used) and not taken(a["geom"]):
            res_sites.append(dict(key=f"array/{len(res_sites)}", arrays=[a], geom=a["geom"]))
            used.add(a["inst"])
    print(f"sampled {len(com)} commercial stations + {len(res_sites)} residential arrays")

    # ---- 8. crops ----
    geo_file = OSM_DIR / "geocode.json"
    geo = json.loads(geo_file.read_text()) if geo_file.exists() else {}
    first = 1 + max((int(r["site_id"].split("_")[1]) for r in old_rows), default=0)
    chosen = [("commercial", s) for s in com] + [("residential", s) for s in res_sites]
    if args.all:  # measuring in site order then yields a random sample at any stopping point
        rnd.shuffle(chosen)
    rows, marks, crop_failed = [], [], []
    for n_site, (typ, s) in enumerate(chosen, start=first):
        sid = f"site_{n_site:04d}"
        c = s["geom"].centroid
        lat, lon = px_latlon(c.x, c.y, z)
        if typ == "commercial":
            zs = auto_zoom(s["geom"], lat, args.margin_m, args.max_px, args.min_zoom)
        else:
            zs = args.site_zoom
        try:
            crop, mask, rs = cut_site(s["geom"], zs, args.margin_m, lat, cache, args.date)
        except RuntimeError as e:  # e.g. network drop: skip; rerun fills it in (crops are cached)
            if "rejected the API key" in str(e):
                raise
            crop_failed.append(sid)
            print(f"{sid}: crop failed, skipped ({e})")
            continue
        crop.save(out / f"{sid}.png")
        mask.save(out / "masks" / f"{sid}_mask.png")
        prev = crop.copy()
        edge = mask.filter(ImageFilter.FIND_EDGES).point(lambda v: 255 if v > 0 else 0)
        if typ == "commercial" and zs < 20:
            edge = edge.filter(ImageFilter.MaxFilter(3))
        prev.paste((255, 220, 0), mask=edge)
        prev.save(out / "previews" / f"{sid}_overlay.png")
        a0 = s["arrays"][0]
        minx, miny, maxx, maxy = s["geom"].bounds
        rows.append(dict(
            site_id=sid, image=f"{sid}.png", site_level="station" if typ == "commercial" else "array",
            type_guess=typ, class_source=a0["class_source"],
            osm_building=a0["building"]["id"] if a0["building"] is not None else "",
            building_tag=a0["building_tag"], landuse=a0["landuse"],
            lat=round(lat, 7), lon=round(lon, 7),
            address="" if args.no_geocode else reverse_address(lat, lon, geo),
            area_m2=round(s["geom"].area * res * res, 1), n_arrays=len(s["arrays"]),
            inst_area_m2=a0["inst_area_m2"],
            extent_w_m=round((maxx - minx) * res, 1), extent_h_m=round((maxy - miny) * res, 1),
            zoom=zs, gsd_m=round(rs, 4), width_px=crop.width, height_px=crop.height,
            nearmap_date=args.date or ""))
        marks.append(dict(xy=(c.x, c.y), type=typ))
        for a in s["arrays"]:
            a["site_id"] = sid
        print(f"{sid}: {typ} z{zs} {rows[-1]['area_m2']} m2 {rows[-1]['address']}")
    OSM_DIR.mkdir(parents=True, exist_ok=True)
    geo_file.write_text(json.dumps(geo))

    fields = list(rows[0].keys()) if rows else list(old_rows[0].keys())
    with open(out / "sites.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(old_rows + rows)
    overview(area, list(det), stride, cache, args.date, marks,
             dot=2 if len(marks) > 500 else 5).save(out / "sites_map.png")
    write_inventory(arrays, z, res, out, area, list(det), stride, cache, args.date)

    # ---- 9. truth.csv rows (never overwrite existing measurements) ----
    tfields = ["image", "true_azimuth_deg", "lat", "source", "notes", "site_type", "mount",
               "confidence", "exclude", "edge_len_px"]
    existing = {}
    if args.append and truth.exists():
        with open(truth, newline="") as f:
            existing = {r["image"]: r for r in csv.DictReader(f)}
    for r in rows:
        existing.setdefault(r["image"], {"image": r["image"], "lat": r["lat"], "site_type": r["type_guess"]})
    with open(truth, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=tfields, extrasaction="ignore")
        w.writeheader()
        for r in existing.values():
            w.writerow(r)
    if crop_failed:
        print(f"{len(crop_failed)} crops failed ({', '.join(crop_failed[:10])}...): rerun the same command "
              "before measuring; cached crops make it fast and site numbers stay the same")
    print(f"{len(rows)} sites -> {out} (map: sites_map.png); next: python measure_sites.py")


if __name__ == "__main__":
    main()
