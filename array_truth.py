"""Per-array ground truth for commercial stations (shared by annotate_commercial.py and eval_arrays.py).

A commercial site is one station = all arrays on one building. truth.csv holds ONE azimuth per
station; this module holds the per-array truth: every array outline (the yellow scan outlines,
split into connected components, plus arrays the annotator adds), each assigned to a direction
group whose azimuth is measured with the ridge rule (azimuth = direction the LOW edge faces,
perpendicular to the level edge; 0 = N, 90 = E, clockwise), or marked not-PV.

Storage: data/truth_arrays.json  {site_id: {...}}  (authoritative, written by the annotation page)
Export:  data/truth_arrays.csv   one row per array (written on every save)

Roof-sheet check (`roof_sheet_direction`): on metal sheet roofs the ribs always run down the slope,
so for flush mounts the measured azimuth should run ALONG the visible sheet lines. A measured
azimuth perpendicular to strong sheet lines is flagged for re-checking. It is a hint only: long
skylight strips, sheet laps or parapets can also produce straight lines, and tilted racks may face
any direction regardless of the roof.
"""
from __future__ import annotations

import csv
import json
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
SITES = ROOT / "data" / "sites"
TRUTH_CSV = ROOT / "data" / "truth.csv"
ARRAYS_JSON = ROOT / "data" / "truth_arrays.json"
ARRAYS_CSV = ROOT / "data" / "truth_arrays.csv"
MIN_COMPONENT_PX = 30
CSV_FIELDS = ["site_id", "array_id", "source", "status", "group", "azimuth_deg", "mount", "confidence",
              "area_px", "area_m2", "cx", "cy", "zoom", "gsd_m", "image_seam", "ridge_straddling",
              "azimuth_source", "mount_prefill", "rescan_threshold", "det_conf"]
STATIONS_CSV = ROOT / "data" / "truth_stations.csv"
ARCHIVE_JSON = ROOT / "data" / "truth_arrays_archive.json"  # frozen copies of archived stations


# ---------- site metadata ----------
def load_sites(site_type: str | None = "commercial") -> list[dict]:
    with open(SITES / "sites.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if site_type is None or r.get("type_guess") == site_type]


def load_station_truth() -> dict[str, dict]:
    """truth.csv rows keyed by site_id (image stem)."""
    if not TRUTH_CSV.exists():
        return {}
    with open(TRUTH_CSV, newline="") as f:
        return {Path(r["image"]).stem: r for r in csv.DictReader(f)}


# ---------- geometry ----------
def bearing_of(dx: float, dy: float) -> float:
    """Image vector (y down, north up) -> compass bearing in [0, 360)."""
    return (math.degrees(math.atan2(dx, -dy)) + 360.0) % 360.0


def line_diff(a: float, b: float) -> float:
    """Angle between two lines (bearings mod 180) in [0, 90]."""
    d = abs(a - b) % 180.0
    return 180.0 - d if d > 90.0 else d


def polygon_area(pts) -> float:
    p = np.asarray(pts, float)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def mask_components(site_id: str) -> list[dict]:
    """Yellow scan outline split into arrays: one simplified polygon per connected component."""
    m = cv2.imread(str(SITES / "masks" / f"{site_id}_mask.png"), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return []
    n, lab, stats, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8))
    out = []
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < MIN_COMPONENT_PX:
            continue
        cs, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, 1.0, True)[:, 0, :]
        if len(c) < 3:
            continue
        out.append({"points": c.astype(int).tolist(), "area_px": int(stats[k, cv2.CC_STAT_AREA])})
    out.sort(key=lambda a: (min(p[1] for p in a["points"]), min(p[0] for p in a["points"])))
    for i, a in enumerate(out, start=1):
        a["id"] = f"a{i:03d}"
    return out


def rasterize(polys, shape) -> np.ndarray:
    canvas = np.zeros(shape[:2], np.uint8)
    for p in polys:
        if len(p) >= 3:
            cv2.fillPoly(canvas, [np.asarray(p, np.int32)], 1)
    return canvas.astype(bool)


def roof_sheet_direction(site_id: str, ring_px: int = 60, gap_px: int = 15):
    """Dominant straight-line direction of the roof around the arrays (structure tensor).

    Returns (line bearing in [0, 180), consistency R in [0, 1]) or (None, 0). R near 1 = one clear
    line direction; below ~0.2 the roof shows no dominant direction and the check is not usable.
    """
    img = cv2.imread(str(SITES / f"{site_id}.png"), cv2.IMREAD_GRAYSCALE)
    m = cv2.imread(str(SITES / "masks" / f"{site_id}_mask.png"), cv2.IMREAD_GRAYSCALE)
    if img is None or m is None:
        return None, 0.0
    disk = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    m = (m > 0).astype(np.uint8)
    ring = (cv2.dilate(m, disk(ring_px)) > 0) & ~(cv2.dilate(m, disk(gap_px)) > 0)
    if ring.sum() < 500:
        return None, 0.0
    g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.0)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    smooth = lambda a: cv2.GaussianBlur(a, (0, 0), 4)
    jxx, jyy, jxy = smooth(gx * gx), smooth(gy * gy), smooth(gx * gy)
    two = np.arctan2(2 * jxy, jxx - jyy)[ring]
    w = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)[ring]
    c, s = float((w * np.cos(two)).sum()), float((w * np.sin(two)).sum())
    if w.sum() <= 0:
        return None, 0.0
    grad = 0.5 * math.atan2(s, c)  # dominant gradient direction (image coords); lines run across it
    line = grad + math.pi / 2
    return bearing_of(math.cos(line), math.sin(line)) % 180.0, math.hypot(c, s) / float(w.sum())


def site_flags(site_id: str, station: dict | None, comps: list[dict]) -> dict:
    """Automatic re-evaluation hints for one station (never changes truth)."""
    from benchmark_workflows import _bearing, _minrect_axis

    out = {"sheet_dir": None, "sheet_R": 0.0, "prev_azimuth": None, "flags": []}
    prev = station.get("true_azimuth_deg") if station else ""
    if station and station.get("exclude") in ("1", "true"):
        out["flags"].append(f"excluded in truth.csv ({station.get('exclude_reason') or 'no reason'})")
    if prev:
        out["prev_azimuth"] = float(prev)
    b, R = roof_sheet_direction(site_id)
    out["sheet_dir"], out["sheet_R"] = (round(b, 1) if b is not None else None), round(R, 2)
    if prev:
        # arrays whose edges are not parallel / perpendicular to the station's measured edge
        off = []
        for c in comps:
            ax = _minrect_axis(np.asarray(c["points"], float))
            if ax is not None and c["area_px"] >= 200:
                d = abs((_bearing(ax) - float(prev)) % 90.0)
                if min(d, 90 - d) > 10:
                    off.append(c["id"])
        if off:
            out["flags"].append(f"arrays not aligned with the measured edge: {', '.join(off[:8])}"
                                + (" …" if len(off) > 8 else ""))
        if b is not None and R >= 0.2 and line_diff(b, float(prev) % 180.0) > 60:
            mount = (station or {}).get("mount", "")
            out["flags"].append(
                f"roof-sheet lines run {b:.0f}°/{(b + 180) % 360:.0f}° (R={R:.2f}) but the measured azimuth "
                f"{float(prev):.0f}° crosses them. If these lines are sheet ribs the slope runs along them "
                f"(re-check the facing side / split into groups); if they are ridges, gutters or skylight "
                f"strips the measurement can be fine"
                + (" (tilted rack: may be fine)" if mount == "tilted-rack" else ""))
    return out


# ---------- per-array truth store ----------
def load_arrays() -> dict:
    if not ARRAYS_JSON.exists():
        return {}
    return json.loads(ARRAYS_JSON.read_text())


def save_arrays(data: dict, sites_meta: dict[str, dict]):
    tmp = ARRAYS_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(ARRAYS_JSON)
    export_csv(data, sites_meta)


def export_csv(data: dict, sites_meta: dict[str, dict]):
    rows = []
    for sid, rec in sorted(data.items()):
        meta = sites_meta.get(sid, {})
        gsd = float(meta.get("gsd_m") or 0) or None
        groups = {g["id"]: g for g in rec.get("groups", [])}
        for a in rec.get("arrays", []):
            g = groups.get(a.get("group") or "", {})
            p = np.asarray(a["points"], float)
            area = polygon_area(p)
            rows.append({
                "site_id": sid, "array_id": a["id"], "source": a.get("source", ""),
                "status": a.get("status", "pv"), "group": a.get("group") or "",
                "azimuth_deg": "" if a.get("status") == "not-pv" or g.get("azimuth") in (None, "") else g["azimuth"],
                "mount": g.get("mount", ""), "confidence": g.get("confidence", ""),
                "area_px": round(area, 1), "area_m2": round(area * gsd * gsd, 2) if gsd else "",
                "cx": round(float(p[:, 0].mean()), 1), "cy": round(float(p[:, 1].mean()), 1),
                "zoom": meta.get("zoom", ""), "gsd_m": meta.get("gsd_m", ""),
                "image_seam": int(bool(rec.get("seam"))), "ridge_straddling": int(bool(g.get("ridge"))),
                "azimuth_source": g.get("azimuth_source", ""), "mount_prefill": g.get("mount_prefill", ""),
                "rescan_threshold": a.get("rescan_threshold", ""), "det_conf": a.get("det_conf", ""),
            })
    tmp = ARRAYS_CSV.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(ARRAYS_CSV)
    export_stations(data)


def export_stations(data: dict):
    """One row per station: how the truth was built (scan outlines kept / removed, rescans, adoptions)."""
    rows = []
    for sid, rec in sorted(data.items()):
        arr, groups = rec.get("arrays", []), rec.get("groups", [])
        used = {a.get("group") for a in arr if a.get("status") != "not-pv"}
        cnt = lambda src, st: sum(1 for a in arr if a.get("source", "").startswith(src) and
                                  (a.get("status") == "not-pv") == (st == "not-pv"))
        log = rec.get("rescan_log") or []
        thr = [e["confidence"] for e in log] + [a["rescan_threshold"] for a in arr if a.get("rescan_threshold")]
        g_used = [g for g in groups if g["id"] in used]
        rows.append({
            "site_id": sid, "reviewed": int(bool(rec.get("reviewed"))), "n_groups": len(g_used),
            "azimuths": ";".join(f"{g['id']}={g.get('azimuth')}" for g in g_used),
            "ridge_groups": ";".join(g["id"] for g in g_used if g.get("ridge")),
            "azimuth_reused": ";".join(g["id"] for g in g_used if g.get("azimuth_source") == "truth.csv"),
            "mount": ";".join(f"{g['id']}={g.get('mount', '')}" for g in g_used),
            "mount_changed": int(any(g.get("mount_prefill") and g.get("mount") != g.get("mount_prefill") for g in g_used)),
            "scan_kept": cnt("scan-outline", "pv"), "scan_removed": cnt("scan-outline", "not-pv"),
            "drawn": cnt("manual", "pv"), "proposal_adopted": cnt("proposal", "pv"),
            "proposal_removed": cnt("proposal", "not-pv"),
            "rescans": len(log), "rescan_min_threshold": min(thr) if thr else "",
            "rescan_adopted": cnt("rescan", "pv"), "rescan_removed": cnt("rescan", "not-pv"),
            "image_seam": int(bool(rec.get("seam"))), "archived": int(bool(rec.get("archived"))),
            "notes": rec.get("notes", ""), "updated": rec.get("updated", ""),
        })
    if not rows:
        return
    tmp = STATIONS_CSV.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(STATIONS_CSV)


def reviewed_sites(data: dict | None = None) -> dict:
    """Only stations the annotator saved as reviewed count as ground truth."""
    data = load_arrays() if data is None else data
    return {sid: rec for sid, rec in data.items() if rec.get("reviewed")}


def archived_sites(data: dict | None = None) -> dict:
    """Reviewed stations the annotator archived as final (clean evaluation set)."""
    return {sid: rec for sid, rec in reviewed_sites(data).items() if rec.get("archived")}


def set_archived(data: dict, site_ids, flag: bool, sites_meta: dict[str, dict]):
    """Archive / un-archive stations; archived records are also copied to ARCHIVE_JSON (snapshot)."""
    snap = json.loads(ARCHIVE_JSON.read_text()) if ARCHIVE_JSON.exists() else {}
    for sid in site_ids:
        rec = data[sid]
        if flag and not rec.get("reviewed"):
            raise ValueError(f"{sid} is not reviewed")
        rec["archived"] = bool(flag)
        rec["archived_at"] = now() if flag else ""
        if flag:
            snap[sid] = json.loads(json.dumps(rec))
        else:
            snap.pop(sid, None)
    tmp = ARCHIVE_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(snap, indent=1))
    tmp.replace(ARCHIVE_JSON)
    save_arrays(data, sites_meta)


def gt_arrays(rec: dict) -> list[dict]:
    """PV arrays of one reviewed station with their group azimuth (None if the group is unmeasured)."""
    groups = {g["id"]: g for g in rec.get("groups", [])}
    out = []
    for a in rec.get("arrays", []):
        if a.get("status") == "not-pv":
            continue
        az = groups.get(a.get("group") or "", {}).get("azimuth")
        out.append({**a, "azimuth": None if az in (None, "") else float(az)})
    return out


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")
