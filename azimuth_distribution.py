"""Azimuth distribution of residential vs commercial PV (ground truth only, no model output).

Commercial roofs are expected to point one way (north); residential arrays sit on every roof face,
including south (azimuth ~180). This compares the two spreads with the same number of samples.

Units (one azimuth each)
  commercial : one direction group of a reviewed station (data/truth_arrays.json); stations not yet
               reviewed there fall back to their single truth.csv azimuth (counted separately)
  residential: one array = one site (data/truth.csv)
Sample size: residential = number of commercial SITES (stations), see measure_sites.py --first match.
Within-station deviation (reviewed stations): station_spread.csv (groups, max deviation, area share > 20 deg).
Statistics: n, circular mean, mean resultant length R (1 = all identical, 0 = uniform), circular
standard deviation, share within +-45 deg of north, share facing the south half (90 < az < 270).

Usage: python azimuth_distribution.py [--out output/azimuth_distribution]
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

import array_truth as at


def commercial_units():
    """[(site_id, group, azimuth, source)] with reviewed groups first, station truth as fallback."""
    st = at.load_station_truth()
    reviewed = at.reviewed_sites()
    out = []
    for s in at.load_sites("commercial"):
        sid = s["site_id"]
        if sid in reviewed:
            used = {a["group"] for a in at.gt_arrays(reviewed[sid])}
            out += [(sid, g["id"], float(g["azimuth"]), "per-array")
                    for g in reviewed[sid].get("groups", []) if g["id"] in used and g.get("azimuth") not in (None, "")]
        else:
            t = st.get(sid, {})
            if t.get("true_azimuth_deg") and t.get("exclude") not in ("1", "true"):
                out.append((sid, "station", float(t["true_azimuth_deg"]), "station"))
    return out


def residential_units():
    st = at.load_station_truth()
    types = {s["site_id"]: s["type_guess"] for s in at.load_sites(None)}
    return [(sid, "", float(t["true_azimuth_deg"]), "site") for sid, t in st.items()
            if types.get(sid) == "residential" and t.get("true_azimuth_deg") and t.get("exclude") not in ("1", "true")]


def n_commercial_sites() -> int:
    """Commercial sites (stations) with truth: reviewed in truth_arrays.json or measured in truth.csv."""
    return len({u[0] for u in commercial_units()})


def station_spread():
    """Within-station azimuth deviation of reviewed stations (area-weighted over PV arrays)."""
    reviewed = at.reviewed_sites()
    rows = []
    for sid, rec in sorted(reviewed.items()):
        arr = [a for a in at.gt_arrays(rec) if a["azimuth"] is not None]
        if not arr:
            continue
        w = np.array([at.polygon_area(a["points"]) for a in arr])
        az = np.array([a["azimuth"] for a in arr])
        r = np.radians(az)
        C, S = (w * np.cos(r)).sum() / w.sum(), (w * np.sin(r)).sum() / w.sum()
        mean = math.degrees(math.atan2(S, C)) % 360
        dev = np.abs((az - mean + 180) % 360 - 180)
        rows.append({"site_id": sid, "n_groups": len({a["group"] for a in arr}), "n_arrays": len(arr),
                     "mean_azimuth": round(mean, 1), "R": round(math.hypot(C, S), 3),
                     "max_dev_deg": round(float(dev.max()), 1),
                     "share_area_gt_20deg": round(float(w[dev > 20].sum() / w.sum()), 3)})
    return rows


def circ_stats(az):
    a = np.radians(np.asarray(az, float))
    if a.size == 0:
        return {}
    C, S = np.cos(a).mean(), np.sin(a).mean()
    R = math.hypot(C, S)
    d = np.asarray(az, float) % 360.0
    north = np.minimum(d, 360 - d)
    return {"n": a.size, "circ_mean_deg": round(math.degrees(math.atan2(S, C)) % 360, 1),
            "R": round(R, 3), "circ_std_deg": round(math.degrees(math.sqrt(-2 * math.log(max(R, 1e-12)))), 1),
            "within_45_of_N": round(float((north <= 45).mean()), 3),
            "south_half": round(float(((d > 90) & (d < 270)).mean()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output/azimuth_distribution")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    com, res = commercial_units(), residential_units()
    rows = [{"type": "commercial", **circ_stats([u[2] for u in com]),
             "note": f"{sum(u[3] == 'per-array' for u in com)} per-array groups + "
                     f"{sum(u[3] == 'station' for u in com)} station-level"},
            {"type": "residential", **circ_stats([u[2] for u in res]), "note": "one array per site"}]
    with open(out / "stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["type", "n", "circ_mean_deg", "R", "circ_std_deg", "within_45_of_N",
                                          "south_half", "note"])
        w.writeheader(); w.writerows(rows)
    with open(out / "units.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["type", "site_id", "group", "azimuth_deg", "source"])
        w.writerows([["commercial", *u] for u in com] + [["residential", *u] for u in res])

    spread = station_spread()
    if spread:
        with open(out / "station_spread.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(spread[0]))
            w.writeheader(); w.writerows(spread)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, subplot_kw={"projection": "polar"}, figsize=(10, 5))
    bins = np.radians(np.arange(0, 361, 15))
    for ax, (name, units) in zip(axs, (("Commercial", com), ("Residential", res))):
        h, _ = np.histogram(np.radians([u[2] % 360 for u in units]), bins=bins)
        ax.bar(bins[:-1], h, width=np.radians(15), align="edge", color="#1f6feb", edgecolor="white")
        ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
        r = circ_stats([u[2] for u in units])
        ax.set_title(f"{name} (n={len(units)}, R={r.get('R', '–')})", pad=14)
    fig.tight_layout(); fig.savefig(out / "rose.png", dpi=150)
    for r in rows:
        print(r)
    print(f"done -> {out}/stats.csv, units.csv, station_spread.csv (reviewed only), rose.png")


if __name__ == "__main__":
    main()
