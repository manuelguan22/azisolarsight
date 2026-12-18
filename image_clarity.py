"""Effective resolution of an aerial image, calibrated against Nearmap imagery of the same site.

The nominal zoom of a map API says little about real detail: tiles are often upsampled from coarser
captures and JPEG-compressed. Here the detail is measured with a contrast-free high-frequency ratio

    hf = energy(I - blur_1px(I)) / energy(I - blur_4px(I))

and compared with a calibration curve made by degrading the Nearmap crop of the SAME site by known
factors (area-average down, bicubic back up). Interpolating the curve gives the effective GSD:
"this image carries as much detail as Nearmap degraded to X m/px". Same-site calibration cancels
out scene content; on synthetic tests (2.7x degradation + JPEG q75) the estimate is within ~15 %.

CLI:  python image_clarity.py --site site_0034 --image other_source.png
      (the other image must show the same extent as data/sites/site_0034.png; it is resized onto the
       Nearmap pixel grid first)
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
SITES = ROOT / "data" / "sites"
FACTORS = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0)


def hf_ratio(gray: np.ndarray) -> float:
    g = gray.astype(np.float32)
    a = g - cv2.GaussianBlur(g, (0, 0), 1.0)
    b = g - cv2.GaussianBlur(g, (0, 0), 4.0)
    return float((a * a).mean() / max((b * b).mean(), 1e-9))


def degrade(img: np.ndarray, factor: float, back_up: bool = True, jpeg: int | None = None) -> np.ndarray:
    """Area-average down by `factor`; optionally bicubic back to the original size; optional JPEG."""
    h, w = img.shape[:2]
    out = img if factor <= 1 else cv2.resize(img, (max(8, round(w / factor)), max(8, round(h / factor))),
                                             interpolation=cv2.INTER_AREA)
    if back_up and factor > 1:
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
    if jpeg:
        out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg)])[1], cv2.IMREAD_UNCHANGED)
    return out


def calibration(reference_gray: np.ndarray, factors=FACTORS) -> list[tuple[float, float]]:
    return [(f, hf_ratio(degrade(reference_gray, f))) for f in factors]


def effective_factor(test_gray: np.ndarray, reference_gray: np.ndarray) -> float:
    """Degradation factor of `test` relative to `reference` (same extent; test resized onto its grid)."""
    h, w = reference_gray.shape[:2]
    if test_gray.shape[:2] != (h, w):
        test_gray = cv2.resize(test_gray, (w, h), interpolation=cv2.INTER_CUBIC)
    cal = calibration(reference_gray)
    f, v = np.array([c[0] for c in cal]), np.array([c[1] for c in cal])
    v = np.minimum.accumulate(v)  # force monotone decreasing for interpolation
    return float(np.interp(-hf_ratio(test_gray), -v, f))


def native_gsd(site_id: str) -> float | None:
    with open(SITES / "sites.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["site_id"] == site_id:
                return float(r["gsd_m"])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True, help="site id in data/sites (Nearmap reference)")
    ap.add_argument("--image", required=True, help="image of the same extent from another source")
    a = ap.parse_args()
    ref = cv2.imread(str(SITES / f"{a.site}.png"), cv2.IMREAD_GRAYSCALE)
    test = cv2.imread(a.image, cv2.IMREAD_GRAYSCALE)
    if ref is None or test is None:
        raise SystemExit("cannot read the reference or test image")
    f = effective_factor(test, ref)
    g = native_gsd(a.site)
    print(f"effective degradation x{f:.2f} vs Nearmap"
          + (f"  ->  effective GSD ~ {f * g:.3f} m/px (Nearmap {g:.4f} m/px)" if g else ""))
    if f >= FACTORS[-1] - 1e-6:
        print("at the end of the calibration range: the image is at least this coarse")


if __name__ == "__main__":
    main()
