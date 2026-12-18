# Commercial site benchmark: long-axis error

## 1. Data

- Sites of type `commercial` in `data/truth.csv`: **69**; measured **58**; excluded **11** (not-pv 11).
- Sites scored in this benchmark: **58** (coverage below is relative to this number).
- Imagery: Nearmap, north-up, commercial stations at the highest zoom in z18-21 that fits the station into 2048 px; outlines refined at z21 (`refine_commercial.py`).
- Ground truth: blind manual measurement in `measure_sites.py` (edge mode). The two clicked points lie along the long edge of one panel row, so the **true long axis = the clicked edge direction** (`true_azimuth - 90`, mod 180).
- Only detections on the target array (site mask overlap) are scored; a site counts as covered if at least one on-site detection exists.

## 2. Metric

- **Long-axis error** (primary): angle between the model's long axis and the measured long edge, lines mod 180°, range 0-90°. Tilt and facing side are not scored for commercial sites.
- Per site, detections are combined by an area-weighted doubled-angle circular mean.
- Reported: coverage, **MedAE** with a 95 % bootstrap CI (5,000 resamples of covered sites), MAE, share within 10° / 20°, **swap rate** (error > 45°, i.e. the model's long axis is closer to the measured short side), and **edge-direction error** = median of min(e, 90 - e), i.e. how well the rectangle's sides line up with the array regardless of which side is called long.
- Axis methods: `pca_axis` = principal axis of the mask polygon; `minrect_axis` = long side of the OpenCV minimum-area rectangle; `obb_axis` = long side of the workflow's own oriented box.
- Baseline `always_ew_axis`: every array is assumed to run east-west.

## 3. Main result (best axis method per workflow)

| Rank | Workflow | Model | Method | Coverage | MedAE (95 % CI) | MAE | ≤10° | ≤20° | Swap | Edge-dir. err. |
| ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| - | baseline | always east-west | - | 100 % | 10.8 (10.1-11.6) | 12.9 | 36 % | 84 % | 2 % | 10.8 |
| 1 | `u_aerial_sam2` | Universe aerial-solar-panels v6 (YOLOv8s) -> SAM2 masks | `minrect_axis` | 97 % | **2.0** (0.3-89.5) | 41.9 | 54 % | 54 % | 46 % | 0.2 |
| 2 | `u_extraction_raw` | Universe solar-panel-extraction (YOLO26-seg), raw masks | `pca_axis` | 86 % | **11.5** (5.7-75.3) | 38.7 | 46 % | 54 % | 42 % | 2.8 |
| 3 | `u_extraction_sam2` | Universe solar-panel-extraction (YOLO26-seg) -> SAM2 masks | `minrect_axis` | 91 % | **20.6** (2.4-85.0) | 42.1 | 45 % | 49 % | 45 % | 1.1 |
| 4 | `florence2_sam2` | Florence-2 grounding boxes -> SAM2 masks | `pca_axis` | 93 % | **25.6** (10.9-65.5) | 41.0 | 35 % | 43 % | 44 % | 5.9 |
| 5 | `u_pvarray_sam2` | Universe pv-array-segmentation (YOLO26-seg) -> SAM2 masks | `pca_axis` | 86 % | **78.3** (19.6-88.8) | 51.3 | 30 % | 38 % | 56 % | 0.8 |
| 6 | `sam3` | SAM3 zero-shot segmentation, prompt "solar panel" | `pca_axis` | 86 % | **80.7** (0.5-88.8) | 47.2 | 46 % | 46 % | 54 % | 0.3 |
| 7 | `u_nyxdet_sam2` | Universe solar-detection detector -> SAM2 masks | `pca_axis` | 72 % | **83.9** (5.2-87.0) | 51.6 | 38 % | 40 % | 57 % | 0.6 |
| 8 | `u_pvarray_raw` | Universe pv-array-segmentation (YOLO26-seg), raw masks | `pca_axis` | 83 % | **85.3** (67.7-88.7) | 59.9 | 25 % | 29 % | 67 % | 1.1 |
| 9 | `sam3_obb` | SAM3 masks + workflow min-area-rect OBB | `minrect_axis` | 86 % | **88.9** (0.3-89.6) | 46.7 | 48 % | 48 % | 52 % | 0.2 |
| - | `yoloworld_sam2` | YOLO-World open-vocabulary boxes -> SAM2 masks | - | 0 % | no detections | - | - | - | - | - |

![Per-site long-axis error](axis_error_hist.png)

_Figure: per-site long-axis error for the baseline (grey) and the best axis method of each workflow (5° bins). The dashed line at 45° separates correct axes (left) from long/short swaps (right)._

## 4. Findings

1. Best: `u_aerial_sam2` `minrect_axis`, MedAE 2.0° (95 % CI 0.3-89.5), coverage 97 %, vs baseline 10.8°.
2. Errors are **bimodal**: every workflow swaps long and short axis on 42-67 % of sites, while the rectangle's sides themselves are well aligned (edge-direction error 0.2-5.9° median). MedAE therefore mostly reflects whether the swap rate is just below or just above 50 %, and the CIs are wide; the swap rate and within-10° share are the more informative columns.
3. Cause of the swap: on commercial roofs the masks usually cover a **block of several panel rows**. The block's long side runs along the rows or across them roughly equally often, while the ruler measures the long edge of a single row.
4. No workflow separates clearly from the always-east-west baseline once the CI is taken into account; fixing the long/short choice (e.g. inter-row stripe direction inside the mask, via FFT or structure tensor) is the next step, not a different detector.
5. `yoloworld_sam2` returned no boxes on any site (open-vocabulary domain gap: max PV confidence 0.004 at threshold 0.001, cars 0.775). Reported as a negative result.

## 5. All axis methods

| Workflow | Method | Sites | Coverage | MedAE (95 % CI) | MAE | ≤10° | ≤20° | Swap | Edge-dir. err. |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `florence2_sam2` | `minrect_axis` | 54 | 93 % | 29.9 (9.1-79.3) | 43.9 | 43 % | 48 % | 48 % | 1.7 |
| `florence2_sam2` | `pca_axis` | 54 | 93 % | 25.6 (10.9-65.5) | 41.0 | 35 % | 43 % | 44 % | 5.9 |
| `sam3` | `minrect_axis` | 50 | 86 % | 89.2 (0.3-89.7) | 46.8 | 48 % | 48 % | 52 % | 0.2 |
| `sam3` | `pca_axis` | 50 | 86 % | 80.7 (0.5-88.8) | 47.2 | 46 % | 46 % | 54 % | 0.3 |
| `sam3_obb` | `minrect_axis` | 50 | 86 % | 88.9 (0.3-89.6) | 46.7 | 48 % | 48 % | 52 % | 0.2 |
| `sam3_obb` | `obb_axis` | 50 | 86 % | 89.0 (0.3-89.6) | 46.8 | 48 % | 48 % | 52 % | 0.2 |
| `sam3_obb` | `pca_axis` | 50 | 86 % | 89.1 (0.3-89.6) | 46.8 | 48 % | 48 % | 52 % | 0.2 |
| `u_aerial_sam2` | `minrect_axis` | 56 | 97 % | 2.0 (0.3-89.5) | 41.9 | 54 % | 54 % | 46 % | 0.2 |
| `u_aerial_sam2` | `pca_axis` | 56 | 97 % | 3.6 (1.1-84.2) | 41.4 | 52 % | 52 % | 46 % | 0.5 |
| `u_extraction_raw` | `minrect_axis` | 50 | 86 % | 17.3 (10.3-77.7) | 39.8 | 36 % | 54 % | 42 % | 3.4 |
| `u_extraction_raw` | `pca_axis` | 50 | 86 % | 11.5 (5.7-75.3) | 38.7 | 46 % | 54 % | 42 % | 2.8 |
| `u_extraction_sam2` | `minrect_axis` | 53 | 91 % | 20.6 (2.4-85.0) | 42.1 | 45 % | 49 % | 45 % | 1.1 |
| `u_extraction_sam2` | `pca_axis` | 52 | 90 % | 35.9 (7.3-78.8) | 43.8 | 44 % | 46 % | 48 % | 2.6 |
| `u_nyxdet_sam2` | `minrect_axis` | 42 | 72 % | 85.7 (0.5-89.5) | 50.8 | 43 % | 43 % | 57 % | 0.3 |
| `u_nyxdet_sam2` | `pca_axis` | 42 | 72 % | 83.9 (5.2-87.0) | 51.6 | 38 % | 40 % | 57 % | 0.6 |
| `u_pvarray_raw` | `minrect_axis` | 48 | 83 % | 88.5 (77.9-89.1) | 62.1 | 29 % | 29 % | 71 % | 1.0 |
| `u_pvarray_raw` | `pca_axis` | 48 | 83 % | 85.3 (67.7-88.7) | 59.9 | 25 % | 29 % | 67 % | 1.1 |
| `u_pvarray_sam2` | `minrect_axis` | 50 | 86 % | 87.8 (10.5-89.6) | 53.8 | 36 % | 40 % | 60 % | 0.3 |
| `u_pvarray_sam2` | `pca_axis` | 50 | 86 % | 78.3 (19.6-88.8) | 51.3 | 30 % | 38 % | 56 % | 0.8 |

## 6. Appendix: azimuth rules (not the primary metric)

Full azimuth (0-360°) from the old rules: `*_par` = azimuth along the long axis, `*_perp` = across it, both folded toward the equator (north in the southern hemisphere). Kept for comparison with `initial.py`; for commercial sites the facing side is not scored.

| Workflow | Method | Coverage | MedAE | MAE | ≤10° | ≤20° | Flip >150° |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | always_north | 100 % | 10.8 | 12.9 | 36 % | 84 % | 0 % |
| `florence2_sam2` | `minrect_par` | 93 % | 63.0 | 48.9 | 35 % | 44 % | 0 % |
| `florence2_sam2` | `minrect_perp` | 93 % | 24.9 | 46.5 | 43 % | 50 % | 2 % |
| `florence2_sam2` | `pca_par` | 93 % | 67.4 | 51.7 | 28 % | 37 % | 0 % |
| `florence2_sam2` | `pca_perp` | 93 % | 22.6 | 41.5 | 37 % | 44 % | 0 % |
| `sam3` | `minrect_par` | 86 % | 33.2 | 45.8 | 34 % | 42 % | 0 % |
| `sam3` | `minrect_perp` | 86 % | 56.4 | 43.7 | 42 % | 46 % | 0 % |
| `sam3` | `pca_par` | 86 % | 28.1 | 44.4 | 36 % | 46 % | 0 % |
| `sam3` | `pca_perp` | 86 % | 37.3 | 42.5 | 42 % | 46 % | 0 % |
| `sam3_obb` | `minrect_par` | 86 % | 33.8 | 45.9 | 34 % | 40 % | 0 % |
| `sam3_obb` | `minrect_perp` | 86 % | 55.8 | 43.8 | 42 % | 46 % | 0 % |
| `sam3_obb` | `obb_par` | 86 % | 33.9 | 45.9 | 34 % | 40 % | 0 % |
| `sam3_obb` | `obb_perp` | 86 % | 55.8 | 43.8 | 42 % | 46 % | 0 % |
| `sam3_obb` | `pca_par` | 86 % | 33.9 | 45.9 | 34 % | 42 % | 0 % |
| `sam3_obb` | `pca_perp` | 86 % | 55.9 | 43.8 | 42 % | 46 % | 0 % |
| `u_aerial_sam2` | `minrect_par` | 97 % | 65.7 | 50.5 | 27 % | 38 % | 0 % |
| `u_aerial_sam2` | `minrect_perp` | 97 % | 21.3 | 38.3 | 48 % | 50 % | 0 % |
| `u_aerial_sam2` | `pca_par` | 97 % | 65.8 | 48.3 | 39 % | 45 % | 0 % |
| `u_aerial_sam2` | `pca_perp` | 97 % | 18.1 | 37.5 | 50 % | 50 % | 0 % |
| `u_extraction_raw` | `minrect_par` | 86 % | 56.2 | 50.7 | 24 % | 34 % | 0 % |
| `u_extraction_raw` | `minrect_perp` | 86 % | 26.8 | 39.1 | 32 % | 44 % | 0 % |
| `u_extraction_raw` | `pca_par` | 86 % | 46.0 | 48.8 | 30 % | 38 % | 0 % |
| `u_extraction_raw` | `pca_perp` | 86 % | 33.2 | 39.7 | 36 % | 42 % | 0 % |
| `u_extraction_sam2` | `minrect_par` | 91 % | 63.1 | 50.5 | 32 % | 36 % | 0 % |
| `u_extraction_sam2` | `minrect_perp` | 91 % | 23.1 | 39.7 | 47 % | 49 % | 0 % |
| `u_extraction_sam2` | `pca_par` | 90 % | 37.7 | 47.0 | 31 % | 42 % | 0 % |
| `u_extraction_sam2` | `pca_perp` | 90 % | 29.0 | 39.2 | 42 % | 46 % | 0 % |
| `u_nyxdet_sam2` | `minrect_par` | 72 % | 16.2 | 40.5 | 40 % | 52 % | 0 % |
| `u_nyxdet_sam2` | `minrect_perp` | 72 % | 66.3 | 47.6 | 40 % | 43 % | 0 % |
| `u_nyxdet_sam2` | `pca_par` | 72 % | 15.2 | 38.3 | 43 % | 52 % | 0 % |
| `u_nyxdet_sam2` | `pca_perp` | 72 % | 59.9 | 49.0 | 38 % | 40 % | 0 % |
| `u_pvarray_raw` | `minrect_par` | 83 % | 7.9 | 30.0 | 50 % | 58 % | 0 % |
| `u_pvarray_raw` | `minrect_perp` | 83 % | 82.1 | 61.1 | 23 % | 23 % | 0 % |
| `u_pvarray_raw` | `pca_par` | 83 % | 7.2 | 28.6 | 54 % | 65 % | 0 % |
| `u_pvarray_raw` | `pca_perp` | 83 % | 79.0 | 58.2 | 27 % | 31 % | 0 % |
| `u_pvarray_sam2` | `minrect_par` | 86 % | 26.8 | 39.9 | 42 % | 48 % | 0 % |
| `u_pvarray_sam2` | `minrect_perp` | 86 % | 62.5 | 50.7 | 30 % | 36 % | 0 % |
| `u_pvarray_sam2` | `pca_par` | 86 % | 20.9 | 38.5 | 42 % | 48 % | 0 % |
| `u_pvarray_sam2` | `pca_perp` | 86 % | 55.4 | 48.0 | 28 % | 38 % | 0 % |

## 7. Reproduce

```bash
python benchmark_workflows.py --images data/sites --truth data/truth.csv --type commercial --out output/benchmark_commercial
python report_benchmark.py --bench output/benchmark_commercial --type commercial
```
