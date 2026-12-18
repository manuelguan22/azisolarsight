# From Satellite Imagery to Azimuth

**Benchmarking computer-vision models for photovoltaic (PV) azimuth verification from aerial imagery.**

Code, ground truth and results of a UNSW Master's thesis (Thesis C, 2026) by Mingyu (Manuel) Guan.

The azimuth of a PV array (the compass direction its panels face) drives its energy yield, but the
value recorded at installation is often missing, rounded or simply "north". This project measures
how well off-the-shelf computer-vision models can recover the as-built azimuth from high-resolution
aerial imagery. The study area is the entire suburb of Marsden Park, NSW, Australia. Every model is
scored against hand-measured ground truth.

---

## Contents

1. [Key findings](#key-findings)
2. [How it works](#how-it-works)
3. [Repository layout](#repository-layout)
4. [Data availability](#data-availability)
5. [Installation](#installation)
6. [API keys](#api-keys)
7. [Reproducing the results](#reproducing-the-results)
8. [Running the full pipeline from scratch](#running-the-full-pipeline-from-scratch)
9. [Models (Roboflow workflows)](#models-roboflow-workflows)
10. [Definitions and metrics](#definitions-and-metrics)
11. [Results](#results)
12. [Limitations](#limitations)
13. [Development notes](#development-notes)
14. [Licence and acknowledgements](#licence-and-acknowledgements)

---

## Key findings

- **The array line is found almost exactly.** On 58 commercial stations (60 direction groups), every
  main model finds the array's long axis to within a median of 0.2–0.3° once the 90° ambiguity is
  resolved.
- **Which of the two perpendicular directions is the azimuth is the real problem.** About half of
  the groups need a 90° rotation, because a detected block of panel rows can be longer across the
  rows than along them. Without that choice, the median error flips between about 1° and about 89°.
  The models cannot tell the azimuth on their own. They can verify a reported azimuth up to a 90° step.
- **Two rankings, not one:**
  - Outline quality (pixel IoU): SAM 3 comes first (0.79).
  - Azimuth (direction groups within 10° after 90° matching): Aerial-YOLOv8s + SAM 2 comes first (59 of 60 groups).
- **Resolution matters.** Feeding every station at Nearmap zoom 21 (large stations tiled) instead of
  one down-scaled crop gives:
  - SAM 3: station hit rate rises from 0.86 to 0.93.
  - Aerial-YOLOv8s + SAM 2: array recall rises from 0.56 to 0.75.
- **Why recorded azimuths deviate:**
  - Commercial azimuths cluster about ±10° and −30° from north (median 10.8° off due north).
  - 84 % of sampled houses carry PV on two or more roof faces, so one azimuth per system cannot
    describe them.
- **YOLO-World does not recognise PV from above:** 0 detections on every site, a domain gap.

## How it works

```
 OSM suburb boundary
        │
        ▼
 1. Suburb scan          scan_sites.py         Nearmap zoom 20, 1,238 tiles (128 px overlap), SAM 3
        │                                       → 7,651 arrays, classified residential / commercial (OSM)
        ▼
 2. Sites                scan_sites.py --all   residential site = one array (zoom 21 crop)
        │                refine_commercial.py   commercial site  = one station (all arrays on one building)
        ▼
 3. Ground truth         measure_sites.py       blind ruler measurement (ridge rule)
        │                annotate_commercial.py per-array outlines + direction groups (commercial)
        │                count_residential.py   number of orientation groups per house (residential)
        ▼
 4. Model runs           benchmark_workflows.py 8 Roboflow workflows, identical images, raw results cached
        │                benchmark_tiled.py     standardised input: zoom 21, large stations tiled
        ▼
 5. Evaluation           eval_arrays.py         step 1 detection, step 2 azimuth per direction group
                         azimuth_distribution.py orientation spread (residential vs commercial)
```

Every workflow returns only panel outlines (polygons). The azimuth is computed locally from those
outlines with the same code for every model, so the comparison isolates the detector.

## Repository layout

```
.
├── scan_sites.py              # suburb scan → sites, inventory, blank truth rows
├── refine_commercial.py       # zoom-21 rescan of commercial buildings, PV-look filter
├── measure_sites.py           # ruler page (port 5001) → data/truth.csv
├── annotate_commercial.py     # per-array commercial truth page (port 5002) → data/truth_arrays.json/.csv
├── array_truth.py             #   truth model, re-check hints, archive logic (used by the page + evaluation)
├── count_residential.py       # residential orientation-group counter (port 5003) → data/truth_res_groups.csv
├── benchmark_workflows.py     # runs the workflows, caches raw results, azimuth methods
├── benchmark_tiled.py         # standardised zoom-21 input with tiling + merge
├── eval_arrays.py             # two-step evaluation (cached results only, no API calls)
├── report_benchmark.py        # Markdown report + error histogram from a benchmark folder
├── azimuth_distribution.py    # residential vs commercial azimuth spread
├── resolution_sweep.py        # Nearmap degraded to coarser GSDs (resolution sensitivity)
├── image_clarity.py           # effective-GSD estimate of an image by same-site calibration
├── initial.py                 # original single-image pipeline (pilot)
├── azimuth_mae_grid.py        # pilot zoom × confidence sweep
├── web_app.py, templates/, static/   # local dashboard (pilot; port 5000)
├── *.command                  # macOS double-click launchers (ask for keys, session only)
├── tests/                     # unit tests for the dashboard helpers
├── data/
│   ├── truth.csv                    # station / array ruler azimuths (blind)
│   ├── truth_arrays.json / .csv     # per-array commercial truth (authoritative)
│   ├── truth_arrays_archive.json    # snapshot of the 58 archived (final) stations
│   ├── truth_stations.csv           # per-station annotation summary
│   ├── truth_res_groups.csv         # orientation groups per sampled house
│   ├── sites/sites.csv              # 6,791 sites: type, OSM building, lat/lon, zoom, GSD, extent
│   ├── sites/all_arrays.csv         # full PV inventory of Marsden Park (7,651 arrays)
│   ├── sites/masks/                 # binary target mask per site (no imagery)
│   ├── sites/image_manifest.csv     # content hash + size of every site image (lets the cache be used without the images)
│   ├── scan_detections/             # SAM 3 results of the suburb scan (JSON)
│   ├── refine_detections_z21_c0.25/ # SAM 3 results of the commercial rescan (JSON)
│   └── osm/                         # OSM boundary, buildings, landuse
├── output/
│   ├── benchmark_commercial/        # raw workflow results (JSON) + summary CSVs, one crop per station
│   ├── benchmark_tiled/             # standardised zoom-21 run: tile results, merged results, tiling.csv
│   ├── eval_arrays/                 # main evaluation (one crop per station)
│   ├── eval_arrays_tiled/           # evaluation of the standardised zoom-21 input
│   ├── azimuth_distribution/        # orientation spread tables + rose plot
│   ├── annotate_rescan/             # logged region rescans used while annotating
│   └── azimuth_mae_table.*          # pilot sweep (basis for choosing zoom 21)
├── docs/TECHNICAL_NOTES.md          # full development log (every decision and intermediate result)
└── CLAUDE.md                        # project hand-off notes (decisions, history, AI-assistant context)
```

## Data availability

**Included:**
- All code.
- The hand-measured ground truth.
- Site metadata and the PV inventory (CSV).
- Binary site masks.
- Every raw model response (JSON) and every evaluation table.

With these, **every number in the thesis can be recomputed without API calls and without the imagery**.
`data/sites/image_manifest.csv` holds each site image's content hash and size. The raw-result cache is
keyed by that hash, so `eval_arrays.py` finds the cached results even though the images are absent.
Regenerate it with `python benchmark_workflows.py --images data/sites --write-manifest`.

**Not included, and why:**

| Not in the repository | Reason |
| --- | --- |
| Nearmap imagery: `data/nearmap_cache/` (~15 GB), site crops `data/sites/site_*.png`, previews, overview maps, tiles, context crops, figures showing imagery | Licensed imagery (Nearmap terms of use); must not be redistributed |
| `data/sites/all_arrays.geojson` | Polygon outlines traced on licensed imagery |
| API keys | Never committed; read from environment variables only |
| Thesis documents, school templates, marking rubric, other students' theses | Not code; copyright of the university / authors |

Anyone with a Nearmap subscription can regenerate the imagery: `scan_sites.py` and the benchmark
scripts download and cache it again from the coordinates and zoom levels stored in `data/sites/sites.csv`.

> **Note on derived data.** The outlines, detections and coordinates in this repository were derived
> from licensed Nearmap imagery, and `sites.csv` / `all_arrays.csv` hold the positions of residential
> PV systems (no street addresses; geocoding was switched off). Check the Nearmap terms and your
> institution's guidance before making the repository public. A private repository is the safe default.

## Installation

Tested with Python 3.10 on macOS.

```bash
git clone <this repository>
cd <repository>
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` pins SciPy 1.13.1. Newer SciPy wheels raised a native-library (`dlopen`) error on
import together with the Roboflow SDK on macOS. Use a clean virtual environment rather than mixing
conda and user-site packages.

The macOS `*.command` launchers create their own environment (`.venv-macos`) on first use.

## API keys

Two services are used. Both are needed only for **new** model runs or **new** imagery. Re-running
the evaluation from cached results needs neither.

| Variable | Used for |
| --- | --- |
| `ROBOFLOW_API_KEY` | Running the Roboflow workflows (serverless API) |
| `NEARMAP_API_KEY` | Downloading Nearmap imagery (Static Maps, host `au0.nearmap.com`) |

Set them in the terminal only:

```bash
read -s "ROBOFLOW_API_KEY?Roboflow key: " && export ROBOFLOW_API_KEY   # zsh; bash: read -s -p "..." ROBOFLOW_API_KEY
read -s "NEARMAP_API_KEY?Nearmap key: "   && export NEARMAP_API_KEY
```

Never write keys into code, files, logs or issues. The launchers ask for them with hidden input and
keep them for that session only.

Optional variables:
- `ROBOFLOW_API_URL`: default `https://serverless.roboflow.com`.
- `NEARMAP_HOST` / `NEARMAP_SCHEME`: Nearmap host and protocol.
- `MAP_PROVIDER`, `MAP_STATIC_URL_TEMPLATE`, `WORKFLOW_PARAMETERS_JSON`: used only by `initial.py` and the dashboard.

## Reproducing the results

Everything below runs offline, from the files in this repository.

```bash
# Two-step evaluation, one crop per station (main benchmark)
python eval_arrays.py
#   -> output/eval_arrays/step1_detection.csv      detection per workflow
#      output/eval_arrays/step1_per_station.csv    detection per workflow × station
#      output/eval_arrays/step2_azimuth.csv        azimuth per workflow × method (+ baselines)
#      output/eval_arrays/step2_per_group.csv      every direction group, unmatched and 90°-matched

# Same evaluation on the standardised zoom-21 input
python eval_arrays.py --raw output/benchmark_tiled/raw --out output/eval_arrays_tiled

# Orientation spread, residential vs commercial
python azimuth_distribution.py

# Markdown report + histogram of the older station-level benchmark
python report_benchmark.py --bench output/benchmark_commercial --type commercial

# Unit tests
python -m unittest discover -s tests
```

`eval_arrays.py` options:
- `--set archived` (default): the 58 stations whose truth was finalised.
- `--set reviewed`: every reviewed station.
- `--workflows`: a comma list of workflow keys.

## Running the full pipeline from scratch

Needs both API keys and costs API calls. Raw responses are cached by site name + image hash, so
interrupted runs resume and reruns are free.

**1. Preview the area**, then **scan the suburb**. This finds every array, builds the sites and
writes blank truth rows.

```bash
python scan_sites.py --preview                 # data/sites/aoi_overview.png: boundary + tiles to scan
python scan_sites.py --all --no-geocode        # every station / array becomes a site (shuffled order)
```
- Default area: Marsden Park, NSW (OSM boundary). Other areas: `--suburb "<name>, New South Wales, Australia"`
  or `--center=LAT,LON --size-m 1500`.
- `--builtup-only` scans only built-up tiles.
- `--overlap-px` sets the tile overlap (default 128 px ≈ 16 m).
- `--date YYYY-MM-DD` fixes the Nearmap survey.

**2. Refine the commercial outlines** (zoom 21, confidence 0.25, PV-look filter). Review first, then apply.

```bash
python refine_commercial.py            # before/after review images
python refine_commercial.py --apply    # backs up the old crops, then replaces them
```

**3. Measure the ground truth (blind: model output is never shown).**

```bash
python measure_sites.py --type commercial                # ruler, http://127.0.0.1:5001
python measure_sites.py --type residential --first match # residential sample of the same size
python annotate_commercial.py                            # per-array commercial truth, http://127.0.0.1:5002
python count_residential.py                              # orientation groups per house, http://127.0.0.1:5003
```

The annotation page:
- splits each station outline into arrays;
- lets you add missed arrays (draw, adopt a model proposal, or rescan a box with a lower confidence threshold);
- marks false detections as not PV;
- measures each direction group with the ridge rule.

Every rescan is logged. Archiving a station marks its truth as final.

**4. Run the models.**

```bash
python benchmark_workflows.py --images data/sites --truth data/truth.csv --type commercial \
       --out output/benchmark_commercial                 # one crop per station
python benchmark_tiled.py --dry-run                      # plan of the standardised zoom-21 input
python benchmark_tiled.py                                # zoom 21, stations > 2048 px tiled (≥ 192 px overlap)
```
With `--truth`, only measured, non-excluded sites are sent. `--workers N` sets the number of parallel calls.

**5. Evaluate**: see [Reproducing the results](#reproducing-the-results).

On macOS, the double-click launchers ask for the keys and run these steps:
- `preview_sites.command`
- `run_automated_benchmark.command`
- `annotate_commercial.command`
- `count_residential.command`
- `benchmark_tiled.command`

## Models (Roboflow workflows)

Every model is used **off the shelf**, at the workflow defaults, with no fine-tuning. The workflows
live in the Roboflow workspace `manuel-guan-s-workspace`.

| Key | Workflow ID | Model | Default threshold |
| --- | --- | --- | --- |
| `sam3` (baseline) | `pv-bench-sam3-seg` | SAM 3 zero-shot segmentation, prompt "solar panel" | conf 0.40, NMS 0.30 |
| `sam3_obb` | `pv-bench-obb-sam3-minarearect` | SAM 3 + minimum-area rotated rectangle | conf 0.40 |
| `u_aerial_sam2` | `pv-bench-universe-aerial-solar-panels-yolov8s-sam2` | Universe `brad-dwyer/aerial-solar-panels/6` (YOLOv8s) + SAM 2 | 0.30 |
| `u_pvarray_sam2` | `pv-bench-universe-pv-array-segmentation-yolo26-seg-sam2` | Universe `pv-array-segmentation/6` (YOLO26n-seg) + SAM 2 | 0.30 |
| `u_extraction_sam2` | `pv-bench-universe-solar-panel-extraction-yolo26-seg-sam2` | Universe `solar-panel-extraction/4` (YOLO26n-seg) + SAM 2 | 0.30 |
| `u_nyxdet_sam2` | `pv-bench-universe-solar-detection-detector-sam2` | Universe `solar-detection-o0ay4/2` (detector) + SAM 2 | 0.30 |
| `florence2_sam2` | `pv-bench-florence-2-sam2` | Florence-2 large phrase grounding + SAM 2 | none |
| `yoloworld_sam2` | `pv-bench-yolo-world-sam2` | YOLO-World v2-L + SAM 2 | 0.05 |
| `u_pvarray_raw`, `u_extraction_raw` | (same workflows, `raw` output) | Universe masks without SAM 2 refinement | 0.30 |

- SAM 2 is Hiera-small, with one mask per detector box. The Universe detectors give coarse,
  axis-aligned output, so SAM 2 refines it before any angle is measured.
- When the detector returns no box, the SAM 2 output is ignored and the site counts as a miss.
- The pilot script `initial.py` calls a separate workflow, `find-solar-panels`, which also runs **SAM 3** (not YOLOv8).

## Definitions and metrics

**Azimuth convention:**
- 0° = north, 90° = east, clockwise.
- Images are north-up.
- In the southern hemisphere, the 180° ambiguity is resolved toward north.

**Ridge rule (ground truth):** the azimuth is the direction the array's *low* edge faces,
perpendicular to its level edge. A block of panels that runs over a ridge is one group ("spans ridge").
Its azimuth is the face nearer north; if both faces are equally far from north, the larger face.

**Units:**
- **Residential site** = one PV array, cropped at zoom 21 (≈ 0.062 m/px).
- **Commercial site (station)** = all arrays on one OSM building. Cropped at the highest zoom 18–21
  that fits into 2048 px; in the standardised run always zoom 21, tiled.
- **Direction group** = the arrays of a station with one common azimuth. This is the scoring unit for azimuth.

**Step 1: detection.** Computed inside the station region (truth outlines grown by 3 m), so PV on
neighbouring buildings does not count as a false positive.

| Metric | Meaning |
| --- | --- |
| Station hit rate | Share of stations where any detection overlaps the truth |
| Array recall (≥ 50 %) | Share of truth arrays with at least half of their area covered |
| Pixel precision / recall / IoU | Pooled over all stations |

**Step 2: azimuth.** Each detection is assigned to the truth array it overlaps most. Per direction
group, the area-weighted mean long axis is computed for each method:
- `pca_axis`: principal axis of the filled mask.
- `minrect_axis`: long side of the minimum-area rectangle.
- `obb_axis`: rectangle returned by `sam3_obb`.

| Metric | Meaning |
| --- | --- |
| Long-axis error | Angle between the model's long axis and the measured array edge (0–90°); median = MedAE |
| 90°-matched error (`*_m90`) | The same estimate rotated by the best multiple of 90° (0–45°). Uses the truth to pick the rotation, so it is a diagnostic for "verify a reported azimuth", not a method |
| Groups within 10° | Count of direction groups within 10°, unmatched and matched |
| Coverage | Share of direction groups that received an estimate |
| Baselines | `always_north` (azimuth 0°) and `always_ew_axis` (long axis east–west) |

The older station-level rules (`*_par` / `*_perp`: azimuth parallel or perpendicular to the long axis)
are still computed by `benchmark_workflows.py` for comparison.

## Results

58 archived commercial stations (60 direction groups), one crop per station
(`output/eval_arrays/`; zoom-21 tiled values in brackets, from `output/eval_arrays_tiled/`).

**Step 1: detection** (sorted by pixel IoU = detection ranking)

| Workflow | Station hit | Array recall ≥ 50 % | Pixel precision | Pixel recall | Pixel IoU |
| --- | --- | --- | --- | --- | --- |
| sam3 | 0.86 (0.93) | 0.61 (0.68) | 0.98 (0.99) | 0.81 (0.82) | **0.79 (0.81)** |
| sam3_obb | 0.86 (0.93) | 0.62 (0.68) | 0.93 (0.94) | 0.84 (0.85) | 0.78 (0.80) |
| u_aerial_sam2 | 0.98 (0.98) | 0.56 (0.75) | 0.98 (0.98) | 0.67 (0.70) | 0.66 (0.69) |
| u_pvarray_sam2 | 0.84 (0.93) | 0.35 (0.37) | 0.90 (0.94) | 0.63 (0.66) | 0.58 (0.63) |
| florence2_sam2 | 1.00 (1.00) | 0.93 (0.93) | 0.48 (0.48) | 0.88 (0.90) | 0.45 (0.46) |
| u_nyxdet_sam2 | 0.72 (0.86) | 0.21 (0.29) | 0.96 (0.96) | 0.29 (0.34) | 0.28 (0.34) |
| u_extraction_sam2 | 0.93 (0.95) | 0.14 (0.18) | 0.38 (0.38) | 0.13 (0.15) | 0.11 (0.12) |
| yoloworld_sam2 | 0 boxes on every site | | | | |

**Step 2: long axis per direction group** (`minrect_axis`; sorted by groups within 10° after 90° matching = azimuth ranking)

| Workflow | Coverage | MedAE | MedAE, 90°-matched | Groups ≤ 10°, matched | Groups ≤ 10°, unmatched | Needed 90° |
| --- | --- | --- | --- | --- | --- | --- |
| u_aerial_sam2 | 0.98 | 1.3° | 0.25° | **59 (59)** | 32 (33) | 46 % |
| sam3 | 0.87 | 89.5° | 0.19° | 52 (56) | 24 (27) | 54 % |
| sam3_obb | 0.87 | 89.5° | 0.21° | 52 (55) | 24 (26) | 54 % |
| u_pvarray_sam2 | 0.78 | 87.9° | 0.25° | 43 (50) | 18 (22) | 62 % |
| u_extraction_sam2 | 0.77 | 5.2° | 0.75° | 42 (41) | 25 (27) | 41 % |
| u_nyxdet_sam2 | 0.72 | 89.0° | 0.22° | 41 (49) | 17 (21) | 61 % |
| florence2_sam2 | 0.28 | 72.7° | 1.58° | 12 (17) | 6 (8) | 59 % |
| baseline `always_ew_axis` | 1.00 | 10.8° | – | – | 22 | – |

**Residential orientation groups** (58 sampled houses; `data/truth_res_groups.csv`):

| Groups per house / station | 1 | 2 | 3 | Mean |
| --- | --- | --- | --- | --- |
| Residential houses (n = 58) | 9 (16 %) | 35 (60 %) | 14 (24 %) | 2.09 |
| Commercial stations (n = 58) | 56 (97 %) | 2 (3 %) | 0 | 1.03 |

**Ground-truth scale.** 69 commercial stations were measured: 58 are PV, and 11 (16 %) were scan
false positives (not PV). The 58 stations hold 60 direction groups.

## Limitations

- **The 90° ambiguity is not resolved without truth.**
  - Every model finds the array line, but about half of the groups have the long and short sides swapped.
  - A truth-free cue, the row direction inside a mask (inter-row gaps or shadow stripes, via FFT or
    a structure tensor), was proposed but is not implemented. It is future work.
- **Truth outlines start from SAM 3 scan outlines**, so pixel-level scores favour SAM-3-like
  boundaries. Array recall and the azimuth errors are less affected.
- **Crop zoom is a confounder.** Commercial crops were zoom 18–21 depending on station size.
  The standardised zoom-21 run quantifies the effect.
- **Orthomosaic seams.** Nearmap imagery is stitched from many frames. One station (site_6649) shows
  a seam, flagged as `image_seam`.
- **Ridge-spanning blocks** hold two faces under one mask. The long-axis metric is unaffected, but
  the facing side is.
- **Crop extent.** A crop is the station outline plus 8 m, so missed panels near the border can be
  cut off (site_1881, site_2662).
- **Scope:**
  - Residential azimuth accuracy was not measured: the residential sample has orientation-group
    counts only, plus 17 ruler azimuths.
  - No real installation registry was compared.
  - The PV-performance impact is future work.
- **Sample bias.** Sites were found by SAM 3, so arrays that SAM 3 misses entirely are not in the dataset.

## Development notes

- The thesis report and the scripts that built its figures and .docx (`Thesis report writing/`) are not part of this repository.
- [`docs/TECHNICAL_NOTES.md`](docs/TECHNICAL_NOTES.md) is the full working log. It records:
  - every design decision, with date;
  - the annotation protocol;
  - the PV-look filter calibration;
  - intermediate benchmark results, and why they changed.
- [`CLAUDE.md`](CLAUDE.md) holds the project hand-off notes. Code and first drafts were developed
  with an AI coding assistant (Claude Code). Those notes record the project context it worked from
  and the decisions taken by the author.

## Licence and acknowledgements

No licence has been chosen yet. Until one is added, all rights are reserved by the author.

- Aerial imagery: © Nearmap (licensed; not redistributed).
- Map data: © OpenStreetMap contributors (ODbL).
- Models: SAM 3 and SAM 2 (Meta), Florence-2 (Microsoft), YOLO-World, and the public Roboflow
  Universe models listed above, run through Roboflow Workflows.
