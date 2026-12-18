# Technical notes and development log

> Full working notes kept during the project (previously the README). They record every design decision,
> intermediate result and user decision in chronological order. Some folders mentioned here were removed
> before publication on 2026-11-18 (`data/sites_v1–v4_archive/`, `output/benchmark_v3_80sites/`,
> `output/benchmark_v4_100sites/`, the pre-overlap-fix truth backup and the report drafts v1–v3), and licensed
> Nearmap imagery is not in the repository at all (see the main README, *Data availability*).
> The concise, current documentation is [README.md](../README.md).

## Project Files

- `initial.py`: Runs a single detection, processes masks, estimates azimuths, and saves the results.
- `azimuth_mae_grid.py`: Runs the confidence x zoom grid experiment and generates MAE tables and a heatmap.
- `CLAUDE.md`: Handoff notes for coding agents (project goal, key facts, Roboflow workflows, next steps).
- `scan_sites.py`: Scans an area in Nearmap imagery, finds PV arrays with SAM3, and cuts one image per array (one array = one site) into `data/sites/`.
- `refine_commercial.py`: Rescans each commercial station's whole building at zoom 21 with a lower SAM3 confidence and a PV-look filter, so station outlines cover (nearly) every array; keeps site IDs and `truth.csv`.
- `measure_sites.py`: Local ruler page for measuring each site's azimuth by hand; writes the ground truth to `data/truth.csv`.
- `count_residential.py` (+ `count_residential.command`): residential page (http://127.0.0.1:5003): per sampled site, ONE number = how many orientation groups the PV on the house under the yellow array has (no angles); writes `data/truth_res_groups.csv`.
- `annotate_commercial.py` + `array_truth.py`: per-array truth for commercial stations (ridge rule, direction groups, add missed arrays by drawing or a SAM3 rescan of a dragged box, image-seam flag) with automatic re-check hints; writes `data/truth_arrays.json` / `.csv`.
- `eval_arrays.py`: two-step evaluation on the per-array truth: step 1 detection (IoU, array recall), step 2 azimuth methods per direction group (cached results only, no API calls).
- `resolution_sweep.py` + `image_clarity.py`: resolution sensitivity (Nearmap degraded to coarser GSDs, e.g. to simulate Google imagery) and effective-GSD measurement of images from other sources.
- `azimuth_distribution.py`: residential vs commercial truth azimuth spread (rose plot, circular statistics).
- `benchmark_workflows.py`: Stage 1 model benchmark. Runs the same image set through several Roboflow workflows and scores azimuth error against ground truth.
- `data/truth_template.csv`: Template for the ground-truth azimuth table used by the benchmark.
- `tyree.png`: Default local image used when no input is specified.
- `output/`: Run results, including JSON files, input maps, detection visualisations, mask overlays, and MAE summaries.

## Requirements

- Python 3.10 or later
- Access to the Roboflow API
- A map service API key when using coordinate input
- macOS preview users can double-click `preview_sites.command`; it prepares an isolated
  `.venv-macos` environment and prompts for the Nearmap key without displaying it.
- After confirming the preview extent, double-click `run_automated_benchmark.command`
  to scan sites and run every configured Roboflow workflow for automatic estimates.

Create and activate a virtual environment in the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## API Configuration

Configure API keys through environment variables. Do not commit credentials to the repository:

```bash
export ROBOFLOW_API_KEY="your-roboflow-api-key"
export NEARMAP_API_KEY="your-nearmap-api-key"
```

`scan_sites.py` uses the `certifi` CA bundle for verified HTTPS requests, which helps
on macOS Python installations that do not find the system certificate store. TLS
verification remains enabled; do not work around certificate errors by disabling it.
The project pins SciPy 1.13.1 because it imports successfully with the Roboflow SDK
on the current macOS 27 / Python 3.10 environment; newer local SciPy wheels triggered
a native-library loader error during testing.

Nearmap requests default to `au0.nearmap.com` for this Australia-based project.
Set `NEARMAP_HOST` only if your account uses a different Nearmap regional host.

Use `python3 script.py`, not a bare `script.py` path. If a Nearmap request returns
HTTP 401/403, the key was rejected; verify that the key is active and authorized for
Static Maps. The benchmark requires a local `ROBOFLOW_API_KEY`. If the Roboflow SDK
fails while importing SciPy with a native-library or `dlopen` error, use a clean
project environment rather than mixing conda and user-site packages:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Then run the scripts using that environment's `python`.

Optional environment variables:

- `ROBOFLOW_API_URL`: Roboflow service URL. Defaults to `https://serverless.roboflow.com`.
- `MAP_PROVIDER`: Map service type. Defaults to `nearmap`.
- `MAP_STATIC_URL_TEMPLATE`: Custom static map URL template.
- `MAP_API_KEY`, `AMAP_KEY`, `BAIDU_AK`: Keys for other map services.
- `NEARMAP_HOST`, `NEARMAP_SCHEME`: Custom Nearmap host or protocol.
- `WORKFLOW_PARAMETERS_JSON`: Workflow parameters provided as a JSON object.

The web dashboard does not accept API keys in the browser form. Configure keys only
as environment variables on the local machine running the server. They are not written
to analysis results or sent from the browser.

The server sends the Nearmap key to Nearmap only when requesting map imagery, and the
Roboflow key to Roboflow when running inference. Do not place either key in source
code, a browser form, logs, chat, or a public repository. If a key is exposed, revoke
it with its provider and create a replacement.

## Web Dashboard

Start the website from the project directory:

```bash
python web_app.py
```

Open `http://127.0.0.1:5000`. The dashboard supports image uploads and coordinate-based
Nearmap/Amap imagery, orientation clustering, panel-level raw data and CSV export. A
reference azimuth can be supplied to calculate circular MAE. The annual energy figure
is a screening scenario based on editable module power, specific yield and an
orientation-loss assumption; it is not a bankable yield estimate. Images are assumed
to be north-up.

The app uses Waitress and is deliberately bound to `127.0.0.1`, so it is only available
on the local computer. Do not expose it through a tunnel or public host while the
project is in its internal testing stage. Uploaded images are sent to Roboflow for
inference; map imagery requests are sent to the configured map provider.

## Usage

### Run the Default Image

When no input is provided, the program uses `tyree.png` from the project root:

```bash
python initial.py
```

### Analyse a Local Image

```bash
python initial.py --image path/to/image.png
```

### Download Map Imagery from Coordinates

```bash
python initial.py \
  --lat -33.917297 \
  --lon 151.233465 \
  --zoom 21 \
  --width 1024 \
  --height 1024
```

Detection parameters can also be specified:

```bash
python initial.py \
  --lat -33.917297 \
  --lon 151.233465 \
  --zoom 21 \
  --confidence 0.7 \
  --iou 0.3 \
  --max-detections 1000
```

Common parameters:

| Parameter | Description | Default |
| --- | --- | --- |
| `--image` | Local input image path | None |
| `--lat`, `--lon` | Map centre coordinates; both are required | None |
| `--zoom` | Map zoom level | `21` |
| `--width`, `--height` | Downloaded image dimensions | `1024` |
| `--map-url` | Direct map image URL | None |
| `--map-provider` | Map service type | `nearmap` |
| `--date` | Map imagery date | None |
| `--confidence` | Detection confidence threshold | Workflow default |
| `--iou` | NMS IoU threshold | Workflow default |
| `--max-detections` | Maximum number of detections | Workflow default |
| `--params-json` | Additional Workflow parameters as JSON | None |
| `--param key=value` | Add an additional Workflow parameter; can be repeated | None |

### Run the MAE Grid Experiment

```bash
python azimuth_mae_grid.py
```

The script uses `(-33.917297, 151.233465)` by default and scans confidence values from `0.5` to `0.9` and zoom levels from `17` to `21`. Results are saved to:

- `output/azimuth_mae_table.md`
- `output/azimuth_mae_table.csv`
- `output/azimuth_mae_heatmap.png`

For the southern hemisphere, solar panels are assumed to face true north (`0` degrees). MAE is calculated using circular angular distance.

## Ground-Truth Dataset (Stage 1)

**Site definition** (one row in `sites.csv`, one image):

- **Residential site = one PV array** (panels closer than `--gap-m`, normally one roof face),
  zoom-21 crop (about 0.062 m/px). At most one array per installation (arrays closer than
  `--install-gap-m`, 4 m) is sampled, so sites are independent.
- **Commercial site = one station**: every array on the same OSM building footprint (arrays on
  commercial land without an OSM building are grouped when closer than `--station-gap-m`, 15 m).
  Each station is cropped at the highest zoom in [`--min-zoom` 18, 21] whose crop (station +
  8 m margin) fits into `--max-px` (2048 px); the zoom and GSD are stored per site.
  Note: east–west racked warehouse systems hold two azimuths (E and W) in one station; mark such
  sites in the ruler notes, because one station-level azimuth cannot describe them.

Each site image comes with a mask of its target array/station; the benchmark only scores
detections on that mask.

**Area: Marsden Park NSW 2765 (whole suburb).** The boundary is the OSM administrative polygon
(13.7 km²). Since 2026-10-17 the default scans **every** zoom-20 tile touching the suburb, so all PV
in Marsden Park is found (rural lots in the east included). `--builtup-only` restores the old
behaviour: only tiles touching OSM residential / industrial / commercial / retail landuse or within
30 m of an OSM building.

**Tile overlap (`--overlap-px`, default 128 px ≈ 16 m at z20).** Neighbouring scan tiles overlap, so
a panel cut by one tile's edge (which SAM3 may miss or only half-segment) appears whole in the next
tile. Detections from overlapping tiles are merged by polygon union (a cut-off copy is a subset of
the whole panel). The tile grid is global (anchored at world pixel 0), so caches are reused by any
later run with the same overlap; `--overlap-px 0` is the original non-overlapping grid.

| Setting | Tiles | Already cached |
| --- | --- | --- |
| built-up only, overlap 0 (dataset of 2026-10-12) | 558 | 558 |
| whole suburb, overlap 0 | 944 | 558 |
| built-up only, overlap 128 | 725 | 13 |
| **whole suburb, overlap 128 (new default)** | **1,238** | 13 |

Each uncached tile costs one Nearmap static-map request and one SAM3 workflow call.

**Residential or commercial** (`type_guess`, `class_source` in `sites.csv`):
1. `osm_building`: the OSM building under the array. Tags such as warehouse / industrial /
   commercial / retail / school mean commercial; house / residential / terrace etc. mean
   residential; untagged buildings with a footprint ≥ `--commercial-building-m2` (1000 m²) count
   as commercial.
2. `osm_landuse`: no building, so the landuse decides (industrial / commercial / retail = commercial).
3. `area_rule`: no OSM data, so installation panel area ≥ `--commercial-m2` (150 m²) = commercial.

`type_guess` can be corrected in the ruler. Street addresses come from OSM Nominatim reverse
geocoding (cached in `data/osm/geocode.json`; skip with `--no-geocode`).

**Sampling:** every commercial station (`--max-commercial -1`), plus residential arrays filling the
dataset up to `--total-sites` (100). Stations or arrays touching the edge of the scanned tiles are
dropped.

**Full truth (`--all`):** every commercial station and every residential array (not only one per
installation) becomes a site, so the whole suburb can be measured. Site order is shuffled
(`--seed`), and `measure_sites.py` resumes at the first unmeasured site, so whatever prefix has been
measured is a random sample of all PV in the area and can be benchmarked at any time. Expect
thousands of sites (≈7,400 arrays were found in the built-up part alone): one Nearmap request or
more per crop, and roughly 15 s of hand measurement per site. Use `--no-geocode` with `--all`
(Nominatim allows 1 request/s and discourages bulk lookups).

**Measuring a sample instead of all sites (recommended).** Hand-measuring all 6,791 sites (~30 h) is
not needed for the benchmark: because the order is shuffled, the first N residential sites are a
simple random sample. Plan: all 69 commercial stations (`--type commercial`; only ~1 % of sites,
so they would be too few in a residential-sized prefix) plus the first **100** residential arrays
(`--type residential --first 100`; reduced from 400 on 2026-11-04 to save measuring time; still a
simple random sample). Report residential and commercial
separately. The remaining sites stay unmeasured; the best model can still estimate azimuths for
the whole suburb (inventory), reported as model estimates, not validated values.

```bash
# after the scan detections are cached (no new SAM3 calls):
python scan_sites.py --all --no-geocode
```

**Current dataset (built 2026-10-17, `data/sites/`, 6,791 sites, full truth):** whole suburb,
1,238 zoom-20 tiles with 128 px overlap. SAM3 returned 16,268 panel polygons, 10,040 after merging
overlaps, forming 7,651 arrays: 6,722 residential (3,239 installations) and 929 commercial
(69 stations). `python scan_sites.py --all --no-geocode` made every station and every residential
array a site: **69 commercial stations + 6,722 residential arrays**, in shuffled order (crop zoom:
6,779 at z21, 10 at z20, 2 at z19; 0 failed crops). Inventory: `all_arrays.csv` / `.geojson` /
`all_arrays_map.png`. Sizes: `data/sites/` ≈ 2.9 GB, `data/nearmap_cache/` ≈ 14 GB (licensed,
keep private). The earlier 100-site dataset is in `data/sites_v4_archive/`.

**Measurement progress:** commercial done (2026-11-02): 69/69 stations; 58 measured, 11 excluded
(all `not-pv`, i.e. scan false positives = 16 % of commercial stations). Mounts: 52 flush-pitched
(low-pitch metal roofs), 4 tilted-rack, 1 flat-low-tilt, 1 blank. All measured stations face
N / NE / NW (49 / 2 / 7). Residential sample (first 400): in progress.

### 1. Check the area (cheap: OSM + a few overview tiles)

On macOS, double-click `preview_sites.command`. It installs the preview dependencies into
`.venv-macos` if needed, asks for the Nearmap key with hidden input, generates the preview,
and opens the image. The key is not saved in the launcher or an environment file.

Alternatively, run the commands separately in Terminal:

```bash
read -s "NEARMAP_API_KEY?Nearmap API key: "
export NEARMAP_API_KEY
./.venv-macos/bin/python scan_sites.py --preview
unset NEARMAP_API_KEY
# open data/sites/aoi_overview.png: red = suburb boundary, yellow = tiles that will be scanned
# other suburb: --suburb "Schofields, New South Wales, Australia"
# square area instead: --center=LAT,LON --size-m 1500  (use '=': latitude starts with '-')
# fewer tiles: --builtup-only and/or a smaller --overlap-px
```

Run each command separately and wait for it to finish before entering the next one.

### 2. Scan and cut sites

```bash
python scan_sites.py [--date YYYY-MM-DD]      # all commercial stations + residential up to 100 sites
```

For a guided run, double-click `run_automated_benchmark.command`. It asks for the Nearmap
and Roboflow keys with hidden input, downloads and opens a fresh preview, and waits for
confirmation before scanning the default area. It then runs all configured workflows in
estimate-only mode and opens `output/benchmark/summary.csv`. Keep the computer awake while
it runs. The workflow calls may take time and use your account's API quota.

- Scans at zoom 20 with the SAM3 workflow (`--workers` 4 parallel requests). Tiles sit on a global
  grid, so cached tiles are reused by any later run that overlaps them. Panel polygons are merged
  as vector geometry (shapely), so memory does not grow with the area.
- Arrays smaller than `--min-area-m2` (6 m²) are dropped.
- Network robustness: Nearmap requests retry with exponential backoff (2–32 s) on network errors.
  A site whose crop still fails is skipped and listed at the end; rerun the same command before
  measuring (cached crops make it fast, and site numbers stay the same because the order is seeded).
  A SAM3 request can occasionally hang (the Roboflow SDK sets no timeout): if tile progress stops for
  minutes, stop the run and rerun; finished tiles are cached.
- Every array found (not only the sampled sites) is written to `all_arrays.csv` /
  `all_arrays.geojson` (full Marsden Park PV inventory); `site_id` links arrays to sampled sites.
  The 100-site sample for hand measurement is unchanged (`--total-sites`).
- The script refuses to start over while `data/truth.csv` holds measurements (archive it or use
  `--append`). `--append` adds sites to the existing `sites.csv` / `truth.csv`; numbering continues
  and sites already taken are skipped.
- SAM3 is only used to *find* arrays. It does not produce the ground truth, which is measured by hand (step 3).
  Note: sites SAM3 misses entirely are not in the dataset, so detection recall should not be
  judged on these images alone.
- Use `--date` so all crops come from the same Nearmap survey.
- Earlier datasets (not used): `data/sites_v1_archive/` and `data/sites_v2_archive/` (area-only
  rule; warehouse blocks misread as residential); `data/sites_v3_archive/` (80 sites: 20 commercial
  arrays from a 1500 m square around Sydney Business Park + 60 residential arrays from a 700 m
  square in Elara), with its benchmark in `output/benchmark_v3_80sites/`; `data/sites_v4_archive/`
  (copy of the 2026-10-12 dataset: 100 sites, built-up tiles only, no overlap, unmeasured
  `truth.csv`), taken before the whole-suburb overlap rescan.

Outputs in `data/sites/`:

| File | Content |
| --- | --- |
| `site_XXXX.png` | Model input: residential zoom-21 array crop, or commercial station crop at its own zoom (≈8 m margin) |
| `masks/site_XXXX_mask.png` | Target array / station mask, same size as the crop |
| `previews/site_XXXX_overlay.png` | Crop with the target outline (for the ruler) |
| `sites.csv` | Site ID, level (array/station), type guess + source, OSM building id/tag, landuse, lat/lon, address, area, number of arrays, extent, zoom, GSD |
| `aoi_overview.png` | Preview: area outline and tiles to scan |
| `sites_map.png` | All sampled sites on the overview (red = commercial, cyan = residential) |
| `all_arrays.csv` | Inventory of every array found: ID, lat/lon, type guess + source, station, OSM building/tag, landuse, area, installation, extent, `edge` (touches the scan border), `site_id` if sampled |
| `all_arrays.geojson` | Same arrays as WGS84 polygons (open in QGIS / geojson.io; derived from licensed imagery, keep private) |
| `all_arrays_map.png` | Every array as a dot on the overview |

Caches: `data/nearmap_cache/` (imagery), `data/scan_detections/` (SAM3 results) and `data/osm/`
(boundary, buildings, landuse, addresses), so reruns are free. Nearmap imagery is licensed; do not
publish these folders.

### 2b. Refine commercial station outlines (`refine_commercial.py`)

The zoom-20 / confidence-0.4 scan misses rows of panels on large warehouse roofs, and occasionally
segments bare ribbed roof as one big "panel". For every measured (non-excluded) commercial station
the script rescans the whole OSM building (+3 m; stations without a building: old outline + 10 m)
at **zoom 21, confidence 0.25** (12 m tile overlap), keeps detections lying ≥50 % on that region,
and merges them with the old outline. **Lowering the threshold, not raising it, is what adds
panels:** of the 30,892 scan detections, 100 % are ≥0.4 but only 38 % are ≥0.7, so a 0.7 threshold
would drop 62 % of them (the 0.7 "best" cell of the old zoom × confidence sweep was scored against
an assumed north azimuth on one roof, not against ground truth or completeness).

Every new detection **and every part of the old outline** must look like PV:
`texture ≥ 5 AND (dark share ≥ 0.3 OR B−R ≥ 10)`, with texture = mean |gray − 5×5 box mean|,
dark share = pixels with gray < 90, B−R = mean blue minus red. Calibration on seven stations:

| Region | dark share | B−R | texture | Verdict |
| --- | --- | --- | --- | --- |
| black / dark-blue modules | 0.51–0.96 | +3 … +23 | 6.8–21 | PV |
| light-blue modules (2662) | 0.01 | +21 | 15.6 | PV (by colour) |
| sun-glinted modules (4608) | 0.11–0.37 | +15 … +27 | 5.4–21 | PV (by colour) |
| bare ribbed roof (5637) | 0.03 | −18 | 13.5 | dropped |
| roof-step shadow (6649) | 1.00 | – | 3.8 | dropped (no texture) |

Brightness alone (first attempt) wrongly removed light-blue and sun-glinted modules; colour fixed
that. Remaining known limits: a glass skylight grid can pass (2662), and some large PV blocks are
missed by SAM3 even at zoom 21 / 0.25 (e.g. 5637, 6649), so outlines are more complete but not
complete. Site IDs, image names and `truth.csv` are unchanged (the measured azimuth belongs to the
station); crops are re-cut at the new auto zoom.

```bash
python refine_commercial.py           # review: before/after images in output/refine_review/
python refine_commercial.py --apply   # back up to data/sites_commercial_pre_refine/, then replace
```

### 3. Optional: measure reference azimuths

```bash
python measure_sites.py   # open http://127.0.0.1:5001
python measure_sites.py --type residential --first 100   # random residential sample (order is shuffled)
python measure_sites.py --type commercial                # all 69 commercial stations
python measure_sites.py --type residential --first match # residential sample = number of commercial sites (stations)
# Detected objects that are not PV (glass, skylights, roof sheeting, shade sails): press X
# (Exclude; reason defaults to `not-pv`). Other reasons: partial, multi-face (outline covers 2+
# roof faces, e.g. across a hip), unclear, other. Measure only the outlined array; the other faces
# of the same roof are separate sites (never average faces).
# Outline misses some panels of the array: still measure the whole roof face (same azimuth) and
# press I (`outline_incomplete` = 1); its share measures how complete the SAM3 scan outlines are.
# Excluded sites are never scored. The share of `not-pv` sites is the false-positive rate of the
# SAM3 site-finding scan (report it separately from the azimuth errors).
```

- **Edge + facing side** (default): click two points along the **horizontal (level) edge** of the
  array, i.e. parallel to the roof ridge / eave or to the rack row (as far apart as possible), then
  click the side the panels face (low / downslope side). Azimuth = perpendicular to that edge,
  pointing to that side. The level edge is usually but not always the longest one: an array that
  runs up the slope (narrow and deep) has its longest edge downslope, which would give a 90° error.
  Module orientation (portrait / landscape) does not matter.
- **Arrow**: click the high (upslope) edge, then the low edge.
- Record site type, mount (flush-pitched / tilted-rack / flat-low-tilt / east-west / tracker),
  confidence, and tick **Exclude** for unusable sites (trees, mixed orientations, east-west racks).
- Model estimates are not shown (blind measurement). Results go to `data/truth.csv`
  (`source = manual-ruler-nearmap-z21`); the benchmark skips excluded and unmeasured rows.
- Keys: Enter = save & next, ←/→ = navigate, R = reset, O = outline, X = exclude.
- This step is needed only for validation against measured truth. It may be skipped for
  automated estimates, but then the project cannot report true angular error or rank models
  by accuracy.

## Per-array commercial truth (ridge rule) and two-step evaluation (2026-11-11)

**Azimuth definition (strict ridge rule):** azimuth = the direction the array's LOW edge faces,
perpendicular to its level edge (0 = N, 90 = E, clockwise). `measure_sites.py` already measures this
way, but stores one azimuth per commercial station. A station can hold arrays on different roof
faces (e.g. both sides of a north–south ridge → east and west), so commercial truth is now refined
per array.

### Re-check hints (automatic, never change truth)

`array_truth.site_flags` checks each measured station:
- **Array alignment:** every array's edges should be parallel / perpendicular to the measured edge.
  Result (58 stations): all arrays align (median deviation < 1.5°), only single small pieces deviate.
  This cannot see arrays on opposite faces (same axis, 180° apart).
- **Roof-sheet direction:** on metal sheet roofs the ribs run down the slope, so a flush-mounted
  array's azimuth should run along the sheet lines. The dominant line direction around the arrays
  is measured with a structure tensor (consistency R). 24 of 58 stations have strong lines (R ≥ 0.2)
  crossing the measured azimuth. Spot checks: some are genuine candidates (e.g. site_5477: sheet
  lines E–W and a N–S gap between two array blocks → likely west + east faces, measured 350°;
  site_5264, site_3582), others are false alarms where the lines are ridges, gutters or skylight
  strips (e.g. site_5790). Hence a hint for re-measurement only.

### Annotation page

```bash
python annotate_commercial.py            # http://127.0.0.1:5002, all 58 measured stations
python annotate_commercial.py --flagged  # only the 29 stations with hints
```
Or double-click `annotate_commercial.command` (opens the page in the browser after ~20 s of start-up;
close the Terminal window to stop it). The page only works while that program runs.
- The yellow scan outline is split into arrays (connected components). All start in group A.
- **Assign (A):** click / drag-box arrays into the active group; shift-click = not PV.
- **Measure (M):** ruler per group (two clicks on the level edge, one on the low side; or arrow mode).
- **Draw (D):** polygon for a missed array, or click a dashed-cyan proposal to adopt it. Proposals
  are the cached outlines of the best-coverage model (`--proposals u_aerial_sam2`, default).
- **Rescan (R)** for stations with many missed panels: drag a box over the missed area; the chosen
  model reruns on that region only: SAM3 (`pv-bench-sam3-seg`, same workflow as the scan; default),
  `u_aerial_sam2` or `u_pvarray_sam2`. SAM3 misses some stations entirely: on a site_0026 crop it
  returned 0 detections at confidence 0.05 (also unmagnified), while `u_aerial_sam2` returned 31
  and `u_pvarray_sam2` 34 (one crop, 2026-11-15). The crop (+24 px context, at least 320 × 320 px
  around small boxes) is magnified up to 3× towards 1024 px and tiled 1024 px / 128 px overlap if
  larger; confidence 0.15 by default (floor 0.05). Detections are kept individually: masks larger
  than half the crop (roof) are dropped, a detection lying ≥ 60 % inside a higher-scoring one is a
  duplicate, the rest is clipped to the box and shown as **lime dashed** proposals. (Before
  2026-11-15 touching detections were merged, which fused low-confidence SAM3 output into one
  roof-sized blob, e.g. site_2962.)
- **Adopting proposals** (lime rescan or cyan `--proposals`): click one (any mode except Measure),
  shift-drag a box in Rescan mode to adopt every free proposal inside, or "Adopt all rescan".
  Overlap rule: each adopted proposal is cut by the existing PV arrays (and by proposals adopted
  before it, 1 px gap), slivers < 10 % of the proposal are dropped, so truth arrays never overlap.
  Proposals already covered are drawn grey and cannot be adopted again. Adopted arrays keep
  `source = rescan-<model>` / `proposal-<model>`, `rescan_threshold`, `det_conf`.
  Every rescan is cached per box + confidence + model + image content in
  `output/annotate_rescan/<site>.json` ("Clear rescan" renames the file, nothing is deleted).
  Needs `ROBOFLOW_API_KEY` in the terminal that starts the page: the `.command` launcher asks for it
  (kept in that session only, never written to disk); without it the rest of the page works.
- Line colours: yellow = scan outline (truth candidate), white = drawn / adopted array, cyan dashed =
  cached `--proposals` model output (default `u_aerial_sam2`), lime dashed = region rescan, pink
  dashed = roof-sheet line hint (H), white dotted = rescanned box. P toggles all proposals.
- **Annotation protocol (user decisions 2026-11-15)**
  1. False detections: shift-click → not PV (kept with `status = not-pv`, so they are counted).
  2. Missed panels: Rescan the region, lowering the confidence step by step until every panel is
     found (the rescan only serves to build the truth outlines); adopt all, then shift-click the extra (false) blocks. Every rescan is logged (box,
     threshold, raw detections, score range) in the station record (`rescan_log`); adopted arrays
     keep `rescan_threshold` and `det_conf` (highest SAM3 score in the block).
     Confidence floor 0.05 (enforced); below it the missed panels are drawn by hand.
  3. Direction groups: a block that runs over a ridge is ONE group (tick "spans ridge"); its
     azimuth is the face nearer north, if both are equally far from north the larger-area face.
     Separate groups only for genuinely different orientations. Not counted as within-station
     deviation.
  4. Earlier labels are reused: a new station opens with group A prefilled from the annotator's
     `truth.csv` row (azimuth → `azimuth_source = truth.csv`, mount → `mount_prefill`,
     confidence). Check them; re-measure (M) or change only if wrong (`azimuth_source = measured`,
     `mount_changed`). "Use previous azimuth for active group" applies the same to another group.
  Work can be done in batches: "Save draft" keeps a station open, the filter "not reviewed" and
  the header counter (reviewed x / 58) show what is left.
- **Archive (final):** "Archive station (final)" marks a reviewed station as part of the clean
  evaluation set (`archived`, `archived_at`) and copies the record to
  `data/truth_arrays_archive.json` (snapshot). The page opens on "open (not archived)" by default;
  saving an archived station asks for confirmation. 2026-11-15: 50 stations archived; not archived
  (open problems reported by the user): site_0026 (not saved; SAM3 finds nothing), site_1881 and
  site_2662 (crop cut at the top), site_2962 (rescan blob, re-check), site_3804, site_4029,
  site_5637, site_5790 (missed panels). site_6649 archived with `image seam`.
  Backup before the overlap fix: `data/truth_arrays.backup_2026-11-15_pre_overlapfix.json`.
- **Station table** `data/truth_stations.csv` (written on every save): groups and azimuths, ridge
  groups, reused azimuths, mount (changed or not), scan outlines kept / removed, drawn, proposals
  adopted / removed, number of rescans, lowest threshold used, rescan blocks adopted / removed,
  image seam, notes. Array-level columns added to `truth_arrays.csv`: `ridge_straddling`,
  `azimuth_source`, `mount_prefill`, `rescan_threshold`, `det_conf`.
- **Image seam** checkbox: tick when the orthomosaic shows a stitching seam on the station
  (exported as `image_seam` in `truth_arrays.csv`; counted by `eval_arrays.py`); see Limitations.
- Header: previous station azimuth from `truth.csv` and the hints; H toggles the sheet-line hint.
- "Save reviewed" requires every PV array to be in a measured group. Output:
  `data/truth_arrays.json` (authoritative) and `data/truth_arrays.csv` (one row per array).
  Only reviewed stations count as truth; `truth.csv` is left unchanged.

### Two-step evaluation (`eval_arrays.py`, cached results only)

```bash
python eval_arrays.py   # -> output/eval_arrays/step1_detection.csv, step1_per_station.csv, step2_azimuth.csv, step2_per_group.csv
```
- `step1_per_station.csv` (added 2026-11-16): step 1 per workflow × station (crop zoom, station hit, arrays,
  arrays covered ≥ 50 %, tp / fp / fn px); pooled sums = `step1_detection.csv`. Used to compare station subsets.
- **Step 1 detection** per workflow: station hit rate, array recall (≥ 50 % of an array covered),
  pixel precision / recall / IoU inside the station region (all outlines grown by 3 m).
- **Step 2 azimuth** per workflow × method: detections are matched to truth arrays (largest
  overlap); scored per direction group (primary unit) and per array; baselines `always_north` /
  `always_ew_axis`. `sam3_obb` (SAM3 + minAreaRect block, `obb_*`) is the combined detector + angle
  package.
- Bias: truth outlines start from SAM3 scan outlines, so pixel scores favour SAM3-like boundaries. Arrays
  adopted from a region rescan (`rescan-sam3`) or the `u_aerial_sam2` proposals add the same kind of
  bias; their `source` is kept so the step-1 scores can be repeated on manual-only outlines.

**90° matching (research benchmark; user decision 2026-11-15).** Models only deliver a line (the
long axis), the azimuth is taken perpendicular to it; whether that is right depends on the mount and
on how rows are cut into blocks. For error-checking a user-supplied azimuth, a 90° / 180° rotation is
a matter of matching, so every unit is also scored after rotating the SAME estimate by the best
multiple of 90° (`MedAE_m90`, `within_10_m90`, error 0–45°; never larger than the unmatched error)
and the rotation needed is reported (`rot0`, `rot90`, `rot180`; per group in
`step2_per_group.csv`: `abs_err_m90`, `rotation_to_match`). The m90 columns use the truth to pick
the rotation and are labelled as matched; the unmatched columns remain the "tell the user the
azimuth" result. Planned user side (later): a visual arrow per array the user rotates in 90° steps.

`python eval_arrays.py --set archived` (default; `--set reviewed` = all reviewed stations).
**Result, all 58 commercial stations archived / 60 direction groups (2026-11-16):**

| Step 1 detection | station hit | array recall ≥50 % | pixel precision | pixel recall | pixel IoU |
| --- | --- | --- | --- | --- | --- |
| sam3 | 0.86 | 0.61 | 0.98 | 0.81 | 0.79 |
| sam3_obb | 0.86 | 0.62 | 0.93 | 0.84 | 0.78 |
| u_aerial_sam2 | 0.98 | 0.56 | 0.98 | 0.67 | 0.66 |
| u_pvarray_sam2 | 0.84 | 0.35 | 0.90 | 0.63 | 0.58 |
| florence2_sam2 | 1.00 | 0.93 | 0.48 | 0.88 | 0.45 |
| u_nyxdet_sam2 | 0.72 | 0.21 | 0.96 | 0.29 | 0.28 |
| u_extraction_sam2 | 0.93 | 0.14 | 0.38 | 0.13 | 0.11 |

| Step 2 long axis (`minrect_axis`, per group) | coverage | MedAE | MedAE m90 | within 10° m90 | needed 90° |
| --- | --- | --- | --- | --- | --- |
| sam3 | 0.87 | 89.5° | 0.19° | 1.00 | 0.54 |
| sam3_obb | 0.87 | 89.5° | 0.21° | 1.00 | 0.54 |
| u_aerial_sam2 | 0.98 | 1.3° | 0.25° | 1.00 | 0.46 |
| u_pvarray_sam2 | 0.78 | 87.9° | 0.25° | 0.92 | 0.62 |
| u_nyxdet_sam2 | 0.72 | 89.0° | 0.22° | 0.95 | 0.61 |
| u_extraction_sam2 | 0.77 | 5.2° | 0.75° | 0.91 | 0.41 |
| florence2_sam2 | 0.28 | 72.7° | 1.58° | 0.71 | 0.59 |
| baseline always E–W axis | 1.00 | 10.8° | – | – | – |

Array recall is lower than in the first 50-station run because the later stations (0026, 1881, 2962,
3804, 4029, 5637, 5790) contain many small arrays added by rescan / proposals that the original
crops' detections miss (e.g. site_0026: SAM3 finds nothing; site_2962 / 5637: most rows came from
u_aerial_sam2 rescans). Several rescans on 2962 / 5637 were pre-run by Claude, not the annotator
(recorded in their `rescan_log`).

Reading: every model finds the array line almost exactly (matched MedAE ≤ 0.3° for the four main
detectors), but about half of the groups need a 90° rotation, so unmatched MedAE flips between
~3° and ~89° depending on which half dominates. The unmatched score mostly measures the long/short
choice, not the detection.

Older code check on PROVISIONAL truth (uncorrected yellow outlines + station azimuths, i.e. agreement
with the scan baseline; superseded by the table above): pixel IoU sam3 0.80, sam3_obb 0.79, u_aerial_sam2
0.65, u_pvarray_sam2 0.58, florence2_sam2 0.45 (array recall 0.92 but precision 0.49),
u_nyxdet_sam2 0.29, u_extraction_sam2 0.11; station hit rate highest for florence2_sam2 (1.00) and
u_aerial_sam2 (0.97), sam3 0.86.

### Standardised input: zoom 21 for every station (`benchmark_tiled.py`, user request 2026-11-16)

Fixed rule (also the rule for a later upload tool): (1) always Nearmap zoom 21; (2) a station whose
zoom-21 crop is ≤ 2048 px on both sides is one image; (3) a larger one is split per axis into the
fewest equal tiles ≤ 2048 px with ≥ 192 px (≈ 12 m) overlap; (4) every workflow runs on every tile with
its default settings; (5) tile results are shifted into station coordinates, and two polygons from
different tiles sharing ≥ 30 % of the smaller one are replaced by their union (highest confidence);
polygons of one tile are never fused. The merged station result is written in the crop's pixel
coordinates and in the raw-cache format of `benchmark_workflows.py`, so `eval_arrays.py` is unchanged.
The 45 stations that already are zoom-21 single crops are copied from `output/benchmark_commercial/raw`.

```bash
python benchmark_tiled.py --dry-run     # plan, crop registration, imagery check; no Roboflow call
python benchmark_tiled.py               # needs ROBOFLOW_API_KEY (+ NEARMAP_API_KEY for uncached map tiles)
python eval_arrays.py --raw output/benchmark_tiled/raw --out output/eval_arrays_tiled
```
`benchmark_tiled.command` = double-click launcher (asks both keys, session only, runs both steps and
prints the two step-1 tables). Dry run (2026-11-16): 13 stations → 38 tiles (1×2 … 2×3 per station),
38 × 8 workflows = 304 workflow calls; 8 zoom-21 map tiles are not in `data/nearmap_cache` yet. The crop
position is not in `sites.csv` (lat / lon = outline centroid), so each crop is located by template
matching against the cached zoom-20 scan imagery (scores 0.87–0.99; stop below 0.8).
**Run 2026-11-16** from Claude Code on the user's Mac (keys read from the local key file into
environment variables only; the Cowork sandbox could not reach Roboflow / Nearmap): 8 missing zoom-21
map tiles fetched, 304 / 304 workflow calls OK, results in `output/benchmark_tiled/` (`tiles/`,
`tiles_raw/`, merged `raw/`, `tiling.csv`) and `output/eval_arrays_tiled/`. `output/eval_arrays/`
(one crop per station) is unchanged and stays the main result; the 45 zoom-21 stations are identical
in both. sam3_obb: after merging, `rect` is the minimum-area rectangle of the merged polygon.

13 large stations (798 truth arrays = 59 % of all), one crop at zoom 19–20 → zoom-21 tiles:

| Workflow | Stations missed (of 13) | Array recall ≥ 50 % | Pixel precision | Pixel recall | Pixel IoU |
| --- | --- | --- | --- | --- | --- |
| sam3 | 5 → 1 | 0.49 → 0.60 | 0.93 → 0.98 | 0.64 → 0.67 | 0.61 → 0.66 |
| sam3_obb | 5 → 1 | 0.49 → 0.60 | 0.85 → 0.92 | 0.66 → 0.69 | 0.59 → 0.65 |
| u_aerial_sam2 | 0 → 0 | 0.37 → 0.70 | 0.97 → 0.97 | 0.51 → 0.65 | 0.50 → 0.64 |
| u_pvarray_sam2 | 5 → 0 | 0.27 → 0.31 | 0.73 → 0.94 | 0.43 → 0.56 | 0.37 → 0.54 |
| u_extraction_sam2 | 1 → 0 | 0.10 → 0.16 | 0.47 → 0.46 | 0.14 → 0.21 | 0.12 → 0.17 |
| u_nyxdet_sam2 | 9 → 1 | 0.04 → 0.17 | 0.91 → 0.96 | 0.05 → 0.27 | 0.05 → 0.27 |
| florence2_sam2 | 0 → 0 | 0.98 → 0.99 | 0.43 → 0.45 | 0.87 → 0.98 | 0.41 → 0.45 |

All 58 stations, standardised zoom 21 (main benchmark in brackets); groups = direction groups of 60 whose
minimum-area-rectangle long axis is within 10°:

| Workflow | Station hit | Array recall | Pixel IoU | Groups within 10° after 90° matching | Groups within 10° unmatched |
| --- | --- | --- | --- | --- | --- |
| u_aerial_sam2 | 0.98 (0.98) | 0.75 (0.56) | 0.69 (0.66) | 59 (59) | 33 (32) |
| sam3 | 0.93 (0.86) | 0.68 (0.61) | 0.81 (0.79) | 56 (52) | 27 (24) |
| sam3_obb | 0.93 (0.86) | 0.68 (0.62) | 0.80 (0.78) | 55 (52) | 26 (24) |
| u_pvarray_sam2 | 0.93 (0.84) | 0.37 (0.35) | 0.63 (0.58) | 50 (43) | 22 (18) |
| u_nyxdet_sam2 | 0.86 (0.72) | 0.29 (0.21) | 0.34 (0.28) | 49 (41) | 21 (17) |
| u_extraction_sam2 | 0.95 (0.93) | 0.18 (0.14) | 0.12 (0.11) | 41 (42) | 27 (25) |
| florence2_sam2 | 1.00 (1.00) | 0.93 (0.93) | 0.46 (0.45) | 17 (12) | 8 (6) |

Reading: crop zoom was a confounder for every workflow, not only SAM3-type ones (u_aerial_sam2 found
every large station at both resolutions but covered only 37 % of their arrays at zoom 19–20, 70 % at
zoom 21). Precision did not drop → tile merging adds no duplicates. SAM 3 still misses site_0026 at
zoom 21. YOLO-World: 0 boxes on all 38 tiles. The 90° problem is unchanged (sam3: 29 of 56 scored groups
need 90°, was 28 of 52; matched MedAE 0.18° vs 0.19°): resolution adds coverage, not the row direction.
Top-4 order unchanged; gap first–second 7 → 3 groups. Caveats: truth outlines of these stations were
drawn on the zoom 19–20 crops and the evaluation runs at crop resolution; one overlap width and one merge
threshold tried.

### Resolution sensitivity (`resolution_sweep.py`, `image_clarity.py`)

Map input today: residential sites all Nearmap **z21** (6.2 cm/px); commercial stations use the
highest zoom in z18–21 that fits the station into 2048 px: 56 × z21, 11 × z20, 2 × z19 (stored per
site in `sites.csv`). Where the yellow outlines come from: suburb scan with SAM3 at z20 (1024 px tiles,
128 px overlap, confidence 0.4); commercial stations then rescanned building-wide at z21 (1024 px
tiles, 192 px overlap, confidence 0.25, PV-look filter; `refine_commercial.py`). So the outlines are
at a uniform z21 regardless of station size, but the crops sent to the benchmark models are not:
large stations got z20 / z19 crops. Effect in the commercial benchmark (stations missed entirely):
sam3 3/45 at z21 vs 5/13 at z19–20; u_pvarray_sam2 3/45 vs 5/13; u_aerial_sam2 1/45 vs 1/13;
florence2_sam2 2/45 vs 2/13. Crop zoom is therefore a confounder for SAM3-type models; a fixed-z21
tiled benchmark of large stations removes it (done 2026-11-16, section above: sam3 5/13 → 1/13).

```bash
python resolution_sweep.py --dry-run                        # degraded images + effective GSD only
python resolution_sweep.py --workflows u_aerial_sam2,sam3   # needs ROBOFLOW_API_KEY
python resolution_sweep.py --mode up                        # over-zoomed tiles (upsampled back)
python image_clarity.py --site site_0034 --image other_source.png   # effective GSD of a real image
```
- Degrades the Nearmap crops to 0.10 / 0.15 / 0.20 / 0.30 / 0.50 m/px (area average), sends them
  to the workflows, scores detection (vs outline / reviewed per-array truth) and long-axis error
  (vs station truth); `summary_<mode>.csv`, `resolution_curve_<mode>.png`.
- API cost: stations × levels × workflows calls (58 × 5 × 2 = 580 for the default); cached in
  `output/resolution/raw/`. The native level reuses `output/benchmark_commercial/raw/`.
- **Effective GSD:** a contrast-free high-frequency ratio compared with the same site's Nearmap crop
  degraded by known factors; it measures real detail, not the nominal zoom (tiles are often
  upsampled). Synthetic check (2.7× degradation + JPEG q75): estimate within ~15 %.
- Real Google / Bing imagery: check the provider's terms before using tiles for analysis; the
  simulation needs no third-party imagery.

### Residential orientation groups per house (`count_residential.py`, 2026-11-16)

User decision: for residential the target is the spread of PV over roof faces, so instead of a ruler
per array the annotator gives one number per sampled site: how many different orientations (roof
faces with PV, ridge rule) the PV on the house under the site's (yellow) array has, counting PV that
the scan did not outline too (`missed_pv` flag). Sample = the same first-N residential sites as
`measure_sites.py --first match` (N = 58 commercial stations); all 58 are in different scan
installations, so no house is counted twice. Unit = house: a scan "installation" (arrays within
`--install-gap-m`) can span several neighbouring houses (e.g. site_0007: 4 houses), so its other
arrays are only drawn in cyan as context. Crops (array bbox + 12 m, ≥ 480 px) are cut from the cached
Nearmap z21 tiles: no API call; cached in `output/res_context/` (licensed: never publish).

```bash
python count_residential.py            # or double-click count_residential.command; http://127.0.0.1:5003
```
Keys: 1–9 = number of groups (save & next), ←/→, X = exclude (not-pv / unclear / cut-off / other),
M = PV not outlined. Output `data/truth_res_groups.csv`: site_id, installation, n_groups, missed_pv,
exclude, exclude_reason, notes, updated.

**Result (58 residential houses, counted 2026-11-16; 0 excluded, 0 with un-outlined PV):**

| Orientation groups | 1 | 2 | 3 | mean | median |
| --- | --- | --- | --- | --- | --- |
| Residential houses (n = 58) | 9 (16 %) | 35 (60 %) | 14 (24 %) | 2.09 | 2 |
| Commercial stations (n = 58, archived per-array truth) | 56 (97 %) | 2 (3 %) | 0 | 1.03 | 1 |

84 % of houses carry PV on two or more roof faces, against 3 % of commercial stations: a residential
estimate must be per array (per face), one azimuth per site is not enough.

### Residential vs commercial spread (`azimuth_distribution.py`)

Commercial azimuths are near-uniform (north), residential arrays sit on every roof face (south
included), so residential is sampled with the same number of units as commercial
(`measure_sites.py --first match` = number of commercial sites (stations) with truth, currently 58;
user decision 2026-11-12: count sites, not direction groups). Within-station deviation of reviewed
stations goes to `station_spread.csv` (groups, max deviation, area share > 20°). Current truth: commercial n = 58, R = 0.96, circular std 15.8°, 0 % south half;
residential n = 17 (incomplete), R = 0.73, circular std 45.8°, 12 % south half.

## Model Benchmark (Stage 1)

Goal: compare detection models and azimuth-extraction methods on the same images, against
known (ground-truth) azimuths. Every workflow only returns panel outlines; azimuth is computed
locally by `benchmark_workflows.py` with identical code for every model.

Note: the workflow used by `initial.py` (`find-solar-panels`) runs **SAM3** (zero-shot, text prompt
"solar panel"), not YOLOv8.

### Workflows in the Roboflow workspace (`manuel-guan-s-workspace`)

| Key | Workflow ID | Model | Training needed |
| --- | --- | --- | --- |
| `sam3` | `pv-bench-sam3-seg` | SAM3 zero-shot segmentation | No |
| `sam3_obb` | `pv-bench-obb-sam3-minarearect` | SAM3 + minimum-area rotated rectangle (OBB) | No |
| `yoloworld_sam2` | `pv-bench-yolo-world-sam2` | YOLO-World zero-shot detector + SAM2 mask | No |
| `florence2_sam2` | `pv-bench-florence-2-sam2` | Florence-2 grounded detector + SAM2 mask | No |
| `u_extraction_sam2` | `pv-bench-universe-solar-panel-extraction-yolo26-seg-sam2` | Universe `solar-panel-extraction/4` (YOLO26n-seg) + SAM2 | No (pretrained) |
| `u_pvarray_sam2` | `pv-bench-universe-pv-array-segmentation-yolo26-seg-sam2` | Universe `pv-array-segmentation/6` (YOLO26n-seg) + SAM2 | No (pretrained) |
| `u_nyxdet_sam2` | `pv-bench-universe-solar-detection-detector-sam2` | Universe `solar-detection-o0ay4/2` (detector) + SAM2 | No (pretrained) |
| `u_aerial_sam2` | `pv-bench-universe-aerial-solar-panels-yolov8s-sam2` | Universe `brad-dwyer/aerial-solar-panels/6` (YOLOv8s detector, 53 training images) + SAM2 | No (pretrained) |
| `u_extraction_raw`, `u_pvarray_raw` | (same workflows, `raw` output) | Universe model masks without SAM2 refinement | No |

The Universe models are public models trained by other users on aerial solar imagery. Their raw
masks are coarse and mostly axis-aligned (0°/90°), so SAM2 refinement is applied before azimuth
extraction; the `*_raw` keys are kept to show the difference.

Behaviour observed on the first 20 commercial sites (2026-10-12, user key):

- All seven workflows run on the serverless API (no 401 / GPU errors).
- `yoloworld_sam2`: YOLO-World returned **zero boxes on every site** (even at confidence 0.05).
  SAM2 with no box prompts still emits low-confidence fragments; the benchmark ignores SAM2
  output whenever the detector output (`boxes`, or `raw` for the Universe workflows; the `raw`
  case was added 2026-11-02, before that empty Universe detections were not caught) is empty, so
  this workflow scores as a miss. Probe (2026-11-02, YOLO-World v2-l, confidence 0.001, three
  sites): prompts "solar panel(s)", "solar array", "rooftop solar" → no box at all;
  "photovoltaic panel" max 0.004; "roof" max 0.009; but **"car" up to 0.775** on the same images.
  The model works on aerial images but does not recognise top-down PV (trained on ground-level
  imagery): a domain-gap negative result, not a configuration error. YOLO-family models only
  work when trained on aerial PV (the Universe YOLO26 / YOLOv8 models below).
- `florence2_sam2`: Florence-2 often returns one box covering the whole image, so SAM2 masks
  are prompted by a meaningless box; results are kept as the model's output.
- `sam3_obb`: when SAM3 finds no panel, the minAreaRect block fails with "Mask missing"
  (HTTP 500). The benchmark records this as a miss and caches it, so it is not retried.
- `sam3` found nothing on 6/20 commercial zoom-21 crops that SAM3 had detected during the
  zoom-20 scan (same confidence 0.4).

Planned later (requires labelled training data): custom-trained YOLOv8-OBB / YOLO26-OBB.

### Ground truth

Generated by `scan_sites.py` + `measure_sites.py` (see above). Manual alternative: put north-up images in `data/sites/` and fill `data/truth.csv`
using `data/truth_template.csv`:

```text
image,true_azimuth_deg,lat,source,notes
```

Azimuth convention: 0 = north, 90 = east, clockwise. `lat < 0` = southern hemisphere.

### Run

```bash
python benchmark_workflows.py --images data/sites --truth data/truth.csv
# or a subset:
python benchmark_workflows.py --images data/sites --truth data/truth.csv --workflows sam3,u_pvarray_sam2
# one site type only (report residential and commercial separately):
python benchmark_workflows.py --images data/sites --truth data/truth.csv --type commercial --out output/benchmark_commercial
```

Readable English report (no API calls; reads the CSVs above): `REPORT.md` with the best long-axis
method per workflow, 95 % bootstrap CI of MedAE, swap rate, edge-direction error, all axis methods,
the old azimuth rules as an appendix, plus `axis_error_hist.png` (per-site error histograms):

```bash
python report_benchmark.py --bench output/benchmark_commercial --type commercial
# -> output/benchmark_commercial/REPORT.md, axis_error_hist.png
```

To produce automated azimuth estimates without manually measured truth:

```bash
python benchmark_workflows.py --images data/sites
```

This runs the selected Roboflow workflows and writes estimates, detections, and model
coverage to `output/benchmark/`. Latitude is read from `data/sites/sites.csv` so the
hemisphere-based 180° disambiguation can be applied; only images listed in `sites.csv` are
benchmarked, so `aoi_overview.png` and other non-site images in the folder are skipped. Without an independent truth CSV,
the error columns in the CSV outputs are intentionally blank: these are model estimates,
not validated accuracy measurements. Comparing those estimates to each other does not
establish which one is correct. Use `--truth` only when it contains an independent
reference bearing for each evaluated site.

A model detection belongs to the site if its centroid lies on the site mask (grown ~1 m) **or** at
least 20 % of its area does. The overlap rule keeps whole-array polygons whose centroid falls off
an incomplete scan outline (on the archived 100 sites it raised coverage for Florence-2 and the
Universe models; SAM3 unchanged).

Raw responses are cached in `output/benchmark/raw/<workflow>/<site>_<image hash>.json`, so reruns
do not repeat API calls, and a regenerated dataset (same `site_XXXX` name, different image) never
reuses a stale result. With `--truth`, only measured, non-excluded sites are sent to the workflows,
so the benchmark can be rerun incrementally while measuring (e.g. every few hundred sites); only the
new sites cost API calls. `--workers N` (default 4) fetches uncached results N at a time first.
The 2026-10-12 100-site benchmark (estimates only) is archived in `output/benchmark_v4_100sites/`
with `data/sites_v4_archive/`.
A workflow that detects nothing on any site still gets a `summary.csv` row (`method = none`,
coverage 0), so it is not silently missing from the table.

**Commercial benchmark (2026-11-02, `output/benchmark_commercial/`, 58 measured stations,
refined outlines).** Truth is concentrated near north (36 % within ±10° of 0°, 84 % within ±20°),
so a trivial **always-0° baseline** scores MedAE 10.8°, MAE 12.9°, within ±10° 36 %, ±20° 84 %.
With the existing rules (`*_par` / `*_perp`) every model has MedAE 7–63°, and none beats the
baseline significantly (best: `u_pvarray_raw pca_par` 7.2°, 95 % bootstrap CI 2.5–19.0°).
Errors are bimodal: ~40 % of sites within 10°, ~40 % at 60–90°. Diagnosis: the **axis** is right
(SAM3: axis error mod 90° median 0.3°, 76 % within 10°), but the fixed par/perp rule picks the
wrong one of the two perpendicular directions on many stations (blocks of rows have arbitrary
long axes). Choosing the par/perp candidate nearer to north gives SAM3 MedAE 0.4°, ±10° 76 %,
±20° 88 %, but that **builds in a north prior** (it can never output more than 45° from north), so
it is not acceptable for residential arrays; see the plan in `CLAUDE.md`.

**Long-axis error (2026-11-04, commercial, 58 stations; user decision: score the long axis, not
tilt or facing side).** Baseline `always_ew_axis`: MedAE 10.8°, ±10° 36 %, ±20° 85 %. Best:
`u_aerial_sam2 minrect_axis` MedAE 2.0° (coverage 0.97) and `pca_axis` 3.6°, then
`u_extraction_raw pca_axis` 11.5°. SAM3 / SAM3-OBB / u_pvarray / u_nyxdet: MedAE 78–89°.
Every model is **bimodal**: about half of the stations within 10° and 42–71 % with
`swap_gt_45` (long / short axis swapped). On commercial roofs a detected polygon is usually a
block of several rows whose long side runs across the rows, so the mask's long axis is the row
axis only about half the time; the edge orientation itself is precise (axis error mod 90° median
0.3° for SAM3, see above). Next: a cue that tells the row direction inside a block (see `CLAUDE.md`).

Update (same day): added `u_aerial_sam2` (Universe YOLOv8s `aerial-solar-panels/6` + SAM2) and
fixed the empty-detector check for Universe workflows (`raw` output). The fix lowers coverage
where SAM2 had been scoring fragments without any detector box: `u_nyxdet_sam2` 0.90 → 0.72,
`u_pvarray_sam2` 0.97 → 0.86. `u_aerial_sam2` has the **highest coverage (0.97, 56/58)**, axis
error median 0.7° (75 % within 10°); with the fixed rules its best is `pca_perp` MedAE 18.1°, with
the nearer-north choice 0.9°. SAM3 still has the most accurate axis (0.3–0.4°, coverage 0.86).

First full run on the earlier 80-site dataset (`data/sites_v3_archive/`, output in `output/benchmark_v3_80sites/`; 2026-10-12, estimates only) — sites with at least one detection on the
target array:

| Workflow | Residential (60) | Commercial (20) |
| --- | --- | --- |
| `sam3`, `sam3_obb` | 60 | 14 |
| `u_nyxdet_sam2` | 47 | 16 |
| `u_extraction_sam2` | 41 | 16 |
| `u_extraction_raw` | 37 | 14 |
| `florence2_sam2` | 29 | 16 |
| `u_pvarray_sam2` | 32 | 13 |
| `u_pvarray_raw` | 23 | 13 |
| `yoloworld_sam2` | 0 | 0 |

Suburb dataset (current `data/sites/`, 100 sites, 2026-10-12, estimates only, no API errors):

| Workflow | Residential arrays (35) | Commercial stations (65) |
| --- | --- | --- |
| `sam3`, `sam3_obb` | 35 | 57 |
| `u_nyxdet_sam2` | 30 | 60 |
| `u_extraction_sam2` | 23 | 53 |
| `u_extraction_raw` | 19 | 39 |
| `florence2_sam2` | 20 | 44 |
| `u_pvarray_sam2` | 13 | 57 |
| `u_pvarray_raw` | 10 | 50 |
| `yoloworld_sam2` | 0 | 0 |

Coverage is biased in favour of SAM3, because the sites themselves were found with SAM3.
Accuracy (MedAE etc.) needs the hand-measured truth and is not available yet.
When `data/sites/masks/` exists (`--masks`), only detections whose centroid lies on the target
array (mask grown by ~1 m) are scored, so neighbouring arrays in the crop are ignored.

### Azimuth methods compared

| Method | Description |
| --- | --- |
| `pca_par` / `pca_perp` | PCA principal axis of the filled mask; azimuth parallel / perpendicular to it |
| `minrect_par` / `minrect_perp` | Long side of minimum-area rotated rectangle; parallel / perpendicular |
| `obb_par` / `obb_perp` | Long side of the OBB returned by `sam3_obb` |
| `pca_axis` / `minrect_axis` / `obb_axis` | **Long-axis error** (primary since 2026-11-04): the model's long axis as a line bearing (mod 180°, no facing side), per site the area-weighted doubled-angle mean, scored against the measured array edge (the ruler's two edge clicks run along the array's long axis; truth axis = ruler azimuth + 90° mod 180°). Error 0–90°; `swap_gt_45` = share of sites where the model's long axis is closer to the measured short side |
| `baseline` `always_north` / `always_ew_axis` | Trivial baselines on every scored site: azimuth 0° / long axis east–west |

All methods resolve the 180° ambiguity by choosing the candidate closest to the equator-facing
direction. **Open issue:** `initial.py` currently uses the *parallel* rule (azimuth = long axis).
This is correct for arrays deeper (N–S) than wide, but gives ~90° error for typical E–W-wide
residential arrays. The benchmark reports both rules so the data decides.

### Outputs (`output/benchmark/`)

- `summary.csv`: per workflow × method — sites, coverage, MedAE (primary), MAE, share within ±10° / ±20°, share of 180° flips
- `per_image.csv`: site-level azimuth (area-weighted circular mean) vs truth
- `detections.csv`: one row per detected panel

## Output Structure

Each run creates a separate directory under `output/`, for example:

```text
output/
└── <latitude>_<longitude>/
    └── zoom21_1024x1024_conf0.7/
        ├── map_input.png
        ├── result.json
        ├── azimuths.json
        ├── mask_overlay.png
        └── visualization_0.jpg
```

Runs using local images usually create directories beginning with `image_<filename>`. The main output files are:

- `result.json`: Raw response from the Roboflow Workflow.
- `azimuths.json`: Detection count, azimuths, confidence values, and per-object details.
- `mask_overlay.png`: Visualisation of segmentation masks and estimated azimuths.
- `overlay.png`: Visualisation generated when only bounding-box predictions are returned.
- `visualization_*.png/jpg`: Visualisations extracted from the Workflow response.

## Notes

- When downloading map imagery by coordinates, the map service must cover the specified location and zoom level. If the request fails, try a lower `--zoom` value.
- `azimuth_mae_grid.py` reuses an existing `azimuths.json` when available and only reruns detection when it is missing.
- Keep `ROBOFLOW_API_KEY`, map API keys, and other credentials secure. Do not store them in a public repository.

## Limitations

- **Orthomosaic seams (Nearmap).** Nearmap vertical imagery is a mosaic stitched from many
  overlapping frames, sometimes from different passes. Along a seamline a roof can show an offset
  or broken edge, a brightness / colour step, a different building lean, or panels that are cut,
  doubled or missing. Effects here: detection can split or drop an array at the seam (lower model
  confidence; outline pieces on either side), and edge-based azimuth measurement (ruler and model
  long axis) can be biased where the level edge crosses the seam. Stations with a visible seam are
  flagged by hand on the annotation page (`image_seam`); the number of affected stations and a
  sensitivity check (results with / without them) are to be reported once annotation is finished
  (not measured yet).
- **Ridge-straddling arrays on commercial roofs.** Commercial roofs are either flat (tilted racks,
  one azimuth) or low-pitch ridged. On ridged roofs one continuous block of panels can run over the
  ridge, so it holds two faces with opposite azimuths (θ and θ + 180°). From above this is hard to
  see (the ridge is barely visible at low pitch; the main cue is the triangular shadow at the gable
  ends), and the CV models return one mask across the ridge, so they cannot assign the facing side.
  The primary commercial metric (long-axis error, mod 180°) is not affected; the facing side and
  the azimuth distribution are. In the truth such a block is split into two direction groups and
  reported as an opposite-face (bimodal) station, not as within-station deviation.
- Truth outlines start from SAM3 scan outlines, so pixel-level detection scores favour SAM3-like
  boundaries (see Two-step evaluation).
- **Crop extent.** Each commercial crop is the yellow station outline + 8 m margin, so panels the
  scan missed near the edge can be cut off by the image border (e.g. site_1881 top, site_2662 top
  reported 2026-11-15). These stations need a re-cut with a larger extent (not done yet).
- **Roof pitch ignored for low-pitch ridged roofs.** Where shadows show a pitched roof but panels
  run over the ridge (e.g. site_1010, site_5477), the station is one group with the north-facing
  azimuth (user decision 2026-11-15).
- Commercial crops use z18–21 depending on station size, a confounder for detection (see
  Resolution sensitivity).
- **90° ambiguity not resolved without truth (user decision 2026-11-16: reported as a limitation).**
  Every model finds the array line (matched MedAE ≤ 0.25°) but about half of the commercial direction
  groups have the long / short axis swapped. The 90° matching (`*_m90`) uses the truth to pick the
  rotation, so it is a diagnostic, not a method. A truth-free choice from the row direction inside the
  mask (inter-row gaps / shadow stripes via FFT or structure tensor) was proposed but is not
  implemented or evaluated; it is listed as future work in the thesis report.

## Thesis report (`Thesis report writing/`)

`Thesis_C_Final_Report_DRAFT_v2.docx` = current draft of the final report (2026-11-16, revision 2;
`Thesis_C_Final_Report_DRAFT.docx` is the first draft, superseded). It is built on the literature-review
.docx so that its Zotero citation fields, figures, equations and bibliography stay live (existing
citations are reused as live fields in the new text). Headings / captions / tables are English, new
body text is Chinese in paragraph form for the author to edit. Yellow `[...]` = placeholder (new
citations to insert with Zotero, abstract to translate, acknowledgements).

User decisions 2026-11-16 (revision 2):
- **Layout** from the school's LaTeX class (`Final report templates for Latex (1)/unswthesis.cls`,
  used as a reference only; the report stays a Word file): A4, binding margin 40 mm / outer 25 mm,
  11 pt, 1.5 line spacing, no indent, chapters on a new page ("Chapter N" + title), running header
  (author left, title italic right), centred page number, roman front matter, crest title page.
- **Paragraphs instead of bullet lists** (only the variable lists under the review's equations remain).
- **Complete-thesis framing:** forward-looking Thesis A material is not carried over (research plan,
  old problem statement / aims with YOLOv8-OBB and the PV performance model, two "this study will"
  sentences in chapter 2).
- **Story:** SAM 3 = baseline; challengers = YOLOv8s / YOLO26 Universe models + SAM 2, Florence-2 + SAM 2,
  YOLO-World + SAM 2. Results order: detection accuracy on commercial stations → azimuth extraction
  (which method has the smallest error) → why recorded azimuths deviate from the as-built azimuth.
- **New aim (RQ3): why recorded (metadata) azimuth differs from the as-built azimuth.** No registry
  metadata exists for the area, so measured azimuths are compared with ways of recording (due north,
  nearest cardinal, 8-point, 16-point compass) and with "one azimuth per system". Findings (60 commercial
  groups): azimuths cluster at about −10° (20 groups), +10° (14), −30° (6) from north, only 9 within
  ±2.5° of north → median deviation 10.8° (north), 10.7° (cardinal and 8-point), 9.3° (16-point);
  58 houses hold 121 orientation groups, 63 (52 %) not described by one value; 9/58 stations have
  ridge-spanning blocks. Stated limitation: mechanisms, not an error rate of a real registry.

All workflows had already been run on the 58 stations (raw cache complete, no new API calls);
YOLO-World is cached too and scores 0 on every station.

```bash
python "Thesis report writing/build/make_figures.py" [--imagery]   # charts -> Thesis report writing/figures/
python "Thesis report writing/build/build_report.py" [--out NAME.docx] [--force]   # rebuilds from scratch
```
`build_report.py` refuses to overwrite an existing draft without `--force`: it does not read back
edits made in Word. Tables are filled from `output/eval_arrays/*.csv`; text numbers are written in
`build/content.py`. Figures 9, 12 and 16 (and `figures/fig_example_*.png`) contain Nearmap imagery:
keep the attribution and check the licence before the thesis is made public.
Not done in the report: residential azimuth accuracy (only 17 arrays measured), PV-performance impact
(Gap 4, future work), truth-free 90° disambiguation, comparison with real registry metadata.

**Standardised zoom-21 run added to the report (2026-11-16, evening; user: add, keep the existing numbers):** method text and
tile-plan table at the end of 4.6 (Table 4.4), new section **5.5 Effect of Standardising the Input to Zoom 21**
(Tables 5.8 / 5.9, Figure 5.8 = `fig_tiled.png` from `make_figures.py`), old 5.5 Summary → 5.6 (overall ranking now
Table 5.10), one sentence each in the abstract, 5.2, 5.6, 6.5, 7.1, 7.2, Appendix A. 5.2–5.4 still report the
one-crop benchmark. All numbers of the new section are computed in `content.py` from `output/eval_arrays*/step1_per_station.csv`,
`step2_per_group.csv` and `output/benchmark_tiled/tiling.csv` (assertions guard the claims). Now 23 figures, 20 tables.
**2026-11-16 (evening), two user decisions.** (1) *Two rankings instead of one* (Table 5.10): detection ranking =
outline error 1 − pixel IoU (SAM 3 first, 0.21), azimuth ranking = direction groups of 60 with a long axis within
10° after 90° matching (Aerial-YOLOv8s + SAM 2 first, 59 / 60); they differ, and section 5.6 says why. Table 5.9
calls its rank column "Azimuth rank". (2) *Key terms in English inside the Chinese body* (direction group, station,
array, azimuth, long axis, minimum-area rectangle, station hit rate, MedAE, ground truth, workflow, zoom …; 921
replacements in `build/content.py`), so the author controls the terminology when translating. New body text must
follow the same rule. Title settled by the user (later the same evening): "From Satellite Imagery to Azimuth: Benchmarking Computer Vision Models for Photovoltaic Azimuth Verification" ("As-Built" removed). An "Author Contribution" statement (school requirement, after the abstract) was added as a draft with placeholders; it discloses that the code and the first draft of chapters 4-7 were written with an AI assistant: the user must confirm it against the course rules.

2026-11-16 20:45: **the user has started translating the report in Word (OneDrive working copy). Do NOT run `build_report.py` onto that file any more**: it would discard the translation. From now on change the .docx directly (unpack, edit XML, repack) and only on request; `content.py` is no longer the source of truth for the text. The user writes the Author Contribution, abstract, acknowledgements and inserts the Zotero citations himself. Open: main body is 74 pages vs the 70-page limit (to be handled after translation); layout check in Word after translation.

2026-11-18 (user decision): **do not change the report file at all any more**; new material goes into a separate file with the report's styles, which the user pastes in himself: `Thesis_C_Additions.docx` in the OneDrive `report/` folder (`build/build_additions.py`; figures from `build/extra_figures.py` → `figures/extra/`, no API call). Nine figures + one table: scan tiles and 128 px overlap, SAM 3 confidence threshold on the TETB pilot image (0.2 / 0.5 / 0.8, same image), ruler-page screenshot (site_0034, clicks replayed for the screenshot; made in Claude's sandbox with headless Chrome), detector boxes vs SAM 2 masks (site_0034), small vs large station (site_0034 / site_3519), tiling and merge (site_3519: 165 tile detections → 153 merged), zoom 19 vs zoom 21 detail and mosaic seam (both site_6649), and a confidence sensitivity curve on the 58 stations from the cached SAM 3 detections (`figures/extra/conf_sensitivity.csv`; workflow ran at 0.40, so only higher thresholds: hit 0.86 → 0.78 at 0.70 → 0.29 at 0.90, pixel precision 0.98 → 0.99). Captions carry the chapter prefix + SEQ field without restart (select all + F9 after pasting); in-text references are yellow placeholders. Google-screenshot vs Nearmap comparison (user idea, tried on the UNSW main library): not done; a one-station script was drafted on 2026-11-18 and then dropped by the user before it was run.

**The working copy lives in the user's OneDrive** (default output of `build_report.py` whenever that folder exists; `--out` still overrides) (`OneDrive-UNSW/Thesis/report/Thesis_C_Final_Report.docx`; the user moved it
and left an alias in `Thesis report writing/`): rebuild with `--out "<absolute path>" --force`. Before overwriting, the copy was
compared with a fresh build: saved by Word (fields updated) but no text edits.

**Working file from 2026-11-16 (later): `Thesis_C_Final_Report.docx`** — one file, overwritten by every
rebuild (user: no more numbered versions; v2 / v3 are old snapshots and can be deleted). `build_report.py`
refuses to run while the file is open in Word (lock file). Changes against v3: new title "From Satellite
Imagery to As-Built Azimuth: Benchmarking Computer Vision Models for Photovoltaic Azimuth Verification"
(proposed by Claude, same length as the old one so the header stays two lines; user to confirm), header row
repeated on every page for the two literature-review tables, rows never split across pages.

**Revision 3 (2026-11-16): `Thesis_C_Final_Report_DRAFT_v3.docx`** (v2 kept next to it). User decisions: follow the school's LaTeX class strictly; literature review
aligned to the same layout; detailed block diagrams; residential sites only for the orientation
distribution; Thesis A Aim 3 (PV-performance model) not done → stated in 1.3 / 6.5 / 7.2; models are
off-the-shelf, so list the adjustable parameters; rank the workflows; the product pipeline goes to Future Work.

- **Layout** (measured on `sample-thesis-ugrad.pdf`, checked by converting the .docx to PDF with LibreOffice):
  two-sided with mirrored margins (binding side 40 mm, outer 25 mm; the Word template's 29.6 / 22.9 mm come
  from a PDF conversion and break the "no less than 25 mm" rule, so the class values are used); text block
  40.9 mm from the top to 35 mm from the bottom; running header on every page except the title page (odd:
  author left, title italic right; even: mirrored); centred page number 20 mm from the bottom, roman in the
  front matter (title page = i, not printed), main matter starts on an odd page at 1; chapter opening set
  down the page ("Chapter N" baseline 79 mm, title baseline 106 mm, text from 128 mm; unnumbered chapters:
  title baseline 76.5 mm); sections 14.5 pt, subsections 12 pt; 1.5 line spacing in the main matter, single
  spacing in the front matter, references and appendices; abbreviations as a description list; contents
  with bold chapter lines and dot leaders for sections.
- **Captions** are numbered per chapter (`Figure 4.1: …`, `Table 5.2: …`, appendices `Table A.1`): chapter
  prefix as text + `SEQ` field, restarted by the first caption of each chapter (`\r 1`). The review's
  captions and in-text references were renumbered (`dl.renumber_caption`, fixes in `build_report.py`).
- **Block diagrams** (`build/flow_diagrams.py`, no data needed, called by `make_figures.py`):
  `fig_flow_dataset.png` (Fig. 4.1), `fig_flow_benchmark.png` (Fig. 4.2), `fig_flow_workflows.png` (Fig. 4.7,
  the number is printed inside Fig. 4.2 and asserted in `content.py`), `fig_flow_tool.png` (Fig. 7.1, future
  work). `fig_workflow.png` (old 8-box overview) is no longer used.
- **Workflow settings** (Table 4.3, read from the Roboflow workflow definitions on 2026-11-16; the benchmark
  passes no parameters, so these defaults are what ran): SAM 3 / SAM 3 + OBB confidence 0.40, NMS IoU 0.30,
  prompt "solar panel"; the four Universe detectors confidence 0.30; YOLO-World v2-L confidence 0.05, class
  "solar panel"; Florence-2 large, phrase grounding "solar panel", no threshold; SAM 2 Hiera-small, one mask
  per box. Nothing was tuned → limitation (6.5) and future work (7.2).
- **Overall ranking** (Table 5.8 in v3, Table 5.10 since section 5.5 was added; computed in `content.py` from `step2_per_group.csv`): share of the 60
  direction groups whose minimum-area-rectangle long axis is within 10° after 90° matching (ties by pixel
  IoU): Aerial-YOLOv8s + SAM 2 59/60, SAM 3 and SAM 3 + OBB 52/60, PV-array YOLO26 43/60, Extraction YOLO26
  42/60, Solar-detector 41/60, Florence-2 12/60, YOLO-World 0/60. Unmatched: at most 32/60. The ranking
  criterion was proposed by Claude and still needs the user's OK.
- Open points: yellow citation placeholders; abstract and
  body still Chinese; Nearmap imagery in three figures; rendering checked in LibreOffice only (it does not
  draw the Word equations of chapter 2, Word does). The fixed-z21 tiled benchmark has since been run (section 5.5).
