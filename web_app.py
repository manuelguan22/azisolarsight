from __future__ import annotations

import json
import math
import os
import re
import uuid
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge

ROOT = Path(__file__).parent
RUNS_DIR = ROOT / "output" / "web_runs"
EXAMPLE_DIR = ROOT / "output" / "-33.917297_151.233465" / "zoom21_1024x1024_conf0.7"
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 24 * 1024 * 1024


def circular_error_deg(angle: float, reference: float) -> float:
    return abs((angle - reference + 180.0) % 360.0 - 180.0)


def cluster_detections(
    detections: list[dict[str, Any]], tolerance_deg: float = 12.0
) -> list[dict[str, Any]]:
    indexed = [
        (index, float(item["azimuth_deg"]) % 360.0)
        for index, item in enumerate(detections)
        if isinstance(item.get("azimuth_deg"), (int, float))
    ]
    if not indexed:
        return []

    indexed.sort(key=lambda item: item[1])
    clusters: list[list[tuple[int, float]]] = [[indexed[0]]]
    for item in indexed[1:]:
        if item[1] - clusters[-1][-1][1] <= tolerance_deg:
            clusters[-1].append(item)
        else:
            clusters.append([item])

    if len(clusters) > 1:
        wrap_gap = clusters[0][0][1] + 360.0 - clusters[-1][-1][1]
        if wrap_gap <= tolerance_deg:
            clusters[0] = clusters[-1] + clusters[0]
            clusters.pop()

    summaries: list[dict[str, Any]] = []
    for cluster in clusters:
        sin_mean = sum(math.sin(math.radians(angle)) for _, angle in cluster) / len(cluster)
        cos_mean = sum(math.cos(math.radians(angle)) for _, angle in cluster) / len(cluster)
        center = math.degrees(math.atan2(sin_mean, cos_mean)) % 360.0
        confidences = [
            float(detections[index]["confidence"])
            for index, _ in cluster
            if isinstance(detections[index].get("confidence"), (int, float))
        ]
        summaries.append(
            {
                "azimuth_deg": center,
                "count": len(cluster),
                "panel_indices": [index for index, _ in cluster],
                "mean_confidence": sum(confidences) / len(confidences) if confidences else None,
            }
        )

    summaries.sort(key=lambda group: group["azimuth_deg"])
    for group_id, group in enumerate(summaries, start=1):
        group["id"] = group_id
        for index in group["panel_indices"]:
            detections[index]["orientation_id"] = group_id
    return summaries


def estimate_energy(
    groups: list[dict[str, Any]],
    module_kw: float,
    specific_yield: float,
    max_azimuth_loss: float,
    optimum_azimuth: float,
) -> list[dict[str, Any]]:
    estimates = []
    for group in groups:
        delta = circular_error_deg(group["azimuth_deg"], optimum_azimuth)
        loss = max_azimuth_loss * (1.0 - math.cos(math.radians(delta))) / 2.0
        capacity_kwp = group["count"] * module_kw
        estimates.append(
            {
                "id": group["id"],
                "capacity_kwp": capacity_kwp,
                "annual_kwh": capacity_kwp * specific_yield * (1.0 - loss),
                "azimuth_factor": 1.0 - loss,
            }
        )
    return estimates


def _number(name: str, default: float | None = None) -> float | None:
    value = request.form.get(name, "").strip()
    if not value:
        return default
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def _bounded(name: str, default: float, lower: float, upper: float) -> float:
    value = _number(name, default)
    if value is None or not lower <= value <= upper:
        raise ValueError(f"{name} must be between {lower:g} and {upper:g}")
    return value


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/runs/<run_id>/<path:filename>")
def run_asset(run_id: str, filename: str):
    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        return "Not found", 404
    return send_from_directory(RUNS_DIR / run_id, filename)


@app.get("/example/<path:filename>")
def example_asset(filename: str):
    if filename not in {"map_input.png", "mask_overlay.png", "azimuths.json"}:
        return "Not found", 404
    return send_from_directory(EXAMPLE_DIR, filename)


@app.get("/api/demo")
def demo_report():
    source = EXAMPLE_DIR / "azimuths.json"
    if not source.exists():
        return jsonify(error="No saved example run is available."), 404
    summary = json.loads(source.read_text(encoding="utf-8"))
    detections = summary.get("detections", [])
    reference = 0.0
    for detection in detections:
        azimuth = detection.get("azimuth_deg")
        detection["error_deg"] = (
            circular_error_deg(float(azimuth), reference)
            if isinstance(azimuth, (int, float))
            else None
        )
    groups = cluster_detections(detections)
    errors = [item["error_deg"] for item in detections if item.get("error_deg") is not None]
    return jsonify(
        run_id="example",
        input_url="/example/map_input.png",
        overlay_url="/example/mask_overlay.png",
        raw_url="/example/azimuths.json",
        detections=detections,
        groups=groups,
        mae_deg=sum(errors) / len(errors) if errors else None,
        reference_azimuth=reference,
        latitude=summary.get("latitude"),
        warning="Saved local example · no live model request was made.",
    )


@app.errorhandler(RequestEntityTooLarge)
def too_large(_error):
    return jsonify(error="Image is too large (maximum 24 MB)."), 413


@app.post("/api/analyze")
def analyze():
    try:
        return _analyze_request()
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except (ImportError, SystemExit):
        return jsonify(error="Detection dependencies could not load. Install requirements in a compatible Python environment."), 503


def _analyze_request():
    from PIL import Image, UnidentifiedImageError

    roboflow_key = os.environ.get("ROBOFLOW_API_KEY", "")
    if not roboflow_key:
        raise ValueError("ROBOFLOW_API_KEY is not configured on the server.")

    import initial

    source = request.form.get("source", "upload")
    latitude = _number("latitude")
    if latitude is not None and not -90 <= latitude <= 90:
        raise ValueError("Latitude must be between -90 and 90.")
    reference = _number("reference_azimuth")
    if reference is not None and not 0 <= reference <= 360:
        raise ValueError("Reference azimuth must be between 0 and 360.")
    tolerance = _bounded("orientation_tolerance", 12.0, 2.0, 45.0)
    confidence = _bounded("confidence", 0.5, 0.0, 1.0)
    iou = _bounded("iou", 0.3, 0.0, 1.0)
    max_detections = int(_bounded("max_detections", 1000, 1, 5000))

    run_id = uuid.uuid4().hex
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    if source == "upload":
        uploaded = request.files.get("image")
        if uploaded is None or not uploaded.filename:
            raise ValueError("Choose an image to analyze.")
        content = uploaded.read()
        try:
            with Image.open(__import__("io").BytesIO(content)) as image:
                image_format = image.format
                image.verify()
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("The uploaded file is not a supported image.") from exc
        extensions = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
        extension = extensions.get(image_format or "")
        if extension is None:
            raise ValueError("Use a PNG, JPEG, or WebP image.")
        image_path = run_dir / f"source{extension}"
        image_path.write_bytes(content)
    elif source == "map":
        latitude = _number("latitude")
        longitude = _number("longitude")
        if latitude is None or longitude is None:
            raise ValueError("Enter both latitude and longitude for map imagery.")
        if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
            raise ValueError("Coordinates are outside their valid range.")
        zoom = int(_bounded("zoom", 20, 1, 23))
        width = int(_bounded("width", 1024, 256, 2048))
        height = int(_bounded("height", 1024, 256, 2048))
        provider = request.form.get("map_provider", "nearmap").strip().lower()
        map_key = next(
            (
                os.environ[name]
                for name in ("MAP_API_KEY", "NEARMAP_API_KEY", "AMAP_KEY", "BAIDU_AK")
                if os.environ.get(name)
            ),
            None,
        )
        if not map_key:
            raise ValueError("No map API key is configured on the server.")
        map_request = initial.MapRequest(
            lat=latitude,
            lon=longitude,
            zoom=zoom,
            width=width,
            height=height,
            provider=provider,
            date=request.form.get("date", "").strip() or None,
        )
        try:
            map_url = initial._build_map_url(map_request, api_key=map_key)
            image_path = initial._download_to(map_url, run_dir / "source.png")
        except (SystemExit, Exception) as exc:
            raise ValueError(
                f"Map imagery request failed ({type(exc).__name__}). Verify the map key, provider and coverage."
            ) from exc
    else:
        raise ValueError("Unknown image source.")

    client = initial.InferenceHTTPClient(
        api_url=os.environ.get("ROBOFLOW_API_URL") or "https://serverless.roboflow.com",
        api_key=roboflow_key,
    )
    client.configure(
        initial.InferenceConfiguration(visualize_predictions=True, visualize_labels=True)
    )
    try:
        result = client.run_workflow(
            workspace_name="manuel-guan-s-workspace",
            workflow_id="find-solar-panels",
            images={"image": str(image_path)},
            parameters={
                "confidence": confidence,
                "iou_threshold": iou,
                "max_detections": max_detections,
            },
            use_cache=True,
        )
    except Exception as exc:
        return jsonify(error=f"Roboflow request failed ({type(exc).__name__}). Check the API key and workflow access."), 502

    (run_dir / "result.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    initial._save_images_from_payload(result, run_dir)
    predictions = initial._extract_rle_predictions(result)
    if predictions:
        summary = initial._render_masks_and_azimuths(
            image_path=image_path,
            predictions=predictions,
            output_dir=run_dir,
            latitude=latitude,
        )
        detections = summary["detections"]
        overlay_name = "mask_overlay.png"
        warning = None
    else:
        prediction_lists = initial._find_prediction_lists(result)
        if not prediction_lists:
            return jsonify(error="The workflow returned no panel predictions. Raw response was saved."), 422
        detections = [
            {
                "class": item.get("class"),
                "confidence": item.get("confidence"),
                "x": item.get("x"),
                "y": item.get("y"),
                "width": item.get("width"),
                "height": item.get("height"),
                "azimuth_deg": None,
            }
            for item in prediction_lists[0]
        ]
        initial._render_boxes(image_path, prediction_lists[0], run_dir / "overlay.png")
        overlay_name = "overlay.png"
        warning = "The workflow returned boxes but no segmentation masks; azimuths are unavailable."

    if reference is not None:
        for detection in detections:
            azimuth = detection.get("azimuth_deg")
            detection["error_deg"] = (
                circular_error_deg(float(azimuth), reference)
                if isinstance(azimuth, (int, float))
                else None
            )
    groups = cluster_detections(detections, tolerance)
    errors = [
        item["error_deg"]
        for item in detections
        if isinstance(item.get("error_deg"), (int, float))
    ]
    (run_dir / "azimuths.json").write_text(
        json.dumps(
            {
                "count": len(detections),
                "latitude": latitude,
                "reference_azimuth_deg": reference,
                "mae_deg": sum(errors) / len(errors) if errors else None,
                "detections": detections,
                "orientation_groups": groups,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return jsonify(
        run_id=run_id,
        input_url=f"/runs/{run_id}/{image_path.name}",
        overlay_url=f"/runs/{run_id}/{overlay_name}",
        raw_url=f"/runs/{run_id}/azimuths.json",
        detections=detections,
        groups=groups,
        mae_deg=sum(errors) / len(errors) if errors else None,
        reference_azimuth=reference,
        latitude=latitude,
        warning=warning,
    )


if __name__ == "__main__":
    from waitress import serve

    serve(app, host="127.0.0.1", port=int(os.environ.get("PORT", "5000")))