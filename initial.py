from __future__ import annotations
import base64
import hashlib
import json
import os
import re
import numpy
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from math import atan2, degrees
from pathlib import Path
from typing import Any

try:
    from inference_sdk import InferenceConfiguration, InferenceHTTPClient
except ModuleNotFoundError as e:
    raise SystemExit("Missing dependency: pip install inference-sdk") from e


# Default imagery provider. API keys must be supplied through environment variables.
DEFAULT_MAP_PROVIDER = "nearmap"


@dataclass(frozen=True)
class MapRequest:
    lat: float
    lon: float
    zoom: int
    width: int
    height: int
    url: str | None = None
    provider: str | None = None
    date: str | None = None


def _decode_base64_image(b64: str) -> tuple[bytes, str] | None:
    try:
        raw = base64.b64decode(b64, validate=False)
    except Exception:
        return None

    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return raw, ".png"
    if raw.startswith(b"\xff\xd8\xff"):
        return raw, ".jpg"
    return raw, ".bin"


def _save_images_from_payload(payload: Any, output_dir: Path) -> list[Path]:
    saved: list[Path] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "visualization" and isinstance(v, str) and len(v) > 100:
                    decoded = _decode_base64_image(v)
                    if decoded is None:
                        continue
                    blob, ext = decoded
                    out_path = output_dir / f"visualization_{len(saved)}{ext}"
                    out_path.write_bytes(blob)
                    saved.append(out_path)
                    continue
                walk(v)
            return
        if isinstance(node, list):
            for item in node:
                walk(item)
            return

    walk(payload)
    return saved


def _find_prediction_lists(payload: Any) -> list[list[dict[str, Any]]]:
    found: list[list[dict[str, Any]]] = []

    def looks_like_prediction(d: dict[str, Any]) -> bool:
        return (
            isinstance(d.get("x"), (int, float))
            and isinstance(d.get("y"), (int, float))
            and isinstance(d.get("width"), (int, float))
            and isinstance(d.get("height"), (int, float))
        )

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "predictions" and isinstance(v, list) and v and isinstance(v[0], dict):
                    if any(looks_like_prediction(p) for p in v if isinstance(p, dict)):
                        found.append([p for p in v if isinstance(p, dict)])
                walk(v)
            return
        if isinstance(node, list):
            for item in node:
                walk(item)
            return

    walk(payload)
    return found


def _render_boxes(image_path: Path, predictions: list[dict[str, Any]], output_path: Path) -> Path:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for p in predictions:
        x = float(p.get("x", 0.0))
        y = float(p.get("y", 0.0))
        w = float(p.get("width", 0.0))
        h = float(p.get("height", 0.0))

        left = x - (w / 2.0)
        top = y - (h / 2.0)
        right = x + (w / 2.0)
        bottom = y + (h / 2.0)

        label = str(p.get("class") or p.get("label") or "object")
        conf = p.get("confidence")
        if isinstance(conf, (int, float)):
            label = f"{label} {conf:.2f}"

        draw.rectangle([left, top, right, bottom], outline=(255, 0, 0), width=3)
        if font is not None:
            draw.text((left + 4, top + 4), label, fill=(255, 255, 255), font=font)
        else:
            draw.text((left + 4, top + 4), label, fill=(255, 255, 255))

    img.save(output_path)
    return output_path


def _decode_coco_rle_counts(counts: Any) -> list[int]:
    if not isinstance(counts, (str, bytes)):
        try:
            iter(counts)
        except TypeError as exc:
            raise ValueError(f"Invalid RLE counts type: {type(counts).__name__}") from exc
        parsed: list[int] = []
        for value in counts:
            try:
                parsed.append(int(value))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid RLE count entry: {value!r}") from exc
        return parsed

    if isinstance(counts, bytes):
        counts = counts.decode("utf-8", errors="strict")

    parsed: list[int] = []
    i = 0
    length = len(counts)
    while i < length:
        x = 0
        k = 0
        more = True
        while more:
            c = ord(counts[i]) - 48
            i += 1
            x |= (c & 0x1F) << (5 * k)
            more = (c & 0x20) != 0
            k += 1
            if not more and (c & 0x10) != 0:
                x |= -1 << (5 * k)
        if len(parsed) > 2:
            x += parsed[-2]
        parsed.append(int(x))
    return parsed


def _decode_rle_mask(rle_mask: dict[str, Any]) -> "numpy.ndarray":

    import numpy as np

    size = rle_mask.get("size")
    counts = rle_mask.get("counts")
    if counts is None or size is None:
        raise ValueError("Invalid rle_mask format")
    try:
        height, width = size
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid rle_mask format") from exc
    if not isinstance(height, (int, float)) or not isinstance(width, (int, float)):
        raise ValueError("Invalid rle_mask format")
    height = int(height)
    width = int(width)

    runs = _decode_coco_rle_counts(counts)
    total = height * width
    flat = np.zeros(total, dtype=np.uint8)
    idx = 0
    for run_i, run_len in enumerate(runs):
        run_len_int = int(run_len)
        if run_len_int < 0:
            raise ValueError("Invalid RLE run length")
        if run_i % 2 == 1:
            end = idx + run_len_int
            if end > total:
                end = total
            flat[idx:end] = 1
        idx += run_len_int
        if idx >= total:
            break

    return flat.reshape((height, width), order="F").astype(bool)


def _resize_mask_to_image(mask: "numpy.ndarray", image_size: tuple[int, int]) -> "numpy.ndarray":
    import numpy as np
    from PIL import Image

    img_w, img_h = image_size
    mask_h, mask_w = int(mask.shape[0]), int(mask.shape[1])
    if (mask_w, mask_h) == (img_w, img_h):
        return mask

    pil_mask = Image.fromarray((mask.astype(np.uint8) * 255))
    pil_mask = pil_mask.resize((img_w, img_h), resample=Image.Resampling.NEAREST)
    return (np.asarray(pil_mask) > 0).astype(bool)


def _principal_axis_angle(mask: "numpy.ndarray") -> float | None:
    import numpy as np

    ys, xs = np.nonzero(mask)
    n = int(xs.size)
    if n < 20:
        return None

    max_points = 20000
    if n > max_points:
        step = max(1, n // max_points)
        xs = xs[::step]
        ys = ys[::step]

    x = xs.astype(float)
    y = ys.astype(float)
    mx = float(x.mean())
    my = float(y.mean())
    dx = x - mx
    dy = y - my
    sxx = float((dx * dx).mean())
    syy = float((dy * dy).mean())
    sxy = float((dx * dy).mean())
    if sxx == 0.0 and syy == 0.0:
        return None
    return 0.5 * atan2(2.0 * sxy, (sxx - syy))


def _angular_distance_deg(a: float, b: float) -> float:
    d = (a - b) % 360.0
    if d > 180.0:
        d = 360.0 - d
    return abs(d)


def _mask_azimuth(mask: "numpy.ndarray", latitude: float | None) -> float | None:
    axis = _principal_axis_angle(mask)
    if axis is None:
        return None

    bearing = (90.0 + degrees(axis)) % 360.0
    candidates = [bearing, (bearing + 180.0) % 360.0]
    if latitude is None:
        return candidates[0]
    target = 180.0 if latitude >= 0.0 else 0.0
    d0 = _angular_distance_deg(candidates[0], target)
    d1 = _angular_distance_deg(candidates[1], target)
    return candidates[0] if d0 <= d1 else candidates[1]


def _extract_rle_predictions(payload: Any) -> list[dict[str, Any]]:
    best: list[dict[str, Any]] = []

    def walk(node: Any) -> None:
        nonlocal best
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "predictions" and isinstance(v, list) and v and isinstance(v[0], dict):
                    if any(isinstance(p.get("rle_mask"), dict) for p in v if isinstance(p, dict)):
                        if len(v) > len(best):
                            best = [p for p in v if isinstance(p, dict)]
                walk(v)
            return
        if isinstance(node, list):
            for item in node:
                walk(item)
            return

    walk(payload)
    return best


def _render_masks_and_azimuths(
    image_path: Path,
    predictions: list[dict[str, Any]],
    output_dir: Path,
    latitude: float | None,
) -> dict[str, Any]:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    img = Image.open(image_path).convert("RGB")
    img_w, img_h = img.size
    base = np.asarray(img).astype(np.uint8)

    masks: list[np.ndarray] = []
    azimuths: list[float] = []
    per_item: list[dict[str, Any]] = []
    for p in predictions:
        rle = p.get("rle_mask")
        if not isinstance(rle, dict):
            continue
        try:
            mask = _decode_rle_mask(rle)
        except Exception:
            continue
        mask = _resize_mask_to_image(mask, (img_w, img_h))
        masks.append(mask)
        az = _mask_azimuth(mask, latitude)
        if az is not None:
            azimuths.append(float(az))
        per_item.append(
            {
                "class": p.get("class"),
                "confidence": p.get("confidence"),
                "x": p.get("x"),
                "y": p.get("y"),
                "width": p.get("width"),
                "height": p.get("height"),
                "azimuth_deg": None if az is None else float(az),
            }
        )

    if not masks:
        raise ValueError("No rle_mask found to render")

    count_map = np.zeros((img_h, img_w), dtype=np.uint16)
    for m in masks:
        count_map += m.astype(np.uint16)

    overlay = np.zeros((img_h, img_w, 4), dtype=np.uint8)
    single = count_map == 1
    overlap = count_map >= 2

    overlay[single, 0] = 0
    overlay[single, 1] = 255
    overlay[single, 2] = 0
    overlay[single, 3] = 90

    overlay[overlap, 0] = 255
    overlay[overlap, 1] = 0
    overlay[overlap, 2] = 0
    overlay[overlap, 3] = 170

    out_rgba = base.astype(np.float32)
    alpha = (overlay[:, :, 3:4].astype(np.float32) / 255.0)
    out_rgb = (1.0 - alpha) * out_rgba + alpha * overlay[:, :, :3].astype(np.float32)
    out_rgb = np.clip(out_rgb, 0, 255).astype(np.uint8)
    out_img = Image.fromarray(out_rgb)

    draw = ImageDraw.Draw(out_img)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for item in per_item:
        x = item.get("x")
        y = item.get("y")
        w = item.get("width")
        h = item.get("height")
        if not all(isinstance(v, (int, float)) for v in [x, y, w, h]):
            continue
        left = float(x) - (float(w) / 2.0)
        top = float(y) - (float(h) / 2.0)
        right = float(x) + (float(w) / 2.0)
        bottom = float(y) + (float(h) / 2.0)
        draw.rectangle([left, top, right, bottom], outline=(0, 255, 255), width=2)

        label = str(item.get("class") or "solar panel")
        conf = item.get("confidence")
        az = item.get("azimuth_deg")
        parts: list[str] = [label]
        if isinstance(conf, (int, float)):
            parts.append(f"{float(conf):.2f}")
        if isinstance(az, (int, float)):
            parts.append(f"az={float(az):.1f}")
        text = " ".join(parts)
        if font is not None:
            draw.text((left + 3, top + 3), text, fill=(255, 255, 255), font=font)
        else:
            draw.text((left + 3, top + 3), text, fill=(255, 255, 255))

    mask_overlay_path = output_dir / "mask_overlay.png"
    out_img.save(mask_overlay_path)

    unique: list[float] = []
    tolerance = 5.0
    for az in sorted(azimuths):
        if all(_angular_distance_deg(az, existing) > tolerance for existing in unique):
            unique.append(az)

    summary = {
        "mask_overlay": str(mask_overlay_path),
        "count": int(len(masks)),
        "latitude": latitude,
        "hemisphere": "north" if (latitude is None or latitude >= 0.0) else "south",
        "unique_azimuth_deg": [round(a, 2) for a in unique],
        "detections": per_item,
    }
    (output_dir / "azimuths.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _parse_value(text: str) -> Any:
    try:
        return json.loads(text)
    except Exception:
        return text


def _parse_kv_pairs(pairs: list[str]) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"Invalid --param value (expected key=value): {pair}")
        k, v = pair.split("=", 1)
        k = k.strip()
        if not k:
            raise SystemExit(f"Invalid --param key: {pair}")
        parsed[k] = _parse_value(v.strip())
    return parsed


def _build_map_url(req: MapRequest, api_key: str | None = None) -> str:
    if req.url:
        return req.url

    provider = (req.provider or os.environ.get("MAP_PROVIDER") or DEFAULT_MAP_PROVIDER).strip().lower()

    template = os.environ.get("MAP_STATIC_URL_TEMPLATE")
    api_key = api_key or (
        os.environ.get("MAP_API_KEY")
        or os.environ.get("NEARMAP_API_KEY")
        or os.environ.get("AMAP_KEY")
        or os.environ.get("BAIDU_AK")
    )

    if not template and provider == "nearmap":
        if not api_key:
            raise SystemExit("Missing NEARMAP_API_KEY (or MAP_API_KEY) for Nearmap imagery")
        host = os.environ.get("NEARMAP_HOST") or "au0.nearmap.com"
        scheme = os.environ.get("NEARMAP_SCHEME") or "https"
        base = f"{scheme}://{host}/staticmap"
        query = {
            "center": f"{req.lat},{req.lon}",
            "size": f"{req.width}x{req.height}",
            "zoom": str(req.zoom),
            "httpauth": "false",
            "apikey": api_key or "",
        }
        if req.date:
            query["date"] = req.date
        return f"{base}?{urllib.parse.urlencode(query)}"

    if not template:
        template = (
            "https://restapi.amap.com/v3/staticmap"
            "?location={lon},{lat}"
            "&zoom={zoom}"
            "&size={width}*{height}"
            "&markers=mid,,A:{lon},{lat}"
            "&key={key}"
        )
    if "{key}" in template and not api_key:
        raise SystemExit("Missing MAP_API_KEY (or AMAP_KEY / BAIDU_AK) for static map request")

    return template.format(
        lat=req.lat,
        lon=req.lon,
        zoom=req.zoom,
        width=req.width,
        height=req.height,
        key=urllib.parse.quote(str(api_key or ""), safe=""),
    )


def _download_to(url: str, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=30) as resp:
            output_path.write_bytes(resp.read())
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        safe_url = re.sub(r"(apikey=)[^&]+", r"\1***", url)
        raise SystemExit(
            f"Map download failed: HTTP {e.code} {e.reason}\n"
            f"URL: {safe_url}\n"
            f"Server said: {body}\n"
            "Tip: a 400 usually means no Nearmap imagery at this zoom/location. "
            "Try a lower --zoom (e.g. 19 or 20) or verify the coordinate."
        ) from e
    return output_path


def _load_parameters_from_env_and_args(params_json: str | None, params: list[str]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    env_json = os.environ.get("WORKFLOW_PARAMETERS_JSON")
    for blob_name, blob in [("WORKFLOW_PARAMETERS_JSON", env_json), ("--params-json", params_json)]:
        if not blob:
            continue
        try:
            loaded = json.loads(blob)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid JSON for {blob_name}: {exc.msg}") from exc
        if not isinstance(loaded, dict):
            raise SystemExit(f"{blob_name} must contain a JSON object")
        merged.update(loaded)
    merged.update(_parse_kv_pairs(params))
    return merged


def _sanitize_path_part(text: str) -> str:
    safe = "".join(c if (c.isalnum() or c in "._-") else "_" for c in str(text))
    return safe.strip("_") or "run"


def _build_run_dir(base: Path, args: Any, parameters: dict[str, Any]) -> Path:
    """output/<coordinate>/<parameters>/ — one subfolder per parameter combo."""
    if args.lat is not None and args.lon is not None:
        coord = f"{args.lat}_{args.lon}"
    elif args.image:
        coord = f"image_{Path(args.image).stem}"
    elif args.map_url:
        coord = "map_url"
    else:
        coord = "default"

    if args.image:
        parts = ["image"]
    else:
        parts = [f"zoom{args.zoom}", f"{args.width}x{args.height}"]
        if args.map_provider:
            parts.append(_sanitize_path_part(args.map_provider))
        if args.date:
            parts.append(_sanitize_path_part(args.date))

    if getattr(args, "confidence", None) is not None:
        parts.append(f"conf{args.confidence}")
    if getattr(args, "iou", None) is not None:
        parts.append(f"iou{args.iou}")
    if getattr(args, "max_detections", None) is not None:
        parts.append(f"max{args.max_detections}")

    if parameters:
        digest = hashlib.sha1(
            json.dumps(parameters, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:8]
        parts.append(f"p{digest}")

    run_dir = base / _sanitize_path_part(coord) / _sanitize_path_part("_".join(parts))
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--lat", type=float, default=None)
    parser.add_argument("--lon", type=float, default=None)
    parser.add_argument("--zoom", type=int, default=21)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--map-url", type=str, default=None)
    parser.add_argument("--map-provider", type=str, default=None)
    parser.add_argument("--date", type=str, default=None)
    parser.add_argument("--confidence", type=float, default=None,
                        help="Detection confidence threshold, 0..1 (workflow default 0.4)")
    parser.add_argument("--iou", type=float, default=None,
                        help="NMS IoU threshold, 0..1 (workflow default 0.3)")
    parser.add_argument("--max-detections", type=int, default=None,
                        help="Max detections (workflow default 1000)")
    parser.add_argument("--params-json", type=str, default=None)
    parser.add_argument("--param", action="append", default=[])
    args = parser.parse_args()

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit("Missing ROBOFLOW_API_KEY environment variable")
    client = InferenceHTTPClient(
        api_url=os.environ.get("ROBOFLOW_API_URL") or "https://serverless.roboflow.com",
        api_key=api_key,
    )
    client.configure(InferenceConfiguration(visualize_predictions=True, visualize_labels=True))

    parameters = _load_parameters_from_env_and_args(args.params_json, args.param)

    base_output_dir = Path(__file__).with_name("output")
    output_dir = _build_run_dir(base_output_dir, args, parameters)

    # Wire CLI thresholds to the workflow's exposed WorkflowParameters
    # (the SAM3 step reads $inputs.confidence / $inputs.iou_threshold).
    if args.confidence is not None:
        parameters["confidence"] = float(args.confidence)
    if args.iou is not None:
        parameters["iou_threshold"] = float(args.iou)
    if args.max_detections is not None:
        parameters["max_detections"] = int(args.max_detections)

    image_path: Path
    if args.image:
        image_path = Path(args.image)
        if not image_path.is_absolute():
            image_path = (Path.cwd() / image_path).resolve()
        if not image_path.exists():
            raise SystemExit(f"Image not found: {image_path}")
    elif args.map_url:
        image_path = _download_to(args.map_url, output_dir / "map_input.png")
    elif args.lat is not None or args.lon is not None:
        if args.lat is None or args.lon is None:
            raise SystemExit("Both --lat and --lon are required when using map input")
        map_req = MapRequest(
            lat=float(args.lat),
            lon=float(args.lon),
            zoom=int(args.zoom),
            width=int(args.width),
            height=int(args.height),
            url=None,
            provider=args.map_provider,
            date=args.date,
        )
        map_url = _build_map_url(map_req)
        image_path = _download_to(map_url, output_dir / "map_input.png")
    else:
        image_path = Path(__file__).with_name("tyree.png")
        if not image_path.exists():
            raise SystemExit(f"Image not found: {image_path}")

    print(f"Output directory: {output_dir}")

    try:
        result = client.run_workflow(
            workspace_name="manuel-guan-s-workspace",
            workflow_id="find-solar-panels",
            images={"image": str(image_path)},
            parameters=parameters or None,
            use_cache=True,
        )
    except Exception as e:
        raise SystemExit(f"Workflow request failed: {e}") from e

    (output_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    saved = _save_images_from_payload(result, output_dir)
    if saved:
        print(f"Saved {len(saved)} image(s) to: {output_dir}")
    rle_predictions = _extract_rle_predictions(result)
    if rle_predictions:
        summary = _render_masks_and_azimuths(
            image_path=image_path,
            predictions=rle_predictions,
            output_dir=output_dir,
            latitude=float(args.lat) if args.lat is not None else None,
        )
        print(json.dumps(summary, indent=2))
        return

    prediction_lists = _find_prediction_lists(result)
    if prediction_lists:
        overlay_path = output_dir / "overlay.png"
        _render_boxes(image_path=image_path, predictions=prediction_lists[0], output_path=overlay_path)
        print(f"Saved overlay to: {overlay_path}")
        return

    raise SystemExit(f"No image visualization found in response. Raw output saved to: {output_dir / 'result.json'}")


if __name__ == "__main__":
    main()
