"""Per-array azimuth truth for commercial stations (ridge rule) + missing-array outlines.

Opens http://127.0.0.1:5002. For each commercial station the yellow scan outline is split into
arrays (connected components). You
  1. group the arrays by facing direction (A, B, C ...; most stations need only A),
  2. measure each group's azimuth with the ridge rule: click two points along the LEVEL edge
     (parallel to the ridge / eave / rack row), then click the LOW side the panels face,
  3. add arrays the yellow outline missed (draw a polygon, or adopt a dashed-cyan proposal from the
     best detection model), and mark outlines that are not PV.
Saved to data/truth_arrays.json (+ data/truth_arrays.csv). truth.csv (one azimuth per station) is
left unchanged; the previous station azimuth and automatic re-check hints are shown in the header.

Run:  python annotate_commercial.py                 # all commercial stations
      python annotate_commercial.py --flagged       # only stations with re-check hints
      python annotate_commercial.py --proposals sam3   # proposal layer from another cached workflow
  4. if many panels are missed: Rescan (R) = drag a box, SAM3 reruns on that region only (cropped and
     magnified up to 3x, confidence 0.15 by default, needs ROBOFLOW_API_KEY in the terminal that
     starts the page); lime dashed blocks are proposals, adopted only by clicking (or "Adopt all").
     Results are cached per box in output/annotate_rescan/<site>.json.
  5. tick "image seam" if the orthomosaic shows a stitching seam on the station (limitation count).
Keys: A assign · M measure · D draw · R rescan · 1–6 active group · G new group · P proposals · H sheet-line hint
      Enter finish polygon · Esc cancel · Backspace undo point · ←/→ prev/next · S save reviewed
Mouse (assign mode): click = put array in active group · shift-click = toggle not-PV ·
      drag a box = assign every array whose centre is inside · right-click a drawn array = delete it
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_from_directory

import array_truth as at

app = Flask(__name__)
CFG = {"flagged": False, "proposals": "u_aerial_sam2",
       "proposal_dir": at.ROOT / "output" / "benchmark_commercial" / "raw"}
META: dict[str, dict] = {}   # site_id -> sites.csv row
CACHE: dict[str, dict] = {}  # site_id -> {components, flags}


def site_info(sid: str) -> dict:
    if sid not in CACHE:
        comps = at.mask_components(sid)
        CACHE[sid] = {"components": comps, "flags": at.site_flags(sid, at.load_station_truth().get(sid), comps)}
    return CACHE[sid]


def proposals(sid: str) -> list[list]:
    """Polygons from the proposal workflow's cached raw output (no API calls)."""
    from benchmark_workflows import WORKFLOWS, _find_preds, cache_file, detector_found_nothing

    key = CFG["proposals"]
    if not key or key not in WORKFLOWS:
        return []
    wf, field = WORKFLOWS[key]
    f = cache_file(CFG["proposal_dir"] / wf, at.SITES / f"{sid}.png")
    if not f.exists():
        return []
    res = json.loads(f.read_text())
    preds = [] if detector_found_nothing(res) else (_find_preds(res, field) or [])
    out = []
    for p in preds:
        pts = [[round(q["x"], 1), round(q["y"], 1)] for q in p.get("points", [])]
        if len(pts) >= 3:
            out.append(pts[::max(1, len(pts) // 120)])  # thin very dense outlines for the browser
    return out


def initial_record(sid: str) -> dict:
    """New station: all outlines in group A, prefilled with the annotator's earlier truth.csv labels
    (azimuth, mount, confidence) to be checked and corrected (user decision 2026-11-15)."""
    comps = site_info(sid)["components"]
    st = at.load_station_truth().get(sid, {})
    mount = st.get("mount", "")
    prev = st.get("true_azimuth_deg") or None
    return {"site_id": sid, "reviewed": False, "notes": "",
            "groups": [{"id": "A", "azimuth": float(prev) if prev else None,
                        "azimuth_source": "truth.csv" if prev else "", "mount": mount, "mount_prefill": mount,
                        "confidence": st.get("confidence") or "high", "ridge": False, "edge_len_px": None}],
            "arrays": [{"id": c["id"], "source": "scan-outline", "points": c["points"], "group": "A",
                        "status": "pv"} for c in comps]}


def site_list() -> list[dict]:
    data = at.load_arrays()
    out = []
    for sid, m in META.items():
        info = site_info(sid)
        if CFG["flagged"] and not info["flags"]["flags"]:
            continue
        rec = data.get(sid, {})
        out.append({"site_id": sid, "zoom": m["zoom"], "n_flags": len(info["flags"]["flags"]),
                    "reviewed": bool(rec.get("reviewed")), "archived": bool(rec.get("archived")),
                    "n_groups": len(rec.get("groups", []))})
    return out


@app.get("/")
def index():
    return PAGE


@app.get("/img/<path:name>")
def img(name):
    if ".." in name:
        abort(404)
    return send_from_directory(at.SITES, name)


@app.get("/api/sites")
def api_sites():
    return jsonify(site_list())


@app.get("/api/site/<sid>")
def api_site(sid):
    if sid not in META:
        abort(404)
    rec = at.load_arrays().get(sid) or initial_record(sid)
    prev_mount = at.load_station_truth().get(sid, {}).get("mount", "")
    for g in rec.get("groups", []):  # records saved before 2026-11-15: show the earlier mount label to check
        if "mount_prefill" not in g:
            g["mount_prefill"] = prev_mount
            g["mount"] = g.get("mount") or prev_mount
    m = META[sid]
    return jsonify({"meta": {k: m.get(k, "") for k in ("site_id", "image", "zoom", "gsd_m", "area_m2",
                                                        "building_tag", "address", "width_px", "height_px")},
                    "record": rec, "flags": site_info(sid)["flags"], "proposals": proposals(sid),
                    "proposal_key": CFG["proposals"], "rescans": load_rescans(sid)})


@app.post("/api/save")
def api_save():
    rec = request.get_json(force=True)
    sid = rec.get("site_id")
    if sid not in META:
        abort(400)
    data = at.load_arrays()
    rec["updated"] = at.now()
    log = {e["id"]: e for e in (data.get(sid, {}).get("rescan_log") or [])}
    for e in load_rescans(sid):  # every region rescan run on this station (kept even after "Clear")
        log[e["id"]] = {k: e.get(k) for k in ("id", "box", "confidence", "magnify", "tiles", "n_raw",
                                               "conf_min", "conf_max", "time")} | {"n_blocks": len(e["polys"])}
    rec["rescan_log"] = list(log.values())
    data[sid] = rec
    at.save_arrays(data, META)
    return jsonify(ok=True)


RESCAN_DIR = at.ROOT / "output" / "annotate_rescan"
# models offered for region rescans (benchmark workflow keys). SAM3 misses some stations completely
# (e.g. site_0026: 0 detections at confidence 0.05) where the Universe detectors + SAM2 find the rows.
RESCAN_MODELS = ("sam3", "u_aerial_sam2", "u_pvarray_sam2")
RESCAN_MAX_AREA_SHARE = 0.5  # detections covering more than this share of the scanned crop = roof, dropped
RESCAN_DUP_OVERLAP = 0.6     # a detection lying >= 60 % inside a higher-scoring one is a duplicate
RESCAN_TILE, RESCAN_OVERLAP, RESCAN_MAX_UP = 1024, 128, 3.0
RESCAN_MIN_CONTEXT = 320  # px: small boxes are scanned with this much roof around them
RESCAN_MIN_CONF = 0.05  # agreed floor (2026-11-15): below this, draw missed panels by hand


def load_rescans(sid: str) -> list[dict]:
    f = RESCAN_DIR / f"{sid}.json"
    return json.loads(f.read_text()) if f.exists() else []


def rescan_region(sid: str, box, confidence: float, model: str = "sam3") -> dict:
    """One detection model on a user-drawn box only: crop, magnify (<= 3x, so panels get more
    pixels), tile if large.

    Returns proposal polygons in site pixels: individual detections, roof-sized masks dropped,
    duplicates removed (highest score kept), clipped to the box. Nothing becomes truth
    automatically: the annotator adopts proposals by clicking them.
    """
    import hashlib
    import os
    import tempfile

    import cv2
    import numpy as np
    from shapely.geometry import Polygon, box as sbox
    from shapely.ops import unary_union

    img = cv2.imread(str(at.SITES / f"{sid}.png"), cv2.IMREAD_COLOR)
    H, W = img.shape[:2]
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, x1 = sorted((max(0, min(W, x0)), max(0, min(W, x1))))
    y0, y1 = sorted((max(0, min(H, y0)), max(0, min(H, y1))))
    if x1 - x0 < 16 or y1 - y0 < 16:
        raise ValueError("box too small")
    # context around the box (>= 24 px, and at least RESCAN_MIN_CONTEXT px wide / high so SAM3 sees
    # the roof around a small box); results are clipped back to the box
    padx = max(24, (RESCAN_MIN_CONTEXT - (x1 - x0)) // 2)
    pady = max(24, (RESCAN_MIN_CONTEXT - (y1 - y0)) // 2)
    px0, py0, px1, py1 = max(0, x0 - padx), max(0, y0 - pady), min(W, x1 + padx), min(H, y1 + pady)
    digest = hashlib.sha1(img[py0:py1, px0:px1].tobytes()).hexdigest()[:10]
    entry_id = f"{x0}_{y0}_{x1}_{y1}_c{confidence:g}_{model}_{digest}"
    entries = load_rescans(sid)
    for e in entries:
        if e["id"] == entry_id:
            return e  # cached: no API call
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise PermissionError("ROBOFLOW_API_KEY is not set in the terminal that started this page")
    from inference_sdk import InferenceHTTPClient

    client = InferenceHTTPClient(api_url=os.environ.get("ROBOFLOW_API_URL", "https://serverless.roboflow.com"),
                                 api_key=key)
    crop = img[py0:py1, px0:px1]
    s = float(min(RESCAN_MAX_UP, max(1.0, RESCAN_TILE / max(crop.shape[:2]))))
    big = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s > 1 else crop
    bh, bw = big.shape[:2]
    step = RESCAN_TILE - RESCAN_OVERLAP
    xs = list(range(0, max(1, bw - RESCAN_OVERLAP), step)) if bw > RESCAN_TILE else [0]
    ys = list(range(0, max(1, bh - RESCAN_OVERLAP), step)) if bh > RESCAN_TILE else [0]
    polys, confs = [], []
    RESCAN_DIR.mkdir(parents=True, exist_ok=True)
    from benchmark_workflows import WORKFLOWS, WORKSPACE, _find_preds, detector_found_nothing

    wf_id, field = WORKFLOWS[model]

    with tempfile.TemporaryDirectory(dir=RESCAN_DIR) as tmpd:
        for ty in ys:
            for tx in xs:
                tile = big[ty:ty + RESCAN_TILE, tx:tx + RESCAN_TILE]
                tp = Path(tmpd) / "tile.png"
                cv2.imwrite(str(tp), tile)
                res = client.run_workflow(workspace_name=WORKSPACE, workflow_id=wf_id,
                                          images={"image": str(tp)}, parameters={"confidence": confidence})
                preds = [] if detector_found_nothing(res) else (_find_preds(res, field) or [])
                for p in preds:
                    pts = [((q["x"] + tx) / s + px0, (q["y"] + ty) / s + py0) for q in p.get("points", [])]
                    if len(pts) >= 3:
                        g = Polygon(pts).buffer(0)
                        if not g.is_empty:
                            polys.append(g)
                            confs.append(float(p.get("confidence", 0)))
    out, block_conf, n_large, n_dup = [], [], 0, 0
    crop_area = float((px1 - px0) * (py1 - py0))
    clip = sbox(x0, y0, x1, y1)
    kept = []
    for i in sorted(range(len(polys)), key=lambda k: -confs[k]):
        g = polys[i]
        if g.area > RESCAN_MAX_AREA_SHARE * crop_area:
            n_large += 1
            continue
        if any(g.intersection(k).area >= RESCAN_DUP_OVERLAP * min(g.area, k.area) for k in kept):
            n_dup += 1
            continue
        kept.append(g)
        g = g.intersection(clip)
        for part in getattr(g, "geoms", [g]):
            if isinstance(part, Polygon) and part.area >= at.MIN_COMPONENT_PX:
                c = np.asarray(part.simplify(1.0).exterior.coords)[:-1]
                out.append([[round(float(x), 1), round(float(y), 1)] for x, y in c])
                block_conf.append(round(confs[i], 3))
    entry = {"id": entry_id, "model": model, "box": [x0, y0, x1, y1], "confidence": confidence,
             "magnify": round(s, 2), "tiles": len(xs) * len(ys), "n_raw": len(polys),
             "n_roof_sized": n_large, "n_duplicates": n_dup,
             "conf_min": round(min(confs), 3) if confs else None,
             "conf_max": round(max(confs), 3) if confs else None, "polys": out, "block_conf": block_conf, "time": at.now()}
    entries.append(entry)
    (RESCAN_DIR / f"{sid}.json").write_text(json.dumps(entries, indent=1))
    return entry


@app.post("/api/rescan")
def api_rescan():
    body = request.get_json(force=True)
    sid = body.get("site_id")
    if sid not in META:
        abort(400)
    try:
        conf = float(body.get("confidence", 0.15))
        if conf < RESCAN_MIN_CONF:
            return jsonify(error=f"confidence below the agreed floor {RESCAN_MIN_CONF}: draw the panels by hand"), 400
        model = body.get("model") or "sam3"
        if model not in RESCAN_MODELS:
            return jsonify(error=f"unknown model {model}"), 400
        return jsonify(rescan_region(sid, body["box"], conf, model))
    except PermissionError as e:
        return jsonify(error=str(e)), 400
    except Exception as e:  # API / network errors are shown in the page
        return jsonify(error=f"{type(e).__name__}: {e}"), 500


@app.post("/api/archive")
def api_archive():
    body = request.get_json(force=True)
    sid = body.get("site_id")
    data = at.load_arrays()
    if sid not in META or sid not in data:
        abort(400)
    try:
        at.set_archived(data, [sid], bool(body.get("archived")), META)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return jsonify(ok=True)


@app.post("/api/clip")
def api_clip():
    """Adopt proposals without overlap: each candidate minus the existing PV arrays (and minus the
    candidates adopted before it); slivers are dropped. Returns the remaining pieces per candidate."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    import numpy as np

    body = request.get_json(force=True)
    valid = lambda pts: Polygon(pts).buffer(0) if len(pts) >= 3 else Polygon()
    taken = unary_union([valid(p) for p in body.get("existing", [])])
    out = []
    for c in body.get("candidates", []):
        g = valid(c)
        if g.is_empty:
            out.append([]); continue
        rest = g.difference(taken.buffer(1.0)) if not taken.is_empty else g
        pieces = []
        for part in getattr(rest, "geoms", [rest]):
            if isinstance(part, Polygon) and part.area >= max(at.MIN_COMPONENT_PX, 0.1 * g.area):
                q = np.asarray(part.simplify(0.7).exterior.coords)[:-1]
                pieces.append([[int(round(x)), int(round(y))] for x, y in q])
                taken = unary_union([taken, part])
        out.append(pieces)
    return jsonify(pieces=out)


@app.post("/api/rescan_clear")
def api_rescan_clear():
    sid = request.get_json(force=True).get("site_id")
    if sid not in META:
        abort(400)
    f = RESCAN_DIR / f"{sid}.json"
    if f.exists():
        f.rename(RESCAN_DIR / f"{sid}.cleared_{at.now().replace(':', '')}.json")  # kept, not deleted
    return jsonify(ok=True)


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Commercial array truth</title>
<style>
:root{--bg:#f6f6f4;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--acc:#1f6feb;--line:#ddd;--warn:#b54708;--warnbg:#fff4e5}
@media (prefers-color-scheme:dark){:root{--bg:#171716;--fg:#ececea;--mut:#9a9a94;--card:#222220;--line:#333;--warn:#f5a524;--warnbg:#3a2a10}}
*{box-sizing:border-box}body{margin:0;font:14px system-ui,sans-serif;background:var(--bg);color:var(--fg)}
header{display:flex;gap:10px;align-items:center;padding:8px 14px;border-bottom:1px solid var(--line);flex-wrap:wrap}
header b{font-size:15px}.grow{flex:1}.mut{color:var(--mut)}
#flags{margin:8px 14px 0;padding:8px 10px;border-radius:6px;background:var(--warnbg);color:var(--warn);font-size:13px;display:none}
main{display:grid;grid-template-columns:1fr 330px;gap:14px;padding:14px}
#wrap{overflow:auto;background:#000;border-radius:8px;max-height:calc(100vh - 130px)}
canvas{display:block}
aside{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;display:flex;flex-direction:column;gap:9px;max-height:calc(100vh - 130px);overflow:auto}
label{display:flex;flex-direction:column;gap:3px;font-size:12px;color:var(--mut)}
select,input,textarea,button{font:inherit;padding:5px 8px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--fg)}
button{cursor:pointer}button.pri{background:var(--acc);color:#fff;border:0}button.on{outline:2px solid var(--acc)}
.row{display:flex;gap:6px;align-items:center}.row>*{flex:1}
.grp{border:1px solid var(--line);border-radius:6px;padding:6px;display:grid;grid-template-columns:auto 1fr 1fr;gap:4px 6px;align-items:center}
.grp.act{outline:2px solid var(--acc)}.sw{width:14px;height:14px;border-radius:3px;display:inline-block}
.az{font-weight:600}.small{font-size:12px}
</style></head><body>
<header><b>Commercial array truth</b><span id="pos" class="mut"></span><span class="grow"></span>
<select id="filter"><option value="open">open (not archived)</option><option value="archived">archived</option><option value="all">all stations</option><option value="todo">not reviewed</option><option value="flag">with hints</option></select>
<label style="flex-direction:row;align-items:center;gap:4px">Zoom <input id="zoom" type="range" min="0.25" max="3" step="0.25" value="1"></label>
<button onclick="go(-1)">&larr;</button><button onclick="go(1)">&rarr;</button></header>
<div id="flags"></div>
<div id="busyBar" style="display:none;margin:8px 14px 0;padding:8px 10px;border-radius:6px;background:#1f6feb;color:#fff;font-weight:600">Rescanning with SAM3 … (usually 5–30 s)</div>
<main><div id="wrap"><canvas id="cv"></canvas></div>
<aside>
<div class="row"><button id="m_assign" onclick="setMode('assign')">Assign (A)</button><button id="m_measure" onclick="setMode('measure')">Measure (M)</button><button id="m_draw" onclick="setMode('draw')">Draw (D)</button><button id="m_rescan" onclick="setMode('rescan')">Rescan (R)</button></div>
<div id="hint" class="mut small"></div>
<div class="row"><b class="small">Direction groups</b><button onclick="addGroup()">+ group (G)</button></div>
<div id="groups" style="display:flex;flex-direction:column;gap:6px"></div>
<label>Measure mode<select id="mmode"><option value="edge">Level edge + low side</option><option value="arrow">Arrow (high &rarr; low)</option></select></label>
<div class="row small"><label style="flex-direction:row;gap:4px;align-items:center"><input type="checkbox" id="showProp" checked> proposals (P)</label><label style="flex-direction:row;gap:4px;align-items:center"><input type="checkbox" id="showSheet"> sheet hint (H)</label></div>
<div class="row small" id="rescanBox"><select id="rmodel" title="model used for Rescan"><option value="sam3">SAM3</option><option value="u_aerial_sam2">u_aerial_sam2</option><option value="u_pvarray_sam2">u_pvarray_sam2</option></select><label style="flex-direction:row;gap:4px;align-items:center">conf <input id="rconf" type="number" min="0.05" max="0.9" step="0.05" value="0.15" style="width:64px"></label></div>
<div class="row small"><button onclick="adoptAllRescan()">Adopt all rescan</button><button onclick="clearRescan()">Clear rescan</button></div>
<div id="stats" class="mut small"></div>
<button onclick="usePrev()" id="usePrevBtn">Use previous azimuth for active group</button>
<div class="row"><button onclick="allNotPv()">All outlines not PV</button><button onclick="allToActive()">All PV &rarr; active group</button></div>
<label style="flex-direction:row;gap:6px;align-items:center"><input type="checkbox" id="seam"> image seam / stitching artefact on this station</label>
<label>Notes<textarea id="notes" rows="2"></textarea></label>
<button id="archBtn" onclick="toggleArchive()">Archive station (final)</button>
<div class="row"><button onclick="save(false)">Save draft</button><button class="pri" onclick="save(true)">Save reviewed &amp; next (S)</button></div>
<div class="mut small">Ridge rule: azimuth = direction the LOW edge faces. Click two points on the LEVEL edge (parallel to ridge / eave / rack row; not always the longest edge), then the low side. On sheet roofs the slope runs along the sheet ribs. Truth is prefilled from your earlier truth.csv labels: check azimuth and mount, change only if wrong. A block running over a ridge is one group ("spans ridge"): its azimuth is the face nearer north (if equal, the larger-area face). Rescan confidence floor 0.05; below it, draw by hand.</div>
</aside></main>
<script>
const COLORS=['#ff3b30','#1f9dff','#34c759','#af52de','#ff9f0a','#00c7be'];
let list=[],idx=0,S=null,img=new Image(),mode='assign',active='A',pts=[],poly=[],drag=null,dirty=false;
const cv=document.getElementById('cv'),cx=cv.getContext('2d'),$=id=>document.getElementById(id);
const brg=(dx,dy)=>((Math.atan2(dx,-dy)*180/Math.PI)+360)%360;
const col=g=>{const i=S.record.groups.findIndex(x=>x.id===g);return i<0?'#999':COLORS[i%COLORS.length];};
function inPoly(p,P){let c=false;for(let i=0,j=P.length-1;i<P.length;j=i++){const a=P[i],b=P[j];
 if(((a[1]>p[1])!==(b[1]>p[1]))&&(p[0]<(b[0]-a[0])*(p[1]-a[1])/(b[1]-a[1])+a[0]))c=!c;}return c;}
function area(P){let s=0;for(let i=0,j=P.length-1;i<P.length;j=i++)s+=(P[j][0]+P[i][0])*(P[j][1]-P[i][1]);return Math.abs(s/2);}
const cen=P=>[P.reduce((s,p)=>s+p[0],0)/P.length,P.reduce((s,p)=>s+p[1],0)/P.length];
function hit(p,arr){const h=arr.filter(a=>inPoly(p,a.points||a));h.sort((a,b)=>area(a.points||a)-area(b.points||b));return h[0];}
async function init(){list=await (await fetch('/api/sites')).json();idx=Math.max(0,list.findIndex(s=>!s.archived&&!s.reviewed));if(list[idx]?.archived)idx=Math.max(0,list.findIndex(s=>!s.archived));await load();}
async function toggleArchive(){if(dirty)return alert('Save the station first.');const a=!S.record.archived;
 if(a&&!S.record.reviewed)return alert('Only reviewed stations can be archived.');
 if(!confirm(a?'Archive this station as final (clean evaluation set)?':'Un-archive this station?'))return;
 const r=await (await fetch('/api/archive',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({site_id:S.meta.site_id,archived:a})})).json();
 if(r.error)return alert(r.error);list[idx].archived=a;if(a)go(1);else load();}
function visible(){const f=$('filter').value;return list.map((s,i)=>i).filter(i=>f==='all'||(f==='open'&&!list[i].archived)||(f==='archived'&&list[i].archived)||(f==='todo'&&!list[i].reviewed)||(f==='flag'&&list[i].n_flags));}
async function load(){if(!list.length)return;const s=list[idx];S=await (await fetch('/api/site/'+s.site_id)).json();
 pts=[];poly=[];dirty=false;active=S.record.groups[0]?.id||'A';$('notes').value=S.record.notes||'';$('seam').checked=!!S.record.seam;
 const m=S.meta,f=S.flags;const nrev=list.filter(x=>x.reviewed).length,narc=list.filter(x=>x.archived).length;$('archBtn').textContent=S.record.archived?'Un-archive station':'Archive station (final)';
 $('pos').textContent=`${m.site_id} · ${idx+1}/${list.length} · reviewed ${nrev} · archived ${narc}/${list.length}${S.record.archived?' · ARCHIVED':''} · z${m.zoom} (${(+m.gsd_m*100).toFixed(1)} cm/px) · ${m.area_m2} m² ${m.building_tag||''} · previous station azimuth: ${f.prev_azimuth??'–'}${S.record.reviewed?' · REVIEWED':''}`;
 const fl=$('flags');fl.style.display=f.flags.length?'block':'none';fl.innerHTML=f.flags.map(x=>'&#9888; '+x).join('<br>');
 img.onload=()=>{const w=$('wrap').clientWidth;$('zoom').value=Math.max(0.25,Math.min(3,Math.floor(4*w/img.width)/4));render();};img.src='/img/'+m.image;}
function render(){renderGroups();draw();const pv=S.record.arrays.filter(a=>a.status!=='not-pv');
 $('stats').textContent=`${S.record.arrays.length} outlines · ${pv.length} PV · ${S.record.arrays.length-pv.length} not PV · ${S.record.arrays.filter(a=>a.source!=='scan-outline').length} added · unassigned PV: ${pv.filter(a=>!a.group).length}`;}
function renderGroups(){$('groups').innerHTML=S.record.groups.map((g,i)=>{const n=S.record.arrays.filter(a=>a.group===g.id&&a.status!=='not-pv').length;
 return `<div class="grp ${g.id===active?'act':''}" onclick="setActive('${g.id}')"><span><span class="sw" style="background:${COLORS[i%6]}"></span> <b>${g.id}</b></span>
 <span class="az">${g.azimuth==null?'not measured':(+g.azimuth).toFixed(1)+'°'}</span><span class="mut small">${n} arrays</span>
 <select onclick="event.stopPropagation()" onchange="setG('${g.id}','mount',this.value)">${['','flush-pitched','tilted-rack','flat-low-tilt','east-west','unsure'].map(o=>`<option ${g.mount===o?'selected':''} value="${o}">${o||'mount –'}</option>`).join('')}</select>
 <select onclick="event.stopPropagation()" onchange="setG('${g.id}','confidence',this.value)">${['high','medium','low'].map(o=>`<option ${g.confidence===o?'selected':''}>${o}</option>`).join('')}</select>
 <button onclick="event.stopPropagation();delGroup('${g.id}')" ${n?'disabled':''}>delete</button>
 <label class="small" style="grid-column:1/-1;flex-direction:row;gap:4px;align-items:center" onclick="event.stopPropagation()"><input type="checkbox" ${g.ridge?'checked':''} onchange="setG('${g.id}','ridge',this.checked)"> spans ridge (one group; azimuth = the face nearer north, if equal the larger-area face)</label>
 <span class="mut small" style="grid-column:1/-1">${g.azimuth_source==='truth.csv'?'azimuth prefilled from truth.csv (check; re-measure with M if wrong) · ':''}${g.mount_prefill?('mount prefilled: '+g.mount_prefill+(g.mount!==g.mount_prefill?' → changed':'')):''}</span></div>`;}).join('');}
function setG(id,k,v){S.record.groups.find(g=>g.id===id)[k]=v;dirty=true;}
function setActive(id){active=id;pts=[];render();}
function addGroup(){const ids=S.record.groups.map(g=>g.id);const id='ABCDEF'.split('').find(c=>!ids.includes(c));if(!id)return;
 S.record.groups.push({id,azimuth:null,azimuth_source:'',mount:'',mount_prefill:'',confidence:'high',ridge:false,edge_len_px:null});active=id;dirty=true;render();}
function delGroup(id){S.record.groups=S.record.groups.filter(g=>g.id!==id);if(active===id)active=S.record.groups[0]?.id;dirty=true;render();}
function setMode(m){mode=m;cv.style.cursor=m==='rescan'?'crosshair':'default';pts=[];poly=[];['assign','measure','draw','rescan'].forEach(x=>$('m_'+x).classList.toggle('on',x===m));draw();}
function draw(){if(!S)return;const z=+$('zoom').value;cv.width=img.width*z;cv.height=img.height*z;cx.drawImage(img,0,0,cv.width,cv.height);
 const path=P=>{cx.beginPath();P.forEach((p,i)=>i?cx.lineTo(p[0]*z,p[1]*z):cx.moveTo(p[0]*z,p[1]*z));cx.closePath();};
 if($('showProp').checked){cx.setLineDash([6,4]);cx.lineWidth=1.5;propItems().forEach(it=>{cx.strokeStyle=covered(it)?'rgba(160,160,160,.5)':'#00e5ff';path(it.points);cx.stroke();});cx.setLineDash([]);}
 if($('showProp').checked)(S.rescans||[]).forEach(R=>{cx.setLineDash([2,4]);cx.strokeStyle='rgba(255,255,255,.7)';cx.lineWidth=1;cx.strokeRect(R.box[0]*z,R.box[1]*z,(R.box[2]-R.box[0])*z,(R.box[3]-R.box[1])*z);
  cx.setLineDash([]);});
 if($('showProp').checked){cx.setLineDash([6,4]);cx.lineWidth=2;rescanItems().forEach(it=>{cx.strokeStyle=covered(it)?'rgba(160,160,160,.5)':'#c6ff00';path(it.points);cx.stroke();});cx.setLineDash([]);}
 S.record.arrays.forEach(a=>{path(a.points);if(a.status==='not-pv'){cx.fillStyle='rgba(128,128,128,.55)';cx.fill();cx.strokeStyle='#bbb';cx.lineWidth=1;cx.stroke();
   const c=cen(a.points);cx.strokeStyle='#fff';cx.beginPath();cx.moveTo(c[0]*z-6,c[1]*z-6);cx.lineTo(c[0]*z+6,c[1]*z+6);cx.moveTo(c[0]*z+6,c[1]*z-6);cx.lineTo(c[0]*z-6,c[1]*z+6);cx.stroke();return;}
  const c=a.group?col(a.group):'#ffffff';cx.fillStyle=c+'40';cx.fill();cx.strokeStyle=a.source==='scan-outline'?'#ffd60a':'#ffffff';cx.lineWidth=a.source==='scan-outline'?1.5:2.5;cx.stroke();
  if(!a.group){const q=cen(a.points);cx.fillStyle='#fff';cx.font='bold 14px system-ui';cx.fillText('?',q[0]*z-4,q[1]*z+5);}});
 S.record.groups.forEach(g=>{if(g.azimuth==null)return;const mem=S.record.arrays.filter(a=>a.group===g.id&&a.status!=='not-pv');if(!mem.length)return;
  const c=cen(mem.map(a=>cen(a.points))),L=Math.min(img.width,img.height)/5,r=g.azimuth*Math.PI/180,e=[c[0]+L*Math.sin(r),c[1]-L*Math.cos(r)];
  arrow(c,e,col(g.id),z);cx.fillStyle=col(g.id);cx.font='bold 16px system-ui';cx.fillText(g.id+' '+(+g.azimuth).toFixed(0)+'°',e[0]*z+6,e[1]*z);});
 if($('showSheet').checked&&S.flags.sheet_dir!=null){const r=S.flags.sheet_dir*Math.PI/180,c=[img.width/2,img.height/2],L=Math.max(img.width,img.height);
  cx.setLineDash([10,6]);cx.strokeStyle='#ff2df1';cx.lineWidth=2;cx.beginPath();cx.moveTo((c[0]-L*Math.sin(r))*z,(c[1]+L*Math.cos(r))*z);cx.lineTo((c[0]+L*Math.sin(r))*z,(c[1]-L*Math.cos(r))*z);cx.stroke();cx.setLineDash([]);}
 cx.fillStyle='#00e5ff';cx.strokeStyle='#00e5ff';cx.lineWidth=2;pts.forEach(p=>{cx.beginPath();cx.arc(p[0]*z,p[1]*z,4,0,7);cx.fill();});
 if(pts.length>=2){cx.beginPath();cx.moveTo(pts[0][0]*z,pts[0][1]*z);cx.lineTo(pts[1][0]*z,pts[1][1]*z);cx.stroke();}
 if(poly.length){cx.strokeStyle='#fff';cx.lineWidth=2;cx.beginPath();poly.forEach((p,i)=>i?cx.lineTo(p[0]*z,p[1]*z):cx.moveTo(p[0]*z,p[1]*z));cx.stroke();poly.forEach(p=>{cx.beginPath();cx.arc(p[0]*z,p[1]*z,3,0,7);cx.fillStyle='#fff';cx.fill();});}
 if(drag&&drag.b){cx.strokeStyle=mode==='rescan'?'#c6ff00':'#fff';cx.setLineDash([4,3]);cx.strokeRect(drag.a[0]*z,drag.a[1]*z,(drag.b[0]-drag.a[0])*z,(drag.b[1]-drag.a[1])*z);cx.setLineDash([]);}
 const H={assign:'Click an array to put it in the active group; shift-click toggles not-PV; drag a box for many; click a free cyan / lime proposal to adopt it; right-click a drawn array to delete it.',
  measure:$('mmode').value==='edge'?['Click level-edge point 1','Click level-edge point 2','Click the LOW side the panels face','Measured — click again to redo'][Math.min(pts.length,3)]:['Click the high (upslope) edge','Click the low (downslope) edge','Measured'][Math.min(pts.length,2)],
  rescan:busy?'Scanning the box with SAM3 …':'Drag a box = rescan that region with the chosen model. Click a lime / cyan proposal = adopt; shift-drag = adopt every free proposal in the box. Overlaps with existing arrays are cut off; grey = already covered.',
  draw:poly.length?`${poly.length} points — Enter / double-click to finish, Backspace undo, Esc cancel`:'Click polygon corners of a missed array, or click inside a dashed-cyan / lime proposal to adopt it.'};
 $('hint').textContent=`[${mode}] group ${active}: `+H[mode];}
function arrow(c,e,color,z){cx.strokeStyle=color;cx.fillStyle=color;cx.lineWidth=3;cx.beginPath();cx.moveTo(c[0]*z,c[1]*z);cx.lineTo(e[0]*z,e[1]*z);cx.stroke();
 const a=Math.atan2(e[1]-c[1],e[0]-c[0]);cx.beginPath();cx.moveTo(e[0]*z,e[1]*z);cx.lineTo(e[0]*z-12*Math.cos(a-0.4),e[1]*z-12*Math.sin(a-0.4));cx.lineTo(e[0]*z-12*Math.cos(a+0.4),e[1]*z-12*Math.sin(a+0.4));cx.closePath();cx.fill();}
const pos=e=>{const z=+$('zoom').value,r=cv.getBoundingClientRect();return[(e.clientX-r.left)/z,(e.clientY-r.top)/z];};
cv.onmousedown=e=>{if(document.activeElement&&document.activeElement!==document.body)document.activeElement.blur();if((mode==='assign'||mode==='rescan')&&e.button===0)drag={a:pos(e),b:null,shift:e.shiftKey};};
cv.onmousemove=e=>{if(drag){drag.b=pos(e);draw();}};
window.onmouseup=e=>{if(!drag)return;if(mode==='rescan'){rescanUp(e);return;}if(mode!=='assign')return;const d=drag;drag=null;const b=pos(e);
 if(Math.hypot(b[0]-d.a[0],b[1]-d.a[1])>6){const x0=Math.min(d.a[0],b[0]),x1=Math.max(d.a[0],b[0]),y0=Math.min(d.a[1],b[1]),y1=Math.max(d.a[1],b[1]);
  S.record.arrays.forEach(a=>{const c=cen(a.points);if(c[0]>=x0&&c[0]<=x1&&c[1]>=y0&&c[1]<=y1){if(d.shift)a.status='not-pv';else{a.group=active;a.status='pv';}}});}
 else{const a=hit(b,S.record.arrays);if(a){if(e.shiftKey)a.status=a.status==='not-pv'?'pv':'not-pv';else{a.group=active;a.status='pv';}}else{adoptAt(b);return;}}
 dirty=true;render();};
cv.oncontextmenu=e=>{e.preventDefault();const a=hit(pos(e),S.record.arrays);if(a&&a.source!=='scan-outline'&&confirm('Delete drawn array '+a.id+'?')){S.record.arrays=S.record.arrays.filter(x=>x!==a);dirty=true;render();}};
cv.onclick=e=>{const p=pos(e);
 if(mode==='measure'){const g=S.record.groups.find(x=>x.id===active);if(!g)return;const mm=$('mmode').value;
  if((mm==='edge'&&pts.length>=3)||(mm==='arrow'&&pts.length>=2))pts=[];pts.push(p);
  if(mm==='edge'&&pts.length===3){const[a,b,c]=pts,dx=b[0]-a[0],dy=b[1]-a[1],be=brg(dx,dy),mid=[(a[0]+b[0])/2,(a[1]+b[1])/2],cand=[(be+90)%360,(be+270)%360];
   const sc=t=>Math.sin(t*Math.PI/180)*(c[0]-mid[0])-Math.cos(t*Math.PI/180)*(c[1]-mid[1]);g.azimuth=+(sc(cand[0])>=sc(cand[1])?cand[0]:cand[1]).toFixed(1);g.azimuth_source='measured';g.edge_len_px=+Math.hypot(dx,dy).toFixed(1);dirty=true;}
  if(mm==='arrow'&&pts.length===2){g.azimuth=+brg(pts[1][0]-pts[0][0],pts[1][1]-pts[0][1]).toFixed(1);g.azimuth_source='measured';g.edge_len_px=+Math.hypot(pts[1][0]-pts[0][0],pts[1][1]-pts[0][1]).toFixed(1);dirty=true;}
  render();}
 else if(mode==='draw'){if(!poly.length&&hit(p,freeItems())){adoptAt(p);return;}
  poly.push([Math.round(p[0]),Math.round(p[1])]);draw();}};
cv.ondblclick=()=>{if(mode==='draw')finishPoly();};
let busy=false;
const pvArrays=()=>S.record.arrays.filter(a=>a.status!=='not-pv');
const covered=it=>!!hit(cen(it.points),pvArrays());
const rescanItems=()=>(S.rescans||[]).flatMap(R=>R.polys.map((P,i)=>({points:P,source:'rescan-'+(R.model||'sam3'),
 extra:{rescan_id:R.id,rescan_model:R.model||'sam3',rescan_threshold:R.confidence,det_conf:(R.block_conf||[])[i]??null}})));
const propItems=()=>S.proposals.map(P=>({points:P,source:'proposal-'+S.proposal_key,extra:{}}));
const freeItems=()=>$('showProp').checked?rescanItems().concat(propItems()).filter(it=>!covered(it)):[];
async function adoptItems(items){items=items.filter(it=>!covered(it));if(!items.length)return 0;
 const r=await fetch('/api/clip',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({site_id:S.meta.site_id,candidates:items.map(it=>it.points),existing:pvArrays().map(a=>a.points)})});
 const j=await r.json();let n=0;j.pieces.forEach((ps,i)=>ps.forEach(P=>{addArray(P,items[i].source,items[i].extra);n++;}));render();return n;}
async function adoptAt(p){const it=hit(p,freeItems());if(!it)return false;const n=await adoptItems([it]);if(!n)alert('This proposal is already covered by existing arrays.');return true;}
function usePrev(){const g=S.record.groups.find(x=>x.id===active);if(!g||S.flags.prev_azimuth==null)return alert('No previous azimuth for this station.');
 g.azimuth=+S.flags.prev_azimuth;g.azimuth_source='truth.csv';g.edge_len_px=null;dirty=true;render();}
async function rescanUp(e){const d=drag;drag=null;const b=pos(e);
 if(Math.hypot(b[0]-d.a[0],b[1]-d.a[1])<=6){await adoptAt(b);draw();return;}
 const x0=Math.min(d.a[0],b[0]),x1=Math.max(d.a[0],b[0]),y0=Math.min(d.a[1],b[1]),y1=Math.max(d.a[1],b[1]);
 if(d.shift){const inBox=freeItems().filter(it=>{const c=cen(it.points);return c[0]>=x0&&c[0]<=x1&&c[1]>=y0&&c[1]<=y1;});
  const n=await adoptItems(inBox);alert(n+' piece(s) adopted into group '+active+' (overlaps with existing arrays cut off).');return;}
 if(busy)return alert('A rescan is still running, please wait.');busy=true;$('busyBar').style.display='block';draw();
 const model=$('rmodel').value;
 try{const r=await fetch('/api/rescan',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({site_id:S.meta.site_id,box:[x0,y0,x1,y1],confidence:+$('rconf').value,model})});
  const j=await r.json();if(j.error)alert('Rescan failed: '+j.error);
  else{S.rescans=(S.rescans||[]).filter(x=>x.id!==j.id).concat([j]);
   alert(j.polys.length?`Rescan (${j.model||model}): ${j.n_raw} detections (score ${j.conf_min}–${j.conf_max}; ${j.n_roof_sized??0} roof-sized and ${j.n_duplicates??0} duplicates dropped) → ${j.polys.length} lime proposal(s). Click one, shift-drag a box over several, or "Adopt all rescan".`
     :`Rescan (${j.model||model}) found nothing at confidence ${j.confidence}. Lower conf (floor 0.05), try another model (u_aerial_sam2 / u_pvarray_sam2), or draw with D.`);}}
 catch(err){alert('Rescan failed: '+err);}busy=false;$('busyBar').style.display='none';render();}
async function adoptAllRescan(){const n=await adoptItems(rescanItems());alert(n+' piece(s) adopted into group '+active+' (overlaps with existing arrays cut off).');}
async function clearRescan(){if(!confirm('Hide all rescan proposals of this station? (the file is kept)'))return;
 await fetch('/api/rescan_clear',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({site_id:S.meta.site_id})});S.rescans=[];draw();}
function finishPoly(){const P=poly.filter((p,i)=>i===0||p[0]!==poly[i-1][0]||p[1]!==poly[i-1][1]);if(P.length>=3)addArray(P,'manual');poly=[];draw();}
function addArray(P,source,extra){let k=1;while(S.record.arrays.some(a=>a.id==='m'+String(k).padStart(3,'0')))k++;
 S.record.arrays.push({id:'m'+String(k).padStart(3,'0'),source,points:P,group:active,status:'pv',...(extra||{})});dirty=true;render();}
function allNotPv(){if(confirm('Mark every outline of this station as not PV?')){S.record.arrays.forEach(a=>a.status='not-pv');dirty=true;render();}}
function allToActive(){S.record.arrays.forEach(a=>{if(a.status!=='not-pv')a.group=active;});dirty=true;render();}
async function save(reviewed){const r=S.record,pv=r.arrays.filter(a=>a.status!=='not-pv');
 if(r.archived&&!confirm('This station is archived (final). Save the changes anyway? It stays archived; the archive snapshot is not updated until you un-archive and archive again.'))return;
 if(reviewed){if(pv.some(a=>!a.group))return alert('Some PV arrays have no group (marked "?").');
  const used=[...new Set(pv.map(a=>a.group))];const um=used.filter(id=>{const g=r.groups.find(x=>x.id===id);return !g||g.azimuth==null;});
  if(um.length)return alert('Measure the azimuth of group(s): '+um.join(', '));}
 r.groups=r.groups.filter(g=>r.arrays.some(a=>a.group===g.id)||g.azimuth!=null);if(!r.groups.length)r.groups=[{id:'A',azimuth:null,azimuth_source:'',mount:'',mount_prefill:'',confidence:'high',ridge:false,edge_len_px:null}];
 r.reviewed=reviewed;r.notes=$('notes').value;r.seam=$('seam').checked;await fetch('/api/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(r)});
 dirty=false;list[idx].reviewed=reviewed;if(reviewed)go(1);else load();}
async function go(d){if(dirty&&!confirm('Unsaved changes on this station. Leave anyway?'))return;const v=visible();if(!v.length)return;
 let k=v.indexOf(idx);if(k<0)k=v.findIndex(i=>i>idx)-(d>0?1:0);k=Math.min(v.length-1,Math.max(0,k+d));idx=v[k];await load();}
$('seam').onchange=()=>{dirty=true;};$('zoom').oninput=draw;$('showProp').onchange=draw;$('showSheet').onchange=draw;$('mmode').onchange=()=>{pts=[];draw();};$('filter').onchange=()=>go(0);
document.onkeydown=e=>{if(['TEXTAREA','INPUT','SELECT'].includes(e.target.tagName))return;const k=e.key;
 if(k==='Enter'){e.preventDefault();if(mode==='draw')finishPoly();}else if(k==='Escape'){poly=[];pts=[];draw();}
 else if(k==='Backspace'){e.preventDefault();poly.pop();draw();}else if(k==='ArrowRight')go(1);else if(k==='ArrowLeft')go(-1);
 else if(k==='a'||k==='A')setMode('assign');else if(k==='m'||k==='M')setMode('measure');else if(k==='d'||k==='D')setMode('draw');else if(k==='r'||k==='R')setMode('rescan');
 else if(k==='g'||k==='G')addGroup();else if(k==='s'||k==='S')save(true);
 else if(k==='p'||k==='P'){$('showProp').checked=!$('showProp').checked;draw();}else if(k==='h'||k==='H'){$('showSheet').checked=!$('showSheet').checked;draw();}
 else if(/^[1-6]$/.test(k)){const g=S.record.groups[+k-1];if(g)setActive(g.id);}};
window.onbeforeunload=e=>{if(dirty){e.preventDefault();return '';}};
setMode('assign');init();
</script></body></html>"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--flagged", action="store_true", help="only stations with automatic re-check hints")
    ap.add_argument("--proposals", default="u_aerial_sam2",
                    help="benchmark workflow key whose cached outlines are shown as dashed proposals ('' = none)")
    ap.add_argument("--proposal-dir", default=str(CFG["proposal_dir"]), help="benchmark raw cache folder")
    ap.add_argument("--include-excluded", action="store_true",
                    help="also show stations excluded in truth.csv (e.g. not-pv)")
    ap.add_argument("--port", type=int, default=5002)
    a = ap.parse_args()
    CFG.update(flagged=a.flagged, proposals=a.proposals, proposal_dir=Path(a.proposal_dir))
    st = at.load_station_truth()
    for r in at.load_sites("commercial"):
        t = st.get(r["site_id"], {})
        if a.include_excluded or t.get("exclude") not in ("1", "true"):
            META[r["site_id"]] = r
    print(f"{len(META)} commercial stations; computing outlines and re-check hints ...")
    n_flag = sum(bool(site_info(s)["flags"]["flags"]) for s in META)
    print(f"{n_flag} stations with re-check hints -> http://127.0.0.1:{a.port}")
    app.run(host="127.0.0.1", port=a.port, debug=False)
