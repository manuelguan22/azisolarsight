"""Manual azimuth ruler for ground truth.

Opens a local page that shows each site image (one PV array per site). You measure the
azimuth by hand; the result is written to data/truth.csv and used as ground truth by
benchmark_workflows.py. Model estimates are never shown (blind measurement).

How to measure (default "edge + side" mode)
1. Click two points along the HORIZONTAL (level) edge of the array: the edge parallel to the roof
   ridge / eave or to the rack row, as far apart as possible. This is usually, but not always,
   the longest edge: a narrow array running up the slope (e.g. 1 module wide, 4 modules from eave
   to ridge) has its longest edge downslope; clicking that would give a 90 deg error.
   Module orientation (portrait / landscape) does not matter.
2. Click once on the side the panels FACE (the low / downslope side).
   -> azimuth = direction perpendicular to that edge, pointing to that side.
"Arrow" mode: click the high (upslope) edge, then the low (downslope) edge.

Run:  python measure_sites.py   then open http://127.0.0.1:5001
      python measure_sites.py --type residential --first 100   # random sample (site order is shuffled)
      python measure_sites.py --type residential --first match # sample size = number of commercial sites
      python measure_sites.py --type commercial                # all commercial stations
Keys: Enter = save & next, <- / -> = previous / next, R = reset, O = outline, X = exclude,
      I = outline incomplete (the yellow outline misses panels of this array; still measure it)
Exclude reasons: not-pv (scan false positive: glass, skylight, roof sheeting, shade sail...),
partial (array cut off / only part outlined), multi-face (outline covers two or more roof faces with
different azimuths, e.g. across a hip), unclear (cannot tell the facing side), other.
Measure ONLY the outlined array: other faces of the same roof are separate sites.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent
SITES = ROOT / "data" / "sites"
TRUTH = ROOT / "data" / "truth.csv"
FIELDS = ["image", "true_azimuth_deg", "lat", "source", "notes", "site_type", "mount",
          "confidence", "exclude", "exclude_reason", "outline_incomplete", "edge_len_px"]

app = Flask(__name__)
SITE_FILTER = {"type": None, "first": None}  # set from the command line


def load_sites():
    """Sites in sites.csv order, optionally only one type and only the first N of it."""
    with open(SITES / "sites.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    if SITE_FILTER["type"]:
        rows = [r for r in rows if r.get("type_guess") == SITE_FILTER["type"]]
    if SITE_FILTER["first"]:
        rows = rows[:SITE_FILTER["first"]]
    return rows


def load_truth():
    if not TRUTH.exists():
        return {}
    with open(TRUTH, newline="") as f:
        return {r["image"]: r for r in csv.DictReader(f)}


def save_truth(rows: dict):
    tmp = TRUTH.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows.values():
            w.writerow(r)
    tmp.replace(TRUTH)


@app.get("/")
def index():
    return PAGE


@app.get("/img/<path:name>")
def img(name):
    if ".." in name:
        abort(404)
    return send_from_directory(SITES, name)


@app.get("/api/sites")
def api_sites():
    truth = load_truth()
    out = []
    for s in load_sites():
        t = truth.get(s["image"], {})
        out.append({**s, **{k: t.get(k, "") for k in FIELDS if k not in ("image", "lat")}})
    return jsonify(out)


@app.post("/api/save")
def api_save():
    d = request.get_json(force=True)
    truth = load_truth()
    site = next((s for s in load_sites() if s["image"] == d["image"]), None)
    if site is None:
        abort(400)
    row = truth.get(d["image"], {"image": d["image"]})
    row.update({
        "true_azimuth_deg": d.get("azimuth", ""),
        "lat": site["lat"],
        "source": "manual-ruler-nearmap-z" + site.get("zoom", "21"),
        "notes": d.get("notes", ""),
        "site_type": d.get("site_type", site.get("type_guess", "")),
        "mount": d.get("mount", ""),
        "confidence": d.get("confidence", ""),
        "exclude": "1" if d.get("exclude") else "",
        "outline_incomplete": "1" if d.get("outline_incomplete") else "",
        "exclude_reason": d.get("exclude_reason", "") if d.get("exclude") else "",
        "edge_len_px": d.get("edge_len_px", ""),
    })
    truth[d["image"]] = row
    save_truth(truth)
    return jsonify(ok=True)


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Site azimuth ruler</title>
<style>
:root{--bg:#f6f6f4;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--acc:#1f6feb;--line:#ddd}
@media (prefers-color-scheme:dark){:root{--bg:#171716;--fg:#ececea;--mut:#9a9a94;--card:#222220;--line:#333}}
*{box-sizing:border-box}body{margin:0;font:14px system-ui,sans-serif;background:var(--bg);color:var(--fg)}
header{display:flex;gap:12px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line)}
header b{font-size:15px}.grow{flex:1}.mut{color:var(--mut)}
main{display:grid;grid-template-columns:1fr 300px;gap:16px;padding:16px}
#wrap{overflow:auto;background:#000;border-radius:8px;max-height:calc(100vh - 110px)}
canvas{display:block;cursor:crosshair}
aside{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px;display:flex;flex-direction:column;gap:10px}
label{display:flex;flex-direction:column;gap:4px;font-size:12px;color:var(--mut)}
select,input,textarea,button{font:inherit;padding:6px 8px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--fg)}
button{cursor:pointer}button.pri{background:var(--acc);color:#fff;border:0}
.az{font-size:32px;font-weight:600}.row{display:flex;gap:8px}.row>*{flex:1}
.prog{height:6px;background:var(--line);border-radius:3px}.prog>div{height:100%;background:var(--acc);border-radius:3px}
</style></head><body>
<header><b>Site azimuth ruler</b><span id="pos" class="mut"></span><span class="grow"></span>
<label style="flex-direction:row;align-items:center">Zoom <input id="zoom" type="range" min="0.25" max="4" step="0.25" value="1"></label>
<button onclick="go(-1)">&larr; Prev</button><button onclick="go(1)">Next &rarr;</button></header>
<main><div id="wrap"><canvas id="cv"></canvas></div>
<aside>
<div class="prog"><div id="bar"></div></div>
<div><span class="mut">Azimuth (0=N, 90=E)</span><div class="az" id="az">–</div><div id="hint" class="mut"></div></div>
<label>Mode<select id="mode"><option value="edge">Edge + facing side</option><option value="arrow">Arrow (high &rarr; low)</option></select></label>
<div class="row"><button onclick="reset()">Reset (R)</button><button onclick="toggleOutline()">Outline (O)</button></div>
<label>Site type<select id="site_type"><option>residential</option><option>commercial</option></select></label>
<label>Mount<select id="mount"><option value="">–</option><option>flush-pitched</option><option>tilted-rack</option><option>flat-low-tilt</option><option>east-west</option><option>tracker</option><option>unsure</option></select></label>
<label>Confidence<select id="confidence"><option>high</option><option>medium</option><option>low</option></select></label>
<label style="flex-direction:row;align-items:center;gap:6px"><input type="checkbox" id="outline_incomplete"> Outline incomplete (I) &ndash; still measure</label>
<label style="flex-direction:row;align-items:center;gap:6px"><input type="checkbox" id="exclude"> Exclude site (X)</label>
<label>Exclude reason<select id="exclude_reason"><option value="">–</option><option value="not-pv">not PV (glass, skylight, roof, shade sail…)</option><option value="partial">partial / cut off</option><option value="multi-face">outline spans 2+ roof faces</option><option value="unclear">facing side unclear</option><option value="other">other (write in notes)</option></select></label>
<label>Notes<textarea id="notes" rows="2"></textarea></label>
<button class="pri" onclick="save(true)">Save &amp; next (Enter)</button>
<div class="mut" style="font-size:12px">Edge mode: click 2 points along the HORIZONTAL edge (parallel to the ridge / eave or rack row; not always the longest edge), then click the side the panels face (low / downslope side). Unsure which edge is level? Use Arrow mode (high &rarr; low). Excluded sites are skipped by the benchmark.</div>
</aside></main>
<script>
let sites=[],i=0,img=new Image(),ov=new Image(),pts=[],outline=true,az=null,edgeLen=null;
const cv=document.getElementById('cv'),cx=cv.getContext('2d'),$=id=>document.getElementById(id);
const brg=(dx,dy)=>((Math.atan2(dx,-dy)*180/Math.PI)+360)%360;
async function init(){sites=await (await fetch('/api/sites')).json();
 i=Math.max(0,sites.findIndex(s=>!s.true_azimuth_deg&&!s.exclude));load();}
function load(){const s=sites[i];pts=[];az=s.true_azimuth_deg?+s.true_azimuth_deg:null;edgeLen=s.edge_len_px||null;
 $('site_type').value=s.site_type||s.type_guess;$('mount').value=s.mount||'';$('confidence').value=s.confidence||'high';
 $('exclude').checked=!!s.exclude;$('outline_incomplete').checked=!!s.outline_incomplete;$('exclude_reason').value=s.exclude_reason||'';$('notes').value=s.notes||'';
 $('pos').textContent=`${s.site_id}  ·  ${i+1}/${sites.length}  ·  guess: ${s.type_guess} (${s.site_level||'array'}, z${s.zoom}), ${s.area_m2} m²${s.address?'  ·  '+s.address:''}`;
 const done=sites.filter(x=>x.true_azimuth_deg||x.exclude).length;$('bar').style.width=(100*done/sites.length)+'%';
 img.onload=()=>{const w=document.getElementById('wrap').clientWidth;$('zoom').value=Math.max(0.25,Math.min(4,Math.floor(4*w/img.width)/4));draw();};ov.onload=draw;img.src='/img/'+s.image;ov.src='/img/previews/'+s.site_id+'_overlay.png';}
function draw(){const z=+$('zoom').value;cv.width=img.width*z;cv.height=img.height*z;
 cx.drawImage(outline&&ov.complete&&ov.naturalWidth?ov:img,0,0,cv.width,cv.height);
 cx.lineWidth=2;cx.strokeStyle='#00e5ff';cx.fillStyle='#00e5ff';
 pts.forEach(p=>{cx.beginPath();cx.arc(p[0]*z,p[1]*z,4,0,7);cx.fill();});
 if(pts.length>=2){cx.beginPath();cx.moveTo(pts[0][0]*z,pts[0][1]*z);cx.lineTo(pts[1][0]*z,pts[1][1]*z);cx.stroke();}
 if(az!==null){const c=pts.length>=2?[(pts[0][0]+pts[1][0])/2,(pts[0][1]+pts[1][1])/2]:[img.width/2,img.height/2];
  const L=Math.min(img.width,img.height)/4,r=az*Math.PI/180,e=[c[0]+L*Math.sin(r),c[1]-L*Math.cos(r)];
  cx.strokeStyle='#ff3b30';cx.lineWidth=3;cx.beginPath();cx.moveTo(c[0]*z,c[1]*z);cx.lineTo(e[0]*z,e[1]*z);cx.stroke();
  const a=Math.atan2(e[1]-c[1],e[0]-c[0]);cx.beginPath();cx.moveTo(e[0]*z,e[1]*z);
  cx.lineTo((e[0]-10*Math.cos(a-0.4))*z,(e[1]-10*Math.sin(a-0.4))*z);cx.lineTo((e[0]-10*Math.cos(a+0.4))*z,(e[1]-10*Math.sin(a+0.4))*z);cx.closePath();cx.fillStyle='#ff3b30';cx.fill();}
 $('az').textContent=az===null?'–':az.toFixed(1)+'°';
 const m=$('mode').value;$('hint').textContent=m==='edge'?['Click edge point 1','Click edge point 2','Click the facing (low) side','Measured'][Math.min(pts.length,3)]:['Click high (upslope) edge','Click low (downslope) edge','Measured'][Math.min(pts.length,2)];}
cv.onclick=e=>{const z=+$('zoom').value,r=cv.getBoundingClientRect(),p=[(e.clientX-r.left)/z,(e.clientY-r.top)/z];
 const m=$('mode').value;if((m==='edge'&&pts.length>=3)||(m==='arrow'&&pts.length>=2))pts=[];pts.push(p);
 if(m==='edge'&&pts.length===3){const [a,b,c]=pts,dx=b[0]-a[0],dy=b[1]-a[1],be=brg(dx,dy);
  const mid=[(a[0]+b[0])/2,(a[1]+b[1])/2],cand=[(be+90)%360,(be+270)%360];
  const score=t=>Math.sin(t*Math.PI/180)*(c[0]-mid[0])-Math.cos(t*Math.PI/180)*(c[1]-mid[1]);
  az=score(cand[0])>=score(cand[1])?cand[0]:cand[1];edgeLen=Math.hypot(dx,dy).toFixed(1);}
 if(m==='arrow'&&pts.length===2){az=brg(pts[1][0]-pts[0][0],pts[1][1]-pts[0][1]);edgeLen=Math.hypot(pts[1][0]-pts[0][0],pts[1][1]-pts[0][1]).toFixed(1);}
 draw();};
function reset(){pts=[];az=null;edgeLen=null;draw();}
function toggleOutline(){outline=!outline;draw();}
async function save(next){const s=sites[i],ex=$('exclude').checked;
 if(az===null&&!ex){alert('Measure first, or tick Exclude.');return;}
 const body={image:s.image,azimuth:ex&&az===null?'':az.toFixed(1),site_type:$('site_type').value,mount:$('mount').value,
  confidence:$('confidence').value,exclude:ex,outline_incomplete:$('outline_incomplete').checked,exclude_reason:ex?($('exclude_reason').value||'not-pv'):'',
  notes:$('notes').value,edge_len_px:edgeLen||''};
 await fetch('/api/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
 Object.assign(s,{true_azimuth_deg:body.azimuth,site_type:body.site_type,mount:body.mount,confidence:body.confidence,exclude:ex?'1':'',outline_incomplete:body.outline_incomplete?'1':'',exclude_reason:body.exclude_reason,notes:body.notes,edge_len_px:body.edge_len_px});
 if(next)go(1);else load();}
function go(d){i=Math.min(sites.length-1,Math.max(0,i+d));load();}
$('zoom').oninput=draw;$('mode').onchange=reset;
document.onkeydown=e=>{if(['TEXTAREA','INPUT','SELECT'].includes(e.target.tagName)&&e.key!=='Enter')return;
 if(e.key==='Enter'){e.preventDefault();save(true);}else if(e.key==='ArrowRight')go(1);else if(e.key==='ArrowLeft')go(-1);
 else if(e.key==='r'||e.key==='R')reset();else if(e.key==='o'||e.key==='O')toggleOutline();
 else if(e.key==='i'||e.key==='I'){$('outline_incomplete').checked=!$('outline_incomplete').checked;}
 else if(e.key==='x'||e.key==='X'){const c=$('exclude').checked=!$('exclude').checked;
  if(c&&!$('exclude_reason').value)$('exclude_reason').value='not-pv';}};
init();
</script></body></html>"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", choices=["residential", "commercial"], help="only sites of this type_guess")
    ap.add_argument("--first", help="only the first N sites (of --type) in sites.csv order (random: the "
                    "order is shuffled); 'match' = as many as there are commercial sites (stations) with truth")
    a = ap.parse_args()
    first = a.first
    if first == "match":
        from azimuth_distribution import n_commercial_sites
        first = n_commercial_sites()
        print(f"--first match: {first} commercial sites (stations) with truth")
    SITE_FILTER.update(type=a.type, first=int(first) if first else None)
    print(f"{len(load_sites())} sites to measure")
    app.run(host="127.0.0.1", port=5001, debug=False)
