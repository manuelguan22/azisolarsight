"""Residential orientation-group count per house (installation): local page on http://127.0.0.1:5003.

Goal: the spread of residential PV over roof faces. For each sampled residential site the page shows
the house under this site's array (yellow) and the annotator types ONE number: how many different
orientations (roof faces with PV, ridge rule: same low-edge direction = one group) the PV on that
house has. Unit = house: the scan's "installation" (arrays closer than --install-gap-m) can span
several neighbouring houses, so it is only drawn as context. No angles are measured
here (the per-array azimuth stays in measure_sites.py / data/truth.csv).

Sample: the first N residential sites in sites.csv order (the order is shuffled), N = number of
commercial stations with truth (`--first match`, default) or an integer. Every sampled site belongs
to a different installation, hence a different house (checked at start; a repeat would be shown as a
duplicate and not counted).

Image: crop of the cached Nearmap z21 tile around this site's array (bbox + 12 m, >= 480 px), no API
call; this site's array yellow, other arrays of the same installation cyan, other scan arrays grey.
Count all PV on the house, outlined or not; tick "PV not outlined" when some is missing.

Output: data/truth_res_groups.csv (site_id, installation, n_groups, missed_pv, exclude,
exclude_reason, notes, updated). Never filled automatically.
Keys: 1-9 = groups, save & next; <- / -> = previous / next; X = exclude; M = PV not outlined.
Context crops are cached in output/res_context/ (Nearmap licensed imagery: never publish).

Run: python count_residential.py [--first match|N]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file
from PIL import Image

ROOT = Path(__file__).resolve().parent
SITES = ROOT / "data" / "sites"
CACHE = ROOT / "data" / "nearmap_cache"
CTX = ROOT / "output" / "res_context"
OUT = ROOT / "data" / "truth_res_groups.csv"
FIELDS = ["site_id", "installation", "n_groups", "missed_pv", "exclude", "exclude_reason", "notes", "updated"]
Z, TILE, MARGIN_M, MIN_SIDE_PX = 21, 1024, 12.0, 480


def world_px(lat, lon, z=Z):
    n = 256 * 2 ** z
    s = math.sin(math.radians(lat))
    return (lon + 180.0) / 360.0 * n, (0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * n


def gsd(lat, z=Z):
    return 156543.03392 * math.cos(math.radians(lat)) / 2 ** z


def tile_index():
    """Cached z21 tiles: [(cx, cy, path)] in world px."""
    out = []
    pat = re.compile(rf"z{Z}_(-?[\d.]+)_(-?[\d.]+)_{TILE}x{TILE}\.png$")
    for p in CACHE.glob(f"z{Z}_*_{TILE}x{TILE}.png"):
        m = pat.match(p.name)
        if m:
            out.append((*world_px(float(m.group(1)), float(m.group(2))), p))
    return out


def polys_px(geom):
    """Exterior rings in world px (holes ignored: outlines only)."""
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    return [[world_px(lat, lon) for lon, lat in poly[0]] for poly in polys]


def build_sample(first):
    sites = [r for r in csv.DictReader(open(SITES / "sites.csv", newline="")) if r["type_guess"] == "residential"]
    sites = sites[:first] if first else sites
    feats = json.load(open(SITES / "all_arrays.geojson"))["features"]
    arrays = []  # (site_id, installation, [rings in world px])
    for f in feats:
        p = f["properties"]
        arrays.append((p.get("site_id", ""), str(p.get("installation", "")), polys_px(f["geometry"])))
    by_site = {a[0]: a for a in arrays}
    seen, sample = {}, []
    for s in sites:
        sid = s["site_id"]
        inst = by_site[sid][1] if sid in by_site else ""
        sample.append({"site_id": sid, "installation": inst, "lat": float(s["lat"]),
                       "duplicate_of": seen.get(inst, "")})
        seen.setdefault(inst, sid)
    return sample, arrays


def context(item, arrays, tiles):
    """Crop (cached) + overlay polygons in crop px; None if no cached tile covers the site."""
    sid, inst = item["site_id"], item["installation"]
    mine = [r for a in arrays if a[0] == sid for r in a[2]]
    house = [r for a in arrays if a[1] == inst and a[0] != sid for r in a[2]]
    pts = [p for r in mine for p in r]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    m = MARGIN_M / gsd(item["lat"])
    x0, y0, x1, y1 = min(xs) - m, min(ys) - m, max(xs) + m, max(ys) + m
    if x1 - x0 < MIN_SIDE_PX:
        c = (x0 + x1) / 2; x0, x1 = c - MIN_SIDE_PX / 2, c + MIN_SIDE_PX / 2
    if y1 - y0 < MIN_SIDE_PX:
        c = (y0 + y1) / 2; y0, y1 = c - MIN_SIDE_PX / 2, c + MIN_SIDE_PX / 2
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if not tiles:
        return None
    tx, ty, path = min(tiles, key=lambda t: (t[0] - cx) ** 2 + (t[1] - cy) ** 2)
    if abs(tx - cx) > TILE / 2 or abs(ty - cy) > TILE / 2:
        return None
    lx, ty0 = tx - TILE / 2, ty - TILE / 2  # tile top-left in world px
    x0, y0 = max(x0, lx), max(y0, ty0)
    x1, y1 = min(x1, lx + TILE), min(y1, ty0 + TILE)
    box = tuple(int(round(v)) for v in (x0 - lx, y0 - ty0, x1 - lx, y1 - ty0))
    f = CTX / f"{sid}.png"
    if not f.exists():
        CTX.mkdir(parents=True, exist_ok=True)
        Image.open(path).convert("RGB").crop(box).save(f)
    ox, oy = lx + box[0], ty0 + box[1]
    rel = lambda rings: [[[round(x - ox, 1), round(y - oy, 1)] for x, y in r] for r in rings]
    inside = lambda r: any(x0 <= x <= x1 and y0 <= y <= y1 for x, y in r)
    others = [r for a in arrays if a[0] != sid and a[1] != inst for r in a[2] if inside(r)]
    house = [r for r in house if inside(r)]
    clipped = any(x < x0 or x > x1 or y < y0 or y > y1 for x, y in pts)
    return {"w": box[2] - box[0], "h": box[3] - box[1], "mine": rel(mine), "house": rel(house),
            "others": rel(others), "clipped": clipped}


def load_out():
    if not OUT.exists():
        return {}
    return {r["site_id"]: r for r in csv.DictReader(open(OUT, newline=""))}


def save_out(rows):
    tmp = OUT.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows[k] for k in sorted(rows))
    tmp.replace(OUT)


app = Flask(__name__)
STATE: dict = {}


@app.get("/")
def page():
    return PAGE


@app.get("/api/list")
def api_list():
    done = load_out()
    items = [{**{k: it[k] for k in ("site_id", "installation", "duplicate_of")},
              "done": it["site_id"] in done} for it in STATE["sample"]]
    hist = Counter(r["n_groups"] for r in done.values() if r.get("exclude") != "1" and r.get("n_groups"))
    return jsonify(items=items, hist=dict(sorted(hist.items())),
                   excluded=sum(r.get("exclude") == "1" for r in done.values()))


@app.get("/api/site/<sid>")
def api_site(sid):
    it = next((x for x in STATE["sample"] if x["site_id"] == sid), None)
    if it is None:
        abort(404)
    ctx = context(it, STATE["arrays"], STATE["tiles"])
    return jsonify(item=it, ctx=ctx, rec=load_out().get(sid))


@app.get("/img/<sid>")
def img(sid):
    f = CTX / f"{sid}.png"
    if not f.exists() or not re.fullmatch(r"site_\d+", sid):
        abort(404)
    return send_file(f)


@app.post("/api/save")
def api_save():
    b = request.get_json(force=True)
    sid = b["site_id"]
    it = next((x for x in STATE["sample"] if x["site_id"] == sid), None)
    if it is None or it["duplicate_of"]:
        abort(400)
    excl = bool(b.get("exclude"))
    n = b.get("n_groups")
    if not excl and (not isinstance(n, int) or n < 1):
        abort(400)
    rows = load_out()
    rows[sid] = {"site_id": sid, "installation": it["installation"],
                 "n_groups": "" if excl else n, "missed_pv": int(bool(b.get("missed_pv"))), "exclude": int(excl),
                 "exclude_reason": b.get("exclude_reason", "") if excl else "", "notes": b.get("notes", ""),
                 "updated": datetime.now().isoformat(timespec="seconds")}
    save_out(rows)
    return jsonify(ok=True)


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Residential groups</title>
<style>
body{font:14px system-ui,sans-serif;margin:0;display:flex;height:100vh;background:#111;color:#ddd}
#side{width:300px;padding:12px;overflow:auto;background:#1b1b1b}
#main{flex:1;display:flex;align-items:center;justify-content:center;position:relative}
#wrap{position:relative} #wrap img,#wrap svg{position:absolute;left:0;top:0}
button{background:#333;color:#eee;border:1px solid #555;border-radius:4px;padding:6px 10px;cursor:pointer}
button.n{width:40px;font-size:18px;margin:2px} button.sel{background:#1f6feb}
.it{padding:2px 4px;cursor:pointer;font-size:12px} .it.cur{background:#1f6feb33} .ok{color:#3fb950}
.dup{color:#888} .warn{color:#f0b72f} label{display:block;margin:6px 0} textarea{width:100%;background:#222;color:#ddd}
</style></head><body>
<div id="side">
<b>Residential orientation groups</b>
<p style="font-size:12px;color:#aaa">How many different orientations (roof faces with PV, ridge rule) does the PV on the
house under the <b style="color:#ffd400">yellow</b> array have? Count all PV on that house, outlined or not.
Cyan = arrays the scan grouped with it (may be neighbouring houses: ignore those), grey = other scan arrays.</p>
<div id="hdr"></div>
<div id="nums"></div>
<label><input type="checkbox" id="missed"> PV not outlined (M)</label>
<label><input type="checkbox" id="exclude"> exclude (X)
 <select id="reason"><option value="">reason</option><option>not-pv</option><option>unclear</option>
 <option>cut-off</option><option>other</option></select></label>
<textarea id="notes" rows="2" placeholder="notes"></textarea>
<p><button onclick="go(-1)">&larr;</button> <button onclick="save()">Save &amp; next</button>
 <button onclick="go(1)">&rarr;</button></p>
<div id="msg" class="warn"></div>
<div id="hist" style="font-size:12px"></div>
<hr><div id="list"></div>
</div>
<div id="main"><div id="wrap"><img id="im"><svg id="ov"></svg></div></div>
<script>
const $=id=>document.getElementById(id);
let items=[],cur=0,ctx=null,n=null;
for(let i=1;i<=9;i++){const b=document.createElement('button');b.className='n';b.textContent=i;
 b.onclick=()=>{setN(i);save();};$('nums').appendChild(b);}
function setN(v){n=v;[...$('nums').children].forEach((b,i)=>b.classList.toggle('sel',i+1===v));}
async function refresh(){const r=await (await fetch('/api/list')).json();items=r.items;
 const done=items.filter(x=>x.done).length, uniq=items.filter(x=>!x.duplicate_of).length;
 $('hist').innerHTML='Done '+done+' / '+uniq+(r.excluded?' (excluded '+r.excluded+')':'')+'<br>Groups: '+
  (Object.entries(r.hist).map(([k,v])=>k+' &times; '+v).join(', ')||'–');
 $('list').innerHTML=items.map((x,i)=>'<div class="it'+(i===cur?' cur':'')+(x.duplicate_of?' dup':'')+
  '" onclick="show('+i+')">'+(x.done?'<span class=ok>&#10003;</span> ':'&nbsp;&nbsp; ')+x.site_id+
  (x.duplicate_of?' (same house as '+x.duplicate_of+')':'')+'</div>').join('');}
async function show(i){cur=Math.max(0,Math.min(items.length-1,i));const it=items[cur];
 const r=await (await fetch('/api/site/'+it.site_id)).json();ctx=r.ctx;const rec=r.rec;
 $('msg').textContent='';
 if(!ctx){$('msg').textContent='no cached z21 tile covers this site';$('im').removeAttribute('src');$('ov').innerHTML='';}
 else{const s=Math.min((innerWidth-340)/ctx.w,(innerHeight-20)/ctx.h);const W=ctx.w*s,H=ctx.h*s;
  $('wrap').style.width=W+'px';$('wrap').style.height=H+'px';
  $('im').src='/img/'+it.site_id;$('im').style.width=W+'px';$('im').style.height=H+'px';
  $('ov').setAttribute('width',W);$('ov').setAttribute('height',H);$('ov').setAttribute('viewBox','0 0 '+ctx.w+' '+ctx.h);
  const pg=(rs,c,w,d)=>rs.map(r=>'<polygon points="'+r.map(p=>p.join(',')).join(' ')+'" fill="none" stroke="'+c+
   '" stroke-width="'+w+'"'+(d?' stroke-dasharray="4 3"':'')+'/>').join('');
  $('ov').innerHTML=pg(ctx.others,'#999',1,true)+pg(ctx.house,'#00e5ff',1.5)+pg(ctx.mine,'#ffd400',1.5);
  if(ctx.clipped)$('msg').textContent='array extends beyond the cached tile (crop clipped)';}
 $('hdr').innerHTML='<b>'+it.site_id+'</b> &middot; installation '+it.installation+
  '<br>'+(cur+1)+' / '+items.length;
 if(it.duplicate_of)$('msg').textContent='same installation as '+it.duplicate_of+': counted there, not here';
 setN(rec&&rec.n_groups?parseInt(rec.n_groups):null);
 $('missed').checked=!!(rec&&rec.missed_pv==='1');
 $('exclude').checked=!!(rec&&rec.exclude==='1');$('reason').value=rec?rec.exclude_reason:'';
 $('notes').value=rec?rec.notes:'';refresh();}
function go(d){show(cur+d);}
async function save(){const it=items[cur];if(it.duplicate_of){go(1);return;}
 const ex=$('exclude').checked;if(!ex&&!n){$('msg').textContent='choose the number of groups (1-9)';return;}
 const r=await fetch('/api/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
  site_id:it.site_id,n_groups:n,missed_pv:$('missed').checked,exclude:ex,exclude_reason:$('reason').value,notes:$('notes').value})});
 if(!r.ok){$('msg').textContent='save failed';return;}
 const nxt=items.findIndex((x,i)=>i>cur&&!x.done&&!x.duplicate_of);show(nxt>=0?nxt:cur+1);}
document.onkeydown=e=>{if(e.target.tagName==='TEXTAREA'||e.target.tagName==='SELECT')return;
 if(e.key>='1'&&e.key<='9'){setN(parseInt(e.key));save();}
 else if(e.key==='ArrowLeft')go(-1);else if(e.key==='ArrowRight')go(1);
 else if(e.key==='Enter')save();
 else if(e.key==='x'||e.key==='X'){$('exclude').checked=!$('exclude').checked;if($('exclude').checked&&!$('reason').value)$('reason').value='not-pv';}
 else if(e.key==='m'||e.key==='M')$('missed').checked=!$('missed').checked;};
(async()=>{await refresh();const i=items.findIndex(x=>!x.done&&!x.duplicate_of);show(i>=0?i:0);})();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", default="match", help="'match' = number of commercial stations with truth, or N")
    ap.add_argument("--port", type=int, default=5003)
    a = ap.parse_args()
    if a.first == "match":
        from azimuth_distribution import n_commercial_sites
        first = n_commercial_sites()
        print(f"--first match: {first} commercial stations with truth")
    else:
        first = int(a.first)
    sample, arrays = build_sample(first)
    STATE.update(sample=sample, arrays=arrays, tiles=tile_index())
    dups = sum(bool(x["duplicate_of"]) for x in sample)
    print(f"{len(sample)} residential sites, {len(sample) - dups} installations, {len(STATE['tiles'])} cached z{Z} tiles")
    app.run(host="127.0.0.1", port=a.port, debug=False)


if __name__ == "__main__":
    main()
