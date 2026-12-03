### .venv\Scripts\python.exe model\fig\f05_interactive.py
# Online appendix: one self-contained interactive map (Leaflet from CDN, data embedded as JSON; no folium).
# Layers: TTK, districts (type shares), stores by segment, buildings (demand, walking time), P7 gain of each player over
# the 6153 feasible points, best points and DIAG equilibria.
# In : model/data/stores.csv, m0_stores.csv, buildings_ttk.parquet, m0_buildings.parquet, type_shares_base.csv,
#      p7_feasible.csv, p7_full_statusquo.csv, p7_br.csv, p7_full_eq.csv, data/districts.gpkg
# Out: paper/appendix/map.html
import sys, json
sys.path.insert(0, "model/fig")
from f00_common import *

MU = 0.25
OUT = "paper/appendix/map.html"
T = ttk()
ttk_ll = np.c_[to_ll.transform(*np.asarray(T[1].exterior.xy))][:, ::-1].round(5).tolist()   # lat, lon

# districts with type shares (clipped to TTK)
dist = districts()
dist["geometry"] = dist.geometry.intersection(T[0])
dist = dist[~dist.geometry.is_empty & (dist.area > 2e5)]
sh = pd.read_csv(D + "type_shares_base.csv").set_index("district")
dist = dist.to_crs(4326)
dgeo = []
for _, r in dist.iterrows():
    if r["name"] not in sh.index:
        continue
    s = sh.loc[r["name"]]
    g = r.geometry.simplify(0.0002)
    polys = [g] if g.geom_type == "Polygon" else [p for p in g.geoms if p.geom_type == "Polygon"]
    dgeo.append(dict(n=short(r["name"]), pL=round(s.p_L, 3), pM=round(s.p_M, 3), pH=round(s.p_H, 3), D=round(float(s.D_ttk)),
                     rings=[np.c_[p.exterior.xy][:, ::-1].round(5).tolist() for p in polys]))

# stores
st = pd.read_csv(D + "stores.csv", dtype={"id": str}); st = st[st.in_ttk]
m0 = pd.read_csv(D + "m0_stores.csv", dtype={"id": str})[["id", "Q", "t_med"]]
st = st.merge(m0, on="id", how="left")
stores = [[round(r.lat, 5), round(r.lon, 5), r.segment if pd.notna(r.segment) else "-", noyo(r.chain), noyo(r.format),
           noyo(r.address), short(r.district), int(r.area_m2), round(r.F_month / 1e6, 2),
           None if pd.isna(r.Q) else int(round(r.Q)), None if pd.isna(r.t_med) else round(r.t_med, 1)] for _, r in st.iterrows()]

# buildings
b = pd.read_parquet(D + "buildings_ttk.parquet")[["bld_id", "lat", "lon", "R", "W", "D"]]
mb = pd.read_parquet(D + "m0_buildings.parquet")[["bld_id", "t_L", "t_M", "t_H"]]
b = b.merge(mb, on="bld_id")
blds = np.c_[b.lat.round(5), b.lon.round(5), b.R.round(0), b.W.round(0), b.D.round(0),
             b.t_L.round(1), b.t_M.round(1), b.t_H.round(1)].tolist()

# P7 gain per player over strict feasible points
F = pd.read_csv(D + "p7_feasible.csv"); FS = F[F.strict].reset_index(drop=True)
FS["lon"], FS["lat"] = to_ll.transform(FS.x.values, FS.y.values)
sq = pd.read_csv(D + "p7_full_statusquo.csv")
players, gains = [], {}
for _, r in sq.iterrows():
    g = MU * r.rho_DIAG * (FS[f"{r.seg}_dQ"] - FS[f"{r.seg}_cap_{r.owner}"]) - FS.r_d * r.S
    key = f"{r.seg}: {noyo(r.owner)} ({noyo(r.format)})"
    gains[key] = (g / 1e6).round(2).tolist()
    k = int(g.idxmax())
    players.append(dict(key=key, seg=r.seg, best=[round(FS.lat[k], 5), round(FS.lon[k], 5)], d=short(FS.district[k]),
                        g=round(float(g.max() / 1e6), 1), share=round(float((g > 0).mean() * 100))))
pts = np.c_[FS.lat.round(5), FS.lon.round(5)].tolist()
eq = pd.read_csv(D + "p7_full_eq.csv")
eqs = []
for c in SEGS:
    e = eq[(eq.seg == c) & (eq.model == "DIAG")].iloc[0]
    for o in sq[sq.seg == c].owner:
        if pd.notna(e.get(o)):
            p = FS[FS.node == int(e[o])].iloc[0]
            eqs.append(dict(seg=c, o=noyo(o), ll=[round(p.lat, 5), round(p.lon, 5)], d=short(p.district)))

DATA = dict(ttk=ttk_ll, districts=dgeo, stores=stores, blds=blds, pts=pts, gains=gains, players=players, eqs=eqs)
html = """<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Продуктовые сети внутри ТТК: интерактивная карта</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#map{height:100%;margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
.box{background:#fff;padding:8px 10px;border-radius:6px;box-shadow:0 1px 4px rgba(0,0,0,.25);font-size:12px;line-height:1.45;max-width:300px}
.box h4{margin:0 0 4px;font-size:13px}.sw{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:-1px}
.bar{height:10px;width:220px;background:linear-gradient(90deg,#b2182b,#ef8a62,#f7f7f7,#67a9cf,#2166ac)}
select{font-size:12px;max-width:280px}</style></head><body><div id="map"></div>
<script>
const DATA = __DATA__;
const SEG = {L:"#257de0", M:"#f47230", H:"#00b894", "-":"#9a9a9a"};
const SEGN = {L:"L - у дома", M:"M - супермаркеты", H:"H - премиум", "-":"Фасоль (без сегмента)"};
const fmt = (v, d=0) => v == null ? "-" : v.toLocaleString("ru-RU", {maximumFractionDigits:d, minimumFractionDigits:d}).replace(/[\u00a0\u202f ]/g, "").replace(",", ".");
const map = L.map("map", {preferCanvas:true}).setView([55.752, 37.62], 13);
L.tileLayer("https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
  {attribution:"&copy; OpenStreetMap, &copy; CARTO", maxZoom:19}).addTo(map);
L.polyline(DATA.ttk, {color:"#444", weight:2}).addTo(map);
const over = {};
// districts
const dl = L.layerGroup();
DATA.districts.forEach(d => d.rings.forEach(r => L.polygon(r, {color:"#888", weight:1, dashArray:"4 3",
  fillColor:"#00b894", fillOpacity:0.55*d.pH, }).bindPopup(`<b>${d.n}</b><br>доли типов жителей: L ${fmt(d.pL,2)}, M ${fmt(d.pM,2)}, H ${fmt(d.pH,2)}<br>спрос D в ТТК: ${fmt(d.D)}`).addTo(dl)));
over["Районы (заливка = доля H-жителей)"] = dl;
// stores
["L","M","H","-"].forEach(s => {
  const g = L.layerGroup();
  DATA.stores.filter(r => r[2] === s).forEach(r => L.circleMarker([r[0], r[1]], {radius:5, color:"#fff", weight:1,
    fillColor:SEG[s], fillOpacity:1}).bindPopup(`<b>${r[3]}</b> (${r[4]})<br>${r[5]}<br>район ${r[6]}<br>площадь ${fmt(r[7])} м², аренда ${fmt(r[8],2)} млн руб./мес<br>спрос в модели M0: ${fmt(r[9])} покупателей, медиана времени ${fmt(r[10],1)} мин`).addTo(g));
  g.addTo(map); over[`Магазины ${SEGN[s]} (${DATA.stores.filter(r => r[2] === s).length})`] = g;
});
// buildings
const bl = L.layerGroup();
DATA.blds.forEach(b => L.circleMarker([b[0], b[1]], {radius:Math.max(1.5, Math.min(9, Math.sqrt(b[4])/6)), stroke:false,
  fillColor: b[2] > 0 ? "#2370cd" : "#e8a317", fillOpacity:0.55}).bindPopup(`жители R ${fmt(b[2])}, работники W ${fmt(b[3])}, спрос D ${fmt(b[4])}<br>минут пешком до ближайшего: L ${fmt(b[5],1)}, M ${fmt(b[6],1)}, H ${fmt(b[7],1)}`).addTo(bl));
over["Здания: спрос (синие - жилые, желтые - офисные)"] = bl;
// P7 gains
const gl = L.layerGroup(); over["P7: выигрыш открытия в каждой допустимой точке"] = gl;
const col = v => { const t = Math.max(-1, Math.min(1, v >= 0 ? v/15 : v/5));
  const a = t >= 0 ? [247,247,247] : [247,247,247], b = t >= 0 ? [33,102,172] : [178,24,43], k = Math.abs(t);
  return `rgb(${a.map((x,i)=>Math.round(x+(b[i]-x)*k)).join(",")})`; };
let cur = DATA.players[0].key;
function drawGains(){ gl.clearLayers(); const g = DATA.gains[cur];
  DATA.pts.forEach((p,i) => L.circleMarker(p, {radius:3, stroke:false, fillColor:col(g[i]), fillOpacity:0.9})
    .bindPopup(`${cur}<br>выигрыш открытия: ${fmt(g[i],2)} млн руб./мес`).addTo(gl));
  const pl = DATA.players.find(p => p.key === cur);
  L.marker(pl.best).bindPopup(`<b>Лучшая точка</b> ${cur}<br>${pl.d}: ${fmt(pl.g,1)} млн руб./мес<br>выгодно ${pl.share}% точек`).addTo(gl); }
// equilibria
const el = L.layerGroup();
DATA.eqs.forEach(e => L.circleMarker(e.ll, {radius:11, color:"#111", weight:2, fillColor:SEG[e.seg], fillOpacity:0.9})
  .bindPopup(`<b>Равновесие (база), ${e.seg}</b><br>${e.o} открывает магазин: ${e.d}`).addTo(el));
over["P7: равновесие игры (база, по сегментам)"] = el;
L.control.layers(null, over, {collapsed:false}).addTo(map);
map.on("overlayadd", e => { if (e.layer === gl) drawGains(); });
const info = L.control({position:"bottomleft"});
info.onAdd = () => { const d = L.DomUtil.create("div", "box");
  d.innerHTML = `<h4>Продуктовые сети внутри ТТК</h4>
  ${["L","M","H","-"].map(s => `<span class="sw" style="background:${SEG[s]}"></span>${SEGN[s]}`).join("<br>")}
  <hr style="border:none;border-top:1px solid #ddd"><b>P7: сеть для слоя выигрыша</b><br><select id="pl">${DATA.players.map(p => `<option>${p.key}</option>`).join("")}</select>
  <div class="bar" style="margin-top:6px"></div><div style="display:flex;justify-content:space-between;width:220px"><span>-5</span><span>0</span><span>+15 млн руб./мес</span></div>
  <div style="color:#666;margin-top:4px">Модель: ближайший магазин своего типа по пешему графу, выручка с поправкой на категорию, маржа 25%.</div>`;
  L.DomEvent.disableClickPropagation(d);
  d.querySelector("#pl").onchange = ev => { cur = ev.target.value; if (map.hasLayer(gl)) drawGains(); };
  return d; };
info.addTo(map);
</script></body></html>"""
with open(OUT, "w", encoding="utf-8") as f:
    f.write(html.replace("__DATA__", json.dumps(DATA, ensure_ascii=False, separators=(",", ":"))))
print("  html", OUT, f"{os.path.getsize(OUT) / 1e6:.1f} MB")
