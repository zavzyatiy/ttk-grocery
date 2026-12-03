### .venv\Scripts\python.exe online_appendix\site_build\03_map.py
# A8 of the online appendix: one interactive map (Leaflet from CDN, data embedded as JSON, no folium). Based on
# model/fig/f05_interactive.py (30.11), changed for the public site: no Фасоль, model names of the paper (M3 = DIAG),
# no store addresses / listing ids, layers of figs_binding.md "Для R6": stores, demand, walking time, gain of opening per
# holding (M3), equilibrium (M3), best vacant premises (Cian check), one run of the entry / exit dynamics.
# A layer can be opened by the address: a8.html#gain, #eq, #time-L, #dyn-M, ... (stable anchors, list in 02_site.py output).
# In : model/data/{stores,m0_stores,level_coef,type_shares_base,p7_feasible,p7_full_statusquo,p7_full_eq,p7_lst_br,
#      p7_dyn_pts_lst_all,p7_dyn_maps,p7_dyn_implied}.csv, buildings_ttk.parquet, m0_buildings.parquet, data/districts.gpkg,
#      TTK outline (model/fig/f00_common.ttk)
# Out: online_appendix/docs/a8.html
import sys, os, json
sys.path.insert(0, "model/fig")
from f00_common import *          # read-only use of the paper's loaders (paths, TTK, districts, transforms)

MU = 0.25                          # gross margin, base
OUT = "online_appendix/docs/a8.html"
PLAYERS = {"L": [("X5", "Пятёрочка"), ("Магнит", "Магнит")],
           "M": [("Магнолия", "Магнолия"), ("X5", "Перекрёсток"), ("Сладкая жизнь", "Eurospar"), ("Лента", "Супер Лента")],
           "H": [("ВкусВилл", "ВкусВилл"), ("Магнит", "Азбука вкуса")]}
OWN_COL = {"X5": "#2370cd", "Магнит": "#d6453d", "Магнолия": "#8e5bd0", "Лента": "#e8a317",     # = f04_p7.py / f06_p7d.py
           "Сладкая жизнь": "#00a3a3", "ВкусВилл": "#3aa845"}
T = ttk()
ttk_ll = np.c_[to_ll.transform(*np.asarray(T[1].exterior.xy))][:, ::-1].round(5).tolist()
ll = lambda x, y: [round(float(v), 5) for v in to_ll.transform(x, y)[::-1]]

# districts with type shares (clipped to TTK)
dist = districts()
dist["geometry"] = dist.geometry.intersection(T[0])
dist = dist[~dist.geometry.is_empty & (dist.area > 2e5)].to_crs(4326)
sh = pd.read_csv(D + "type_shares_base.csv").set_index("district")
dgeo = []
for _, r in dist.iterrows():
    if r["name"] not in sh.index:
        continue
    s = sh.loc[r["name"]]
    g = r.geometry.simplify(0.0002)
    polys = [g] if g.geom_type == "Polygon" else [p for p in g.geoms if p.geom_type == "Polygon"]
    dgeo.append(dict(n=short(r["name"]), pL=round(s.p_L, 3), pM=round(s.p_M, 3), pH=round(s.p_H, 3), D=round(float(s.D_ttk)),
                     rings=[np.c_[p.exterior.xy][:, ::-1].round(5).tolist() for p in polys]))

# stores (no Фасоль, no address): lat, lon, segment, chain, format, district, area, rent, demand M1, median walk time
st = stores_ttk()
m0 = pd.read_csv(D + "m0_stores.csv", dtype={"id": str})[["id", "Q", "t_med"]]
st = st.merge(m0, on="id", how="left")
stores = [[round(r.lat, 5), round(r.lon, 5), r.segment, noyo(r.chain), noyo(r.format), short(r.district), int(r.area_m2),
           round(r.F_month / 1e6, 2), None if pd.isna(r.Q) else int(round(r.Q)),
           None if pd.isna(r.t_med) else round(r.t_med, 1)] for _, r in st.iterrows()]
print("stores", len(stores), st.segment.value_counts().to_dict())

# buildings: residents R, workers W, demand D, walking time to the nearest store of each segment
b = pd.read_parquet(D + "buildings_ttk.parquet")[["bld_id", "lat", "lon", "R", "W", "D"]]
mb = pd.read_parquet(D + "m0_buildings.parquet")[["bld_id", "t_L", "t_M", "t_H"]]
b = b.merge(mb, on="bld_id")
blds = np.c_[b.lat.round(5), b.lon.round(5), b.R.round(0), b.W.round(0), b.D.round(0),
             b.t_L.round(1), b.t_M.round(1), b.t_H.round(1)].tolist()
print("buildings", len(blds))

# gain of opening one store per holding over the strict feasible points, model M3 (= DIAG in model/)
F = pd.read_csv(D + "p7_feasible.csv"); FS = F[F.strict].reset_index(drop=True)
FS["lon"], FS["lat"] = to_ll.transform(FS.x.values, FS.y.values)
sq = pd.read_csv(D + "p7_full_statusquo.csv")
players, gains = [], {}
for _, r in sq.iterrows():
    if r.owner == "Фасоль":
        continue
    g = MU * r.rho_DIAG * (FS[f"{r.seg}_dQ"] - FS[f"{r.seg}_cap_{r.owner}"]) - FS.r_d * r.S
    key = f"{r.seg}: {noyo(r.owner)} ({noyo(r.format)})"
    gains[key] = (g / 1e6).round(2).tolist()
    k = int(g.idxmax())
    players.append(dict(key=key, seg=r.seg, best=[round(FS.lat[k], 5), round(FS.lon[k], 5)], d=short(FS.district[k]),
                        g=round(float(g.max() / 1e6), 1), share=round(float((g > 0).mean() * 100))))
pts = np.c_[FS.lat.round(5), FS.lon.round(5)].tolist()
print("players", [p["key"] for p in players])

eq = pd.read_csv(D + "p7_full_eq.csv")
eqs = []
for c in SEGS:
    e = eq[(eq.seg == c) & (eq.model == "DIAG")].iloc[0]
    for o in sq[sq.seg == c].owner:
        if pd.notna(e.get(o)):
            p = FS[FS.node == int(e[o])].iloc[0]
            eqs.append(dict(seg=c, o=noyo(o), ll=[round(p.lat, 5), round(p.lon, 5)], d=short(p.district)))
print("equilibrium entries", len(eqs))

# Cian check: best point among the 6153 feasible ones vs best vacant premises (only these points, no listings)
br = pd.read_csv(D + "p7_lst_br.csv")
b0 = br[(br.tag == "lst_all") & (br.rate == "listed") & (br.model == "DIAG")]
NODE = pd.concat([F[["node", "x", "y"]], pd.read_csv(D + "p7_dyn_pts_lst_all.csv")[["node", "x", "y"]]]) \
    .drop_duplicates("node").set_index("node")
lst = []
for _, r in b0.iterrows():
    a = NODE.loc[int(r.strict_node)]; q = NODE.loc[int(r.node)]
    lst.append(dict(seg=r.seg, f=noyo(r.format), a=ll(a.x, a.y), b=ll(q.x, q.y), ga=round(r.strict_gain / 1e6, 1),
                    gb=round(r.gain_open / 1e6, 1), db=short(r.district)))
print("cian pairs", len(lst))

# one run of the entry / exit dynamics: M3, start = today's map, seed 0, grid m nearest to m* (as a7d_dyn_map.png)
IMP = pd.read_csv(D + "p7_dyn_implied.csv")
MP = pd.read_csv(D + "p7_dyn_maps.csv")
st["sid"] = st.id.astype(float)
dyn = {}
for c in SEGS:
    ms = float(IMP[(IMP.seg == c) & (IMP.model == "DIAG") & (IMP.ann_key == "base") & (IMP.start == "real") &
                   (IMP.who == "total")].m_star.iloc[0])
    grid_m = np.array(sorted(MP[(MP.seg == c) & (MP.model == "DIAG") & (MP.ann_key == "base")].m_mult.unique()))
    m_ = float(grid_m[np.argmin(abs(grid_m - ms))])
    mp = MP[(MP.seg == c) & (MP.model == "DIAG") & (MP.ann_key == "base") & (MP.start == "real") & (MP.seed == 0) &
            (MP.m_mult == m_)]
    owners = [o for o, _ in PLAYERS[c]]
    old = st[(st.segment == c) & st.owner_group.isin(owners)]
    kept = set(mp[mp.kind == 0].store_id)
    rows = []
    for _, r in old.iterrows():
        rows.append([round(r.lat, 5), round(r.lon, 5), r.owner_group, 0 if r.sid in kept else 2])
    for _, r in mp[mp.kind == 1].iterrows():
        q = NODE.loc[int(r.node)]
        rows.append(ll(q.x, q.y) + [r.owner, 1])
    dyn[c] = dict(m=round(m_, 2), ms=round(ms, 2), pts=rows, closed=sum(x[3] == 2 for x in rows),
                  new=sum(x[3] == 1 for x in rows))
    print("dyn", c, "m", m_, "closed", dyn[c]["closed"], "new", dyn[c]["new"])

DATA = dict(ttk=ttk_ll, districts=dgeo, stores=stores, blds=blds, pts=pts, gains=gains, players=players, eqs=eqs, lst=lst,
            dyn=dyn, own=OWN_COL)
HTML = open("online_appendix/site_build/a8_template.html", encoding="utf-8").read()
with open(OUT, "w", encoding="utf-8") as f:
    f.write(HTML.replace("__DATA__", json.dumps(DATA, ensure_ascii=False, separators=(",", ":"))))
print("html", OUT, f"{os.path.getsize(OUT) / 1e6:.1f} MB")
