### .venv\Scripts\python.exe model\16_candidates.py
# P7 step 1. Feasible set of store locations (MODEL §4 box) and screening of every feasible point on the walking graph.
# In : model/data/buildings_ttk.parquet (P2b: gkh_nonres, dgis_orgs), New Documents/building.ttk.csv (OSM polygons:
#      retail/commercial buildings, shop tags, exclusion polygons), New Documents/lines.ttk.csv (walking graph),
#      model/data/stores.csv (P2a), m0_buildings.parquet (P3: current nearest store per segment), type_shares_base.csv,
#      ARCH/результаты/кандидаты_{L,M,H}.csv (teammates' etap4 candidates), ARCH/ttk.geojson.
# Out: model/data/p7_feasible.csv (one row per feasible graph node: source, district, r_d, screening per segment and
#      per owner), model/data/p7_cand_dist.npz (building x candidate distances for the teammates' 18 points and our
#      game candidates), model/data/p7_cand_log.txt
# Screening of a point x for segment c (teammates' rules, on the graph): dQ = demand of buildings for which x is
#      strictly closer than the current nearest type-c store; cap_<owner> = part of dQ taken from that owner (own part =
#      cannibalisation); reach = demand within 10 min (750 m); unserved = demand within 10 min whose current store is
#      farther than 10 min.
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from pyproj import Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial import cKDTree

ARCH = "New Documents/ДАННЫЕ И МОДЕЛЬ ДЛЯ РЕБЯТ/"
F_LINES = "New Documents/lines.ttk.csv"
F_OSM = "New Documents/building.ttk.csv"
F_TTK = ARCH + "данные/ttk.geojson"
F_TM_CAND = ARCH + "результаты/кандидаты_{}.csv"
F_BLD = "model/data/buildings_ttk.parquet"
F_M0B = "model/data/m0_buildings.parquet"
F_ST = "model/data/stores.csv"
F_SH = "model/data/type_shares_base.csv"
OUT = "model/data/"
CRS_M = 32637
SNAP = 0.1
BAD = ["construction", "proposed", "platform", "street_lamp", "raceway", "bus_stop"]
SPEED = 75.0                     # m/min (4.5 km/h, teammates)
REACH_M = 10 * SPEED             # 10 min
LIMIT_M = 3000.0                 # > max current nearest distance (L 2246 / M 2579 / H 2728 m), so capture is exact
MAX_SNAP_M = 150.0               # feasible point farther from the graph -> dropped
IN_L_M = 75.0                    # teammates' grid point counts as feasible if a feasible point is within half a grid step
SPACING_M = 800.0                # teammates' candidate spacing
PICK = [("dQ", 4), ("unserved", 1), ("reach", 1)]   # teammates' selection rule (etap4 §4)
BATCH = 64
SEGS = ["L", "M", "H"]
OSM_BLD_OK = ["commercial", "retail", "supermarket"]
SHOP_NO = ["kiosk", "car_repair", "ticket", "car", "tyres", "fuel"]
EXCL = {"leisure": ["park", "garden", "pitch", "stadium", "track", "playground"],
        "natural": ["water", "wood", "scrub", "grassland", "wetland", "shrubbery", "sand"],
        "landuse": ["railway", "military", "cemetery", "forest", "grass", "construction"]}

log = open(OUT + "p7_cand_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

to_m = Transformer.from_crs(4326, CRS_M, always_xy=True)
ttk = gpd.read_file(F_TTK).to_crs(CRS_M).geometry.union_all()

# ---------- 1. feasible set ----------
b = pd.read_parquet(F_BLD)
st = pd.read_csv(F_ST, dtype={"id": str})
st["in_ttk"] = st.in_ttk.astype(str) == "True"
ins = st[st.in_ttk & st.segment.isin(SEGS)].copy()
ins["x"], ins["y"] = to_m.transform(ins.lon.values, ins.lat.values)

f1 = b[(b.gkh_nonres.fillna(0) > 0) | (b.dgis_orgs.fillna(0) > 0)]
say(f"buildings with demand {len(b)}; with non-residential premises (GIS ZhKH) {int((b.gkh_nonres.fillna(0)>0).sum())}, "
    f"with 2GIS organisations {int((b.dgis_orgs.fillna(0)>0).sum())}; union {len(f1)}")
osm = pd.read_csv(F_OSM, dtype=str)
geo = shapely.from_wkt(osm.WKT.values)
osm_xy = shapely.get_coordinates(shapely.point_on_surface(geo))
ox, oy = to_m.transform(osm_xy[:, 0], osm_xy[:, 1])
okb = osm.building.isin(OSM_BLD_OK) | (osm.shop.notna() & ~osm.shop.isin(SHOP_NO) & osm.building.notna())
okb &= shapely.contains_xy(ttk, ox, oy)
say(f"OSM polygons {len(osm)}; retail/commercial/supermarket buildings or buildings with a shop tag inside TTK: {int(okb.sum())}")
nonres = f1.gkh_nonres.fillna(0).values > 0
F = pd.concat([
    pd.DataFrame({"src": np.where(nonres, "bld_nonres", "bld_2gis_only"), "x": f1.x.values, "y": f1.y.values,
                  "district": f1.district.values}),
    pd.DataFrame({"src": "osm_retail", "x": ox[okb.values], "y": oy[okb.values], "district": None}),
    pd.DataFrame({"src": "store", "x": ins.x.values, "y": ins.y.values, "district": ins.district.values})],
    ignore_index=True)
F["strict"] = F.src != "bld_2gis_only"     # STRICT L: GIS ZhKH non-res premises, OSM retail, existing stores (owner 2026-11-29)
nb = cKDTree(np.c_[b.x.values, b.y.values])
miss = F.district.isna()
F.loc[miss, "district"] = b.district.values[nb.query(np.c_[F.x[miss], F.y[miss]])[1]]
say(f"feasible points before exclusions: {len(F)} {F.src.value_counts().to_dict()}")

# exclusions: point inside park / water / rail / military / cemetery polygons (polygons that are not buildings)
mask = np.zeros(len(osm), bool)
for col, vals in EXCL.items():
    mask |= osm[col].isin(vals).values
mask &= osm.building.isna().values
ex = gpd.GeoSeries(geo[mask], crs=4326).to_crs(CRS_M)
tree = shapely.STRtree(ex.values)
pts = shapely.points(F.x.values, F.y.values)
hit = np.unique(tree.query(pts, predicate="within")[0])
excl = np.zeros(len(F), bool); excl[hit] = True
excl &= F.src.values != "store"       # existing stores are feasible by definition
say(f"exclusion polygons {mask.sum()}; feasible points inside them dropped: {int(excl.sum())} "
    f"{F[excl].src.value_counts().to_dict()}")
F = F[~excl].reset_index(drop=True)

# ---------- 2. graph ----------
lines = pd.read_csv(F_LINES, usecols=["WKT", "highway"])
lines = lines[lines.highway.notna() & ~lines.highway.isin(BAD)]
g = shapely.from_wkt(lines.WKT.values)
xy, idx = shapely.get_coordinates(g, return_index=True)
x, y = to_m.transform(xy[:, 0], xy[:, 1])
same = idx[:-1] == idx[1:]
x1, y1, x2, y2 = x[:-1][same], y[:-1][same], x[1:][same], y[1:][same]
k1 = np.round(x1 / SNAP).astype(np.int64) * 10**9 + np.round(y1 / SNAP).astype(np.int64)
k2 = np.round(x2 / SNAP).astype(np.int64) * 10**9 + np.round(y2 / SNAP).astype(np.int64)
keys, inv = np.unique(np.concatenate([k1, k2]), return_inverse=True)
u, v = inv[:len(k1)], inv[len(k1):]
NX, NY = np.zeros(len(keys)), np.zeros(len(keys))
NX[u], NY[u] = x1, y1
NX[v], NY[v] = x2, y2
e = pd.DataFrame({"a": np.minimum(u, v), "b": np.maximum(u, v), "w": np.hypot(x2 - x1, y2 - y1)})
e = e[e.a != e.b].groupby(["a", "b"], as_index=False).w.min()
N = len(keys)
G = coo_matrix((e.w.values, (e.a.values, e.b.values)), shape=(N, N)).tocsr()
_, lab = connected_components(G, directed=False)
MAIN = np.flatnonzero(lab == np.bincount(lab).argmax())
gtree = cKDTree(np.c_[NX[MAIN], NY[MAIN]])
def snap(px, py):
    d, j = gtree.query(np.c_[px, py]); return MAIN[j], d
say(f"graph: nodes {N}, edges {len(e)}, main component {len(MAIN)} nodes")

F["node"], F["snap_m"] = snap(F.x.values, F.y.values)
far = F.snap_m > MAX_SNAP_M
say(f"feasible points farther than {MAX_SNAP_M:.0f} m from the graph dropped: {int(far.sum())}")
F = F[~far]
# one candidate per graph node (a node = one entrance point); keep the closest feasible point and the source mix
F = F.sort_values("snap_m")
srcs = F.groupby("node").src.apply(lambda s: "+".join(sorted(set(s))))
strict = F.groupby("node").strict.any()
C = F.drop_duplicates("node").set_index("node")
C["srcs"] = srcs
C["strict"] = strict
C = C.reset_index()
say(f"feasible set L (BROAD): {len(C)} graph nodes (from {len(F)} points); STRICT: {int(C.strict.sum())}; nodes with "
    f"non-res building {C.srcs.str.contains('bld_nonres').sum()}, 2GIS-only {C.srcs.str.contains('2gis_only').sum()}, "
    f"OSM retail {C.srcs.str.contains('osm').sum()}, existing store {C.srcs.str.contains('store').sum()}")

# rent by district: the r_d already attached to zone stores (akgrnm.ru district rate, TTK median if missing; P2a)
RD = st.groupby("district").r_d.first()
RD_MED = st.loc[st.r_src.str.contains("медиана", na=False), "r_d"].iloc[0]
C["r_d"] = C.district.map(RD).fillna(RD_MED)
say(f"candidates without district rent -> TTK median {RD_MED:.0f}: {int(C.district.map(RD).isna().sum())}")

# ---------- 3. demand, current nearest store, owner shares (co-located stores split demand equally, as in M0) ----------
m0 = pd.read_parquet(F_M0B)
assert (m0.bld_id.values == b.bld_id.values).all()
m0s = pd.read_csv("model/data/m0_stores.csv", dtype={"id": str})
sh = pd.read_csv(F_SH).set_index("district")
bn, bsd = snap(b.x.values, b.y.values)
OWN = {c: sorted(ins.loc[ins.segment == c, "owner_group"].unique()) for c in SEGS}
SEG = {}
for c in SEGS:
    S = ins[ins.segment == c].copy()
    S["node"], _ = snap(S.x.values, S.y.values)
    grp = pd.crosstab(S.node, S.owner_group, normalize="index").reindex(columns=OWN[c], fill_value=0.0)
    node_of = S.set_index("id").node
    w = b.D.values * b.district.map(sh[f"p_{c}"]).values
    W = grp.loc[node_of.loc[m0[f"store_{c}"].values].values].values
    Q0 = (W * w[:, None]).sum(0)
    SEG[c] = dict(w=w, dcur=m0[f"dist_{c}"].values, Wo=W)
    ref = m0s[m0s.segment == c].merge(ins[["id", "owner_group"]], on="id").groupby("owner_group").Q.sum()
    say(f"  check vs m0_stores.csv Q by owner: max |diff| {np.abs(ref.reindex(OWN[c]).values - Q0).max():.3f}")
    say(f"{c}: demand {w.sum():,.0f}; current owner demand " + ", ".join(f"{o} {q:,.0f}" for o, q in zip(OWN[c], Q0)))

# ---------- 4. screening of every feasible node (building-side search, parallel) ----------
# A candidate x can only take building i if d(i, x) < dcur_c(i), so a search FROM each building up to
# max(dcur_L, dcur_M, dcur_H, reach) finds every candidate that matters for it — exact, and the radii are short
# (median ~0.5 km) compared with a 3 km search from every candidate. Buildings sorted by radius -> batches with
# similar limits; batches spread over processes (joblib/loky; no GPU on this machine).
def screen(nodes, sd):
    """forward search from a few candidates: building x candidate distances (game / checks)"""
    dd = dijkstra(G, directed=False, indices=nodes, limit=LIMIT_M)
    return dd[:, bn].T + sd[None, :] + bsd[:, None]

def screen_chunk(A_data, A_ind, A_ptr, n, bidx, bnode, bsnap, rad, dcur, w, Wo_list, cnode, csnap, reach_m, batch):
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    G_ = csr_matrix((A_data, A_ind, A_ptr), shape=(n, n))
    nc = len(cnode)
    out = {}
    for c, Wo in enumerate(Wo_list):
        out[c] = np.zeros((3 + Wo.shape[1], nc))
    for a in range(0, len(bidx), batch):
        ii = bidx[a:a + batch]
        dd = dijkstra(G_, directed=False, indices=bnode[ii], limit=float(rad[ii].max() - bsnap[ii].min()))
        Dm = dd[:, cnode] + csnap[None, :] + bsnap[ii][:, None]          # batch buildings x candidates
        near = Dm <= reach_m
        for c, Wo in enumerate(Wo_list):
            wc = w[c, ii]
            cap = Dm < dcur[c, ii][:, None]
            o = out[c]
            o[0] += wc @ cap
            o[1] += wc @ near
            o[2] += (wc * (dcur[c, ii] > reach_m)) @ near
            o[3:] += (wc[:, None] * Wo[ii]).T @ cap
    return out

from joblib import Parallel, delayed
import time
N_JOBS = 10
SBATCH = 24
dcur = np.vstack([SEG[c]["dcur"] for c in SEGS])
wmat = np.vstack([SEG[c]["w"] for c in SEGS])
rad = np.maximum(dcur.max(0), REACH_M)
order = np.argsort(rad)
chunks = [order[k::N_JOBS * 4] for k in range(N_JOBS * 4)]        # interleaved -> balanced work per task
Gc = G.tocsr()
t0 = time.time()
parts = Parallel(n_jobs=N_JOBS)(delayed(screen_chunk)(
    Gc.data, Gc.indices, Gc.indptr, N, np.sort(ch)[np.argsort(rad[np.sort(ch)])], bn, bsd, rad, dcur, wmat,
    [SEG[c]["Wo"] for c in SEGS], C.node.values, C.snap_m.values, REACH_M, SBATCH) for ch in chunks)
say(f"screening: {len(C)} candidates x {len(b)} buildings in {time.time()-t0:.0f} s ({N_JOBS} processes); "
    f"search radius median {np.median(rad):.0f} m, max {rad.max():.0f} m")
for ci, c in enumerate(SEGS):
    tot = sum(p[ci] for p in parts)
    for k, name in enumerate(["dQ", "reach", "unserved"] + [f"cap_{o}" for o in OWN[c]]):
        C[f"{c}_{name}"] = tot[k]
# exactness check: forward search from 30 random candidates must give the same dQ
chk = np.random.default_rng(0).choice(len(C), 30, replace=False)
Dm = screen(C.node.values[chk], C.snap_m.values[chk])
for c in SEGS:
    ref = SEG[c]["w"] @ (Dm < SEG[c]["dcur"][:, None])
    say(f"  check {c}: max |dQ building-side - forward| = {np.abs(ref - C[f'{c}_dQ'].values[chk]).max():.6f}")
lon, lat = Transformer.from_crs(CRS_M, 4326, always_xy=True).transform(C.x.values, C.y.values)
C["lon"], C["lat"] = lon, lat
C.to_csv(OUT + "p7_feasible.csv", index=False)
for c in SEGS:
    say(f"{c}: max dQ {C[f'{c}_dQ'].max():,.0f}, p90 {C[f'{c}_dQ'].quantile(.9):,.0f}, median {C[f'{c}_dQ'].median():,.0f}")

# ---------- 5. teammates' candidates: feasible? payoffs base on the graph ----------
ftree = cKDTree(np.c_[C.x.values, C.y.values])
CS = C[C.strict].reset_index(drop=True)
stree = cKDTree(np.c_[CS.x.values, CS.y.values])
TM = []
for c in SEGS:
    t = pd.read_csv(F_TM_CAND.format(c))
    t["seg"] = c
    t["x"], t["y"] = to_m.transform(t.lon.values, t.lat.values)
    t["d_broad_m"], _ = ftree.query(np.c_[t.x.values, t.y.values])
    t["d_feasible_m"], j = stree.query(np.c_[t.x.values, t.y.values])
    t["near_node"] = CS.node.values[j]
    t["in_park_etc"] = [len(tree.query(shapely.points(px, py), predicate="within")) > 0 for px, py in zip(t.x, t.y)]
    t["node"], t["snap_m"] = snap(t.x.values, t.y.values)
    TM.append(t)
TM = pd.concat(TM, ignore_index=True)
TM["in_L"] = (TM.d_feasible_m <= IN_L_M) & ~TM.in_park_etc
TM["in_L_broad"] = (TM.d_broad_m <= IN_L_M) & ~TM.in_park_etc
say(f"\nteammates' candidates: {len(TM)}; feasible (a feasible point within {IN_L_M:.0f} m, not in park/water/rail): "
    f"STRICT {int(TM.in_L.sum())}, BROAD {int(TM.in_L_broad.sum())}")
for _, r in TM.iterrows():
    say(f"  {r.seg} {r['код']} {r['район']}: nearest feasible strict {r.d_feasible_m:.0f} m / broad {r.d_broad_m:.0f} m, "
        f"in park/water/rail {r.in_park_etc}, graph snap {r.snap_m:.0f} m")

# ---------- 6. our game candidates: teammates' rule on L (graph screening, 800 m spacing) ----------
OUR = []
for c in SEGS:
    chosen = []
    for col, k in PICK:
        need = len(chosen) + k
        for i in CS.sort_values(f"{c}_{col}", ascending=False).index:
            if all(np.hypot(CS.x[i] - CS.x[j], CS.y[i] - CS.y[j]) >= SPACING_M for j in chosen):
                chosen.append(i)
            if len(chosen) >= need:
                break
    o = CS.loc[chosen,["node", "x", "y", "lon", "lat", "snap_m", "district", "r_d", "srcs",
                       f"{c}_dQ", f"{c}_reach", f"{c}_unserved"]].copy()
    o["seg"] = c
    o["code"] = [f"y{i+1}" for i in range(len(o))]
    o["pick"] = sum(([col] * k for col, k in PICK), [])
    OUR.append(o)
    say(f"\n{c} our candidates (rule {PICK}, spacing {SPACING_M:.0f} m):")
    for _, r in o.iterrows():
        say(f"  {r.code} {r.district}: dQ {r[f'{c}_dQ']:,.0f}, reach {r[f'{c}_reach']:,.0f}, unserved {r[f'{c}_unserved']:,.0f}, "
            f"r_d {r.r_d:.0f}, {r.srcs} ({r.pick})")
OUR = pd.concat(OUR, ignore_index=True)

# distances for the game: teammates' 18 points (snapped as given) + our 18 + feasible node nearest to each teammates' point
Dtm = screen(TM.node.values, TM.snap_m.values)
Dour = screen(OUR.node.values, OUR.snap_m.values)
k = CS.set_index("node").loc[TM.near_node.values]
Dnear = screen(TM.near_node.values, k.snap_m.values)
np.savez_compressed(OUT + "p7_cand_dist.npz", tm=Dtm.astype(np.float32), our=Dour.astype(np.float32),
                    tm_near=Dnear.astype(np.float32), bld=np.array(b.bld_id.tolist(), dtype="U"))
TM.drop(columns=["x", "y"]).to_csv(OUT + "p7_cand_tm.csv", index=False)
OUR.to_csv(OUT + "p7_cand_our.csv", index=False)
# graph + per-segment demand arrays for 17_game.py / 18_phantom.py (no rebuild there)
np.savez_compressed(OUT + "p7_graph.npz", data=Gc.data, indices=Gc.indices, indptr=Gc.indptr, N=N, bn=bn, bsd=bsd,
                    dcur=dcur, w=wmat, **{f"Wo_{c}": SEG[c]["Wo"] for c in SEGS},
                    **{f"own_{c}": np.array(OWN[c], dtype="U") for c in SEGS})
say("\nwritten: p7_feasible.csv, p7_cand_tm.csv, p7_cand_our.csv, p7_cand_dist.npz, p7_graph.npz")
