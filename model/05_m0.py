### .venv\Scripts\python.exe model\05_m0.py
# P3. Independent M0 (MODEL §4): network Voronoi per segment on the walking graph, Q_m = sum_i D_i * p_{d(i),T_m}.
# In : New Documents/lines.ttk.csv (OSM lines, WKT) — graph by teammates' rules (code.cloude.5.R);
#      model/data/stores.csv (P2a), buildings_ttk.parquet (P2b), type_shares_base.csv (P2c base shares);
#      ARCH/cells_demand.csv (teammates' district shares incl. Басманный fill), demand_by_store.csv (their Q),
#      ARCH/stores_final.csv (their store coords, for the join), ARCH/ttk.geojson.
# Out: model/data/m0_buildings.parquet (nearest store, distance, time per segment), model/data/m0_stores.csv,
#      model/data/m0_log.txt
# BASE: stores inside TTK only (MODEL §1), no time cap, our P2c shares, distance = store snap + network + bld snap.
# Variants: CAP20 (20-min cap), STRICT (graph without access=private/no and foot=no lines), EUCL (euclid x 1.30,
#           D5 check), TM_NC (teammates' shares, inside stores, no cap -> etap4 table 4),
#           TM_20 (teammates' shares + zone stores within 1.5 km outside TTK, 20-min cap -> demand_by_store.csv).
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from pyproj import Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial import cKDTree

ARCH = "New Documents/ДАННЫЕ И МОДЕЛЬ ДЛЯ РЕБЯТ/данные/"
F_LINES = "New Documents/lines.ttk.csv"
F_STORES = "model/data/stores.csv"
F_BLD = "model/data/buildings_ttk.parquet"
F_SHARES = "model/data/type_shares_base.csv"
F_TM_CELLS = ARCH + "cells_demand.csv"
F_TM_Q = ARCH + "demand_by_store.csv"
F_TM_SHARES = ARCH + "district_cutoff_shares.csv"
F_TTK = ARCH + "ttk.geojson"
OUT = "model/data/"

CRS_M = 32637
SNAP = 0.1                       # m, node merge tolerance (teammates)
BAD = ["construction", "proposed", "platform", "street_lamp", "raceway", "bus_stop"]
SPEED = 4.5 * 1000 / 60          # m/min = 75
CAP_MIN = 20.0
OUTSIDE_M = 1500.0               # teammates: competitors within 1.5 km outside TTK
TORT = 1.30                      # teammates' euclid -> network factor
FAR_SNAP = 100.0                 # report snaps farther than this
GRID = 50.0                      # m, grid for Area_m (km2)
EPS = 1e-3                       # m, weight for zero-length virtual edges (csgraph drops explicit zeros)
SEGS = ["L", "M", "H"]
ETAP4 = {"L": 511096, "M": 461505, "H": 475611}

log = open(OUT + "m0_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")

# ---------- 1. graph ----------
def build_graph(lines):
    g = shapely.from_wkt(lines.WKT.values)
    xy, idx = shapely.get_coordinates(g, return_index=True)
    x, y = Transformer.from_crs(4326, CRS_M, always_xy=True).transform(xy[:, 0], xy[:, 1])
    same = idx[:-1] == idx[1:]
    x1, y1, x2, y2 = x[:-1][same], y[:-1][same], x[1:][same], y[1:][same]
    w = np.hypot(x2 - x1, y2 - y1)
    k1 = np.round(x1 / SNAP).astype(np.int64) * 10**9 + np.round(y1 / SNAP).astype(np.int64)
    k2 = np.round(x2 / SNAP).astype(np.int64) * 10**9 + np.round(y2 / SNAP).astype(np.int64)
    keys, inv = np.unique(np.concatenate([k1, k2]), return_inverse=True)
    u, v = inv[:len(k1)], inv[len(k1):]
    nx_, ny_ = np.zeros(len(keys)), np.zeros(len(keys))
    nx_[u], ny_[u] = x1, y1
    nx_[v], ny_[v] = x2, y2
    e = pd.DataFrame({"a": np.minimum(u, v), "b": np.maximum(u, v), "w": w})
    e = e[e.a != e.b].groupby(["a", "b"], as_index=False).w.min()     # dedupe parallel edges (csr would sum)
    n = len(keys)
    A = coo_matrix((e.w.values, (e.a.values, e.b.values)), shape=(n, n)).tocsr()
    ncomp, lab = connected_components(A, directed=False)
    big = np.bincount(lab).argmax()
    main = lab == big
    lens = e.w.values
    say(f"  lines {len(lines)}, edges {len(e)}, nodes {n}, length {lens.sum()/1000:.0f} km, components {ncomp}; "
        f"main: {main.mean()*100:.2f}% nodes, {lens[main[e.a.values]].sum()/lens.sum()*100:.2f}% length")
    return dict(A=A, e=e, x=nx_, y=ny_, main=main, n=n)

lines = pd.read_csv(F_LINES, usecols=["WKT", "highway", "access", "other_tags"])
say("lines in file:", len(lines))
walk = lines.highway.notna() & ~lines.highway.isin(BAD)
foot_no = lines.other_tags.fillna("").str.contains('"foot"=>"no"', regex=False)
priv = lines.access.isin(["private", "no"])
say("walkable by teammates' rules:", int(walk.sum()), "| of them access private/no:", int((walk & priv).sum()),
    "| foot=no:", int((walk & foot_no).sum()))
say("BASE graph (teammates' rules):")
G = build_graph(lines[walk])
say("STRICT graph (also without access=private/no and foot=no):")
GS = build_graph(lines[walk & ~priv & ~foot_no])

def snap(G, px, py):
    idm = np.flatnonzero(G["main"])
    d, j = cKDTree(np.c_[G["x"][idm], G["y"][idm]]).query(np.c_[px, py])
    return idm[j], d

# ---------- 2. stores, buildings, shares ----------
to_m = Transformer.from_crs(4326, CRS_M, always_xy=True)
st = pd.read_csv(F_STORES, dtype={"id": str})
st["in_ttk"] = st.in_ttk.astype(str) == "True"
st = st[st.segment.isin(SEGS)].copy()
st["sx"], st["sy"] = to_m.transform(st.lon.values, st.lat.values)
inside = st[st.in_ttk].reset_index(drop=True)
outside = st[~st.in_ttk & (st.dist_ttk_edge_m <= OUTSIDE_M)].reset_index(drop=True)
say(f"\nstores with segment: inside TTK {len(inside)} {inside.segment.value_counts().to_dict()}; "
    f"outside within {OUTSIDE_M:.0f} m {len(outside)} {outside.segment.value_counts().to_dict()}")

b = pd.read_parquet(F_BLD)
sh = pd.read_csv(F_SHARES)
b = b.merge(sh[["district", "p_L", "p_M", "p_H"]], on="district", how="left")
say(f"buildings {len(b)}, D {b.D.sum():,.0f}; without shares: {int(b.p_L.isna().sum())}")
tm = pd.read_csv(F_TM_CELLS, usecols=["district", "pL", "pM", "pH"]).drop_duplicates("district")
tm = tm.rename(columns={"pL": "t_L", "pM": "t_M", "pH": "t_H"})
b = b.merge(tm, on="district", how="left")
say(f"teammates' shares for {len(tm)} districts; buildings without them: {int(b.t_L.isna().sum())} "
    f"(D {b.loc[b.t_L.isna(), 'D'].sum():,.0f})")
# etap4 Python (01_подготовка.py): district_cutoff_shares.csv, districts without offers = plain mean over buildings
py = pd.read_csv(F_TM_SHARES).rename(columns={"share_low": "y_L", "share_mid": "y_M", "share_high": "y_H"})
b = b.merge(py[["district", "y_L", "y_M", "y_H"]], on="district", how="left")
say(f"etap4-python shares: buildings without district share (filled with building mean): "
    f"{int(b.y_L.isna().sum())}, D {b.loc[b.y_L.isna(), 'D'].sum():,.0f}; districts "
    f"{sorted(b.loc[b.y_L.isna(), 'district'].unique())}")
for c in SEGS:
    b[f"y_{c}"] = b[f"y_{c}"].fillna(b[f"y_{c}"].mean())
    b[f"DT_{c}"] = b.D * b[f"p_{c}"]
    b[f"DTM_{c}"] = b.D * b[f"t_{c}"].fillna(b[f"p_{c}"])
    b[f"DPY_{c}"] = b.D * b[f"y_{c}"]

# TTK grid for Area_m
ttk = gpd.read_file(F_TTK).to_crs(CRS_M).geometry.union_all()
x0, y0, x1, y1 = ttk.bounds
gx, gy = np.meshgrid(np.arange(x0, x1, GRID) + GRID / 2, np.arange(y0, y1, GRID) + GRID / 2)
gx, gy = gx.ravel(), gy.ravel()
ing = shapely.contains_xy(ttk, gx, gy)
gx, gy = gx[ing], gy[ing]
say(f"area grid: {len(gx)} points x {GRID:.0f} m = {len(gx)*GRID**2/1e6:.1f} km2 (TTK {ttk.area/1e6:.1f})")

# ---------- 3. network Voronoi ----------
def voronoi(G, stores, px_list):
    """nearest store (index into stores) + network distance for each point set; co-located stores = one source."""
    sn, sd = snap(G, stores.sx.values, stores.sy.values)
    loc = pd.Series(sn).factorize()[0]       # stores on the same graph node = one source, demand split equally
    nsrc = loc.max() + 1
    first = pd.Series(np.arange(len(stores))).groupby(loc).first().values
    n = G["n"]
    vr = np.arange(n, n + nsrc)
    vw = np.maximum(pd.Series(sd).groupby(loc).min().values, EPS)
    A = G["A"]
    Aaug = coo_matrix((np.r_[A.tocoo().data, vw], (np.r_[A.tocoo().row, vr], np.r_[A.tocoo().col, sn[first]])),
                      shape=(n + nsrc, n + nsrc)).tocsr()
    dist, _, src = dijkstra(Aaug, directed=False, indices=vr, min_only=True, return_predecessors=True)
    out = []
    for px, py in px_list:
        pn, pd_ = snap(G, px, py)
        out.append((src[pn] - n, dist[pn] + pd_, pd_))      # source id (location group), distance m, snap m
    return loc, out, sd

def assign(G, stores, wcol, cap=None, tag=""):
    """per segment: Q per store, building assignment; demand of a co-located group split equally."""
    res = {}
    Qs = pd.Series(0.0, index=stores.index)
    A_ = pd.Series(0.0, index=stores.index)
    tmed = pd.Series(np.nan, index=stores.index)
    tp90 = pd.Series(np.nan, index=stores.index)
    for c in SEGS:
        S = stores[stores.segment == c]
        loc, ((bs, bd, bsn), (gs, gd, _)), _ = voronoi(G, S, [(b.x.values, b.y.values), (gx, gy)])
        ok = np.isfinite(bd) & ((bd / SPEED <= cap) if cap else True)
        grp = pd.Series(S.index).groupby(loc).apply(list)                 # location group -> store indices
        size = grp.map(len)
        Dg = pd.Series(b[wcol + c].values * ok).groupby(bs).sum()
        Ag = pd.Series(np.isfinite(gd) * GRID**2 / 1e6).groupby(gs).sum()
        for gi, members in grp.items():
            Qs[members] = Dg.get(gi, 0.0) / size[gi]
            A_[members] = Ag.get(gi, 0.0) / size[gi]
            m = (bs == gi) & ok
            if m.any():
                w = b[wcol + c].values[m]; t = bd[m] / SPEED
                o = np.argsort(t); cw = np.cumsum(w[o]) / w.sum()
                tmed[members] = t[o][np.searchsorted(cw, 0.5)]
                tp90[members] = t[o][min(np.searchsorted(cw, 0.9), len(t) - 1)]
        first_label = np.array([grp[g][0] for g in range(len(grp))])     # grp holds store labels already
        store_of_bld = np.where(ok, first_label[bs], -1)
        res[c] = dict(store=store_of_bld, dist=bd, snap=bsn, ok=ok,
                      lost=b[wcol + c].values[~ok].sum(), tot=b[wcol + c].sum(), shared=int((size > 1).sum()))
        say(f"  {tag} {c}: stores {len(S)}, sources {loc.max()+1} (co-located groups {res[c]['shared']}), "
            f"Q {Qs[S.index].sum():,.0f} of {res[c]['tot']:,.0f}; unserved {res[c]['lost']/res[c]['tot']*100:.2f}%; "
            f"time median {np.median(bd[ok])/SPEED:.1f}, D-weighted mean "
            f"{np.average(bd[ok], weights=b[wcol+c].values[ok]+1e-12)/SPEED:.2f}, max {bd[ok].max()/SPEED:.1f} min")
    return Qs, A_, tmed, tp90, res

say("\nsnap to the main component (BASE graph):")
_, bsd = snap(G, b.x.values, b.y.values)
_, ssd = snap(G, inside.sx.values, inside.sy.values)
_, osd = snap(G, outside.sx.values, outside.sy.values)
say(f"  buildings: median {np.median(bsd):.0f} m, p90 {np.percentile(bsd,90):.0f}, max {bsd.max():.0f}; "
    f"> {FAR_SNAP:.0f} m: {int((bsd>FAR_SNAP).sum())} bld, D {b.D[bsd>FAR_SNAP].sum():,.0f} "
    f"({b.D[bsd>FAR_SNAP].sum()/b.D.sum()*100:.2f}%)")
say(f"  stores inside: median {np.median(ssd):.0f} m, p90 {np.percentile(ssd,90):.0f}, max {ssd.max():.0f}; "
    f"> {FAR_SNAP:.0f} m: {int((ssd>FAR_SNAP).sum())}; outside stores > {FAR_SNAP:.0f} m: {int((osd>FAR_SNAP).sum())}")
far = inside[ssd > FAR_SNAP]
for _, r in far.iterrows():
    say(f"    far store: {r.chain} | {r.address} | {ssd[r.name]:.0f} m")
big = b.assign(snap=bsd).sort_values("D", ascending=False).head(3)
say("  biggest buildings (P2b outliers check):",
    "; ".join(f"{r.bld_id} D={r.D:,.0f} R={r.R:,.0f} W={r.W:,.0f} snap={r.snap:.0f} m {r.district}"
              for _, r in big.iterrows()))

say("\nBASE (inside stores, no cap, our shares):")
Q, AREA, TMED, TP90, RES = assign(G, inside, "DT_", tag="BASE")
say("CAP20:")
Q20, _, _, _, R20 = assign(G, inside, "DT_", cap=CAP_MIN, tag="CAP20")
say("STRICT graph:")
QS, _, _, _, RS = assign(GS, inside, "DT_", tag="STRICT")
say("TM_NC (teammates' shares, inside stores, no cap):")
QTM, _, _, _, _ = assign(G, inside, "DTM_", tag="TM_NC")
say("TM_PY (etap4 python shares, inside stores, no cap -> etap4 table 4):")
QPY, _, _, _, _ = assign(G, inside, "DPY_", tag="TM_PY")
say("TM_20 (teammates' shares, + outside stores within 1.5 km, 20-min cap):")
both = pd.concat([inside.assign(inside_=True), outside.assign(inside_=False)], ignore_index=True)
QT20a, _, _, _, _ = assign(G, both, "DTM_", cap=CAP_MIN, tag="TM_20")
QT20 = pd.Series(QT20a[:len(inside)].values, index=inside.index)
say("  demand captured by outside stores:", {c: round(QT20a[len(inside):][both.segment[len(inside):] == c].sum())
                                              for c in SEGS})

# euclid x 1.30 (D5): nearest same-segment store by straight line
QE = pd.Series(0.0, index=inside.index)
for c in SEGS:
    S = inside[inside.segment == c]
    d, j = cKDTree(np.c_[S.sx, S.sy]).query(np.c_[b.x, b.y])
    QE[S.index] = pd.Series(b["DT_" + c].values).groupby(S.index.values[j]).sum().reindex(S.index).fillna(0).values
    agree = (S.index.values[j] == RES[c]["store"]).mean()
    say(f"  EUCL {c}: same nearest store as network for {agree*100:.1f}% buildings; "
        f"corr Q {np.corrcoef(QE[S.index], Q[S.index])[0,1]:.3f}; "
        f"median network/euclid ratio {np.median(RES[c]['dist']/np.maximum(d,1)):.2f}")

say("\nsegment totals vs etap4 table 4 (no cap):")
for c in SEGS:
    m = inside.segment == c
    say(f"  {c}: BASE {Q[m].sum():,.0f} | TM_PY {QPY[m].sum():,.0f} | etap4 {ETAP4[c]:,} | "
        f"TM_PY - etap4 {QPY[m].sum()-ETAP4[c]:+,.0f} ({(QPY[m].sum()/ETAP4[c]-1)*100:+.2f}%) | "
        f"TM_NC (cells shares) {QTM[m].sum():,.0f} | BASE - etap4 {(Q[m].sum()/ETAP4[c]-1)*100:+.1f}%")

# ---------- 4. join teammates' per-store Q (IDs lost precision -> chain + address, same 2GIS source) ----------
tq = pd.read_csv(F_TM_Q, dtype={"ID": str})
tq.columns = ["ID", "chain", "group_tm", "cat", "inside", "address", "Q_tm", "cells", "area_ha", "t_med_tm",
              "t_p90_tm", "t_max_tm", "revenue_tm"]
tqa = tq.groupby(["chain", "address"], as_index=False).agg(Q_tm=("Q_tm", "mean"), n_tm=("Q_tm", "size"))
inside = inside.merge(tqa, on=["chain", "address"], how="left")
say(f"\nteammates' demand_by_store: {len(tq)} rows (sum {tq.Q_tm.sum():,.0f}); joined by chain+address: "
    f"{int(inside.Q_tm.notna().sum())} of {len(inside)}; duplicate chain+address pairs (mean of theirs used): "
    f"{int((inside.n_tm > 1).sum())}")
inside["tm_match_m"] = np.where(inside.Q_tm.notna(), 0.0, np.nan)

inside["Q"] = Q; inside["area_km2"] = AREA; inside["t_med"] = TMED; inside["t_p90"] = TP90
inside["Q_cap20"] = Q20; inside["Q_strict"] = QS; inside["Q_tm_nc"] = QTM; inside["Q_tm20"] = QT20; inside["Q_py"] = QPY
inside["Q_eucl"] = QE
inside["s"] = inside.Q / b.D.sum()
ok = inside.tm_match_m < 40
say("\nper-store correlation with teammates' demand_by_store (matched < 40 m):")
for c in SEGS + ["all"]:
    m = ok & ((inside.segment == c) if c != "all" else True)
    say(f"  {c}: n {int(m.sum())}; corr BASE {np.corrcoef(inside.Q[m], inside.Q_tm[m])[0,1]:.3f}; "
        f"corr TM_20 (replication) {np.corrcoef(inside.Q_tm20[m], inside.Q_tm[m])[0,1]:.3f}; "
        f"median |TM_20 - theirs| {np.median(np.abs(inside.Q_tm20[m]-inside.Q_tm[m])):.0f}")
say("  corr BASE vs CAP20 / STRICT / EUCL (all):",
    f"{np.corrcoef(inside.Q, inside.Q_cap20)[0,1]:.4f} / {np.corrcoef(inside.Q, inside.Q_strict)[0,1]:.3f} / "
    f"{np.corrcoef(inside.Q, inside.Q_eucl)[0,1]:.3f}")
inside["diff_tm"] = inside.Q - inside.Q_tm
inside["diff_rep"] = inside.Q_tm20 - inside.Q_tm
say("\n10 biggest |BASE - theirs| (matched):")
for _, r in inside[ok].reindex(inside[ok].diff_tm.abs().sort_values(ascending=False).index).head(10).iterrows():
    say(f"  {r.segment} {r.chain} | {r.address} | BASE {r.Q:,.0f} | theirs {r.Q_tm:,.0f} | TM_20 {r.Q_tm20:,.0f} | "
        f"TM_NC {r.Q_tm_nc:,.0f} | dist_edge {r.dist_ttk_edge_m:.0f} m | area {r.area_km2:.2f} km2")
say("\n10 biggest |TM_20 replication - theirs| (matched):")
for _, r in inside[ok].reindex(inside[ok].diff_rep.abs().sort_values(ascending=False).index).head(10).iterrows():
    say(f"  {r.segment} {r.chain} | {r.address} | TM_20 {r.Q_tm20:,.0f} | theirs {r.Q_tm:,.0f} | "
        f"match {r.tm_match_m:.0f} m | dist_edge {r.dist_ttk_edge_m:.0f} m")

say("\nBASE per-store Q by segment (mean / median / min / max), stores with Q = 0:")
for c in SEGS:
    q = inside.Q[inside.segment == c]
    say(f"  {c}: {q.mean():,.0f} / {q.median():,.0f} / {q.min():,.0f} / {q.max():,.0f}; zero {int((q==0).sum())}")
say("BASE Q by chain:")
say(inside.groupby(["segment", "chain"]).agg(n=("Q", "size"), Q=("Q", "sum"), Q_mean=("Q", "mean"),
                                            area=("area_km2", "mean"), t_med=("t_med", "median"))
    .round(1).to_string())
for c in SEGS:
    t = RES[c]["dist"] / SPEED
    o = np.argsort(-t)[:3]
    say(f"  slowest buildings {c}:", "; ".join(f"{b.bld_id[i]} {b.district[i]} t={t[i]:.1f} min D={b.D[i]:.0f} "
                                               f"snap={bsd[i]:.0f} m" for i in o),
        f"| D beyond 20 min: {b['DT_'+c].values[t > CAP_MIN].sum():,.0f}")
zq = inside[inside.Q == 0]
for _, r in zq.iterrows():
    say(f"  Q=0 store: {r.segment} {r.chain} | {r.address} | area {r.area_km2:.3f} km2")

# ---------- 5. write ----------
cols = ["id", "chain", "format", "segment", "address", "lat", "lon", "district", "dist_ttk_edge_m", "Q", "s",
        "area_km2", "t_med", "t_p90", "Q_cap20", "Q_strict", "Q_eucl", "Q_py", "Q_tm_nc", "Q_tm20", "Q_tm"]
inside[cols].to_csv(OUT + "m0_stores.csv", index=False)
ob = b[["bld_id", "district", "x", "y", "D"]].copy()
ob["snap_m"] = bsd
for c in SEGS:
    ob[f"store_{c}"] = np.where(RES[c]["store"] >= 0, inside.id.reindex(RES[c]["store"]).values, None)
    ob[f"dist_{c}"] = RES[c]["dist"]
    ob[f"t_{c}"] = RES[c]["dist"] / SPEED
    ob[f"Q_{c}"] = b["DT_" + c].values
ob.to_parquet(OUT + "m0_buildings.parquet", index=False)
say("\nwritten: m0_stores.csv", len(inside), "| m0_buildings.parquet", len(ob))
log.close()
