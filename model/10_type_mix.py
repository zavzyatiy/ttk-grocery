### .venv\Scripts\python.exe model\10_type_mix.py
# P5a. Consumer-type mix of every store's Area (input for C0 / E1 calibration, MODEL §5).
# For store m of type c: A_{m,t} = sum_{i in Area_m} D_i * p_{d(i)}(t), t in {L, M, H}  (Area = network Voronoi of type c).
# M0 demand Q_m = A_{m,T_m}; E1 demand Q_m = sum_t s_{t,T_m} * A_{m,t}.
# Variants: BASE  — stores inside TTK only (MODEL §1), same graph / snapping / co-location split as model/05_m0.py;
#           E6    — + chain stores outside TTK within OUT_M of the ring compete for TTK buildings (owner idea, MODEL §5 E6);
#                   demand that goes to outside stores is lost to the inside ones (outside stores are not fitted).
# In : New Documents/lines.ttk.csv, model/data/stores.csv, buildings_ttk.parquet, type_shares_base.csv, m0_stores.csv (check)
# Out: model/data/calib_Amt.csv (id, variant, A_t, A_R_t residents, A_W_t workers; A_t = A_R_t + 0.3 A_W_t), model/data/calib_Amt_log.txt
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial import cKDTree

F_LINES = "New Documents/lines.ttk.csv"
F_STORES = "model/data/stores.csv"
F_BLD = "model/data/buildings_ttk.parquet"
F_SHARES = "model/data/type_shares_base.csv"
F_M0 = "model/data/m0_stores.csv"
OUT = "model/data/"
CRS_M = 32637
SNAP = 0.1
BAD = ["construction", "proposed", "platform", "street_lamp", "raceway", "bus_stop"]
EPS = 1e-3
SEGS = ["L", "M", "H"]
OUT_M = [1500.0, 3000.0]     # E6: outside stores within this distance of the ring (teammates used 1.5 km)

log = open(OUT + "calib_Amt_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")

# ---------- graph (copy of model/05_m0.py, BASE rules) ----------
lines = pd.read_csv(F_LINES, usecols=["WKT", "highway"])
lines = lines[lines.highway.notna() & ~lines.highway.isin(BAD)]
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
NX, NY = np.zeros(len(keys)), np.zeros(len(keys))
NX[u], NY[u] = x1, y1
NX[v], NY[v] = x2, y2
e = pd.DataFrame({"a": np.minimum(u, v), "b": np.maximum(u, v), "w": w})
e = e[e.a != e.b].groupby(["a", "b"], as_index=False).w.min()
N = len(keys)
A = coo_matrix((e.w.values, (e.a.values, e.b.values)), shape=(N, N)).tocoo()
_, lab = connected_components(A.tocsr(), directed=False)
MAIN = np.flatnonzero(lab == np.bincount(lab).argmax())
TREE = cKDTree(np.c_[NX[MAIN], NY[MAIN]])
say(f"graph: lines {len(lines)}, nodes {N}, edges {len(e)}; main component nodes {len(MAIN)}; "
    f"node bbox x {NX[MAIN].min():.0f}..{NX[MAIN].max():.0f}, y {NY[MAIN].min():.0f}..{NY[MAIN].max():.0f}")

def snap(px, py):
    d, j = TREE.query(np.c_[px, py])
    return MAIN[j], d

def voronoi(sx, sy, bx, by):
    sn, sd = snap(sx, sy)
    loc = pd.Series(sn).factorize()[0]
    nsrc = loc.max() + 1
    first = pd.Series(np.arange(len(sx))).groupby(loc).first().values
    vr = np.arange(N, N + nsrc)
    vw = np.maximum(pd.Series(sd).groupby(loc).min().values, EPS)
    Aaug = coo_matrix((np.r_[A.data, vw], (np.r_[A.row, vr], np.r_[A.col, sn[first]])),
                      shape=(N + nsrc, N + nsrc)).tocsr()
    dist, _, src = dijkstra(Aaug, directed=False, indices=vr, min_only=True, return_predecessors=True)
    pn, pd_ = snap(bx, by)
    return loc, src[pn] - N, dist[pn] + pd_, sd

# ---------- data ----------
to_m = Transformer.from_crs(4326, CRS_M, always_xy=True)
st = pd.read_csv(F_STORES, dtype={"id": str})
st["in_ttk"] = st.in_ttk.astype(str) == "True"
st = st[st.segment.isin(SEGS)].copy()
st["sx"], st["sy"] = to_m.transform(st.lon.values, st.lat.values)
b = pd.read_parquet(F_BLD).merge(pd.read_csv(F_SHARES)[["district", "p_L", "p_M", "p_H"]], on="district", how="left")
assert b.p_L.notna().all()
W = {t: (b.D * b[f"p_{t}"]).values for t in SEGS}
WR = {t: (b.R * b[f"p_{t}"]).values for t in SEGS}      # residents only -> A_R_t (Voronoi does not depend on weights,
WW = {t: (b.W * b[f"p_{t}"]).values for t in SEGS}      # so A_t(kappa) = A_R_t + kappa * A_W_t for any worker weight)
say(f"buildings {len(b)}, D {b.D.sum():,.0f}; type masses " + ", ".join(f"{t} {W[t].sum():,.0f}" for t in SEGS))

def type_mix(stores, tag):
    """A_{m,t} for every store in `stores` (rows aligned), co-located group = one source, split equally."""
    out = pd.DataFrame(0.0, index=stores.index, columns=[f"{p}_{t}" for p in ["A", "A_R", "A_W"] for t in SEGS])
    for c in SEGS:
        S = stores[stores.segment == c]
        loc, bs, bd, sd = voronoi(S.sx.values, S.sy.values, b.x.values, b.y.values)
        assert np.isfinite(bd).all()
        size = np.bincount(loc)
        for t in SEGS:
            Dg = np.bincount(bs, weights=W[t], minlength=len(size))
            out.loc[S.index, f"A_{t}"] = Dg[loc] / size[loc]
            out.loc[S.index, f"A_R_{t}"] = np.bincount(bs, weights=WR[t], minlength=len(size))[loc] / size[loc]
            out.loc[S.index, f"A_W_{t}"] = np.bincount(bs, weights=WW[t], minlength=len(size))[loc] / size[loc]
        ins = S.in_ttk.values
        say(f"  {tag} {c}: stores {len(S)} (outside {int((~ins).sum())}, their snap median "
            f"{np.median(sd[~ins]) if (~ins).any() else 0:.0f} m), own-type mass to inside stores "
            f"{out.loc[S.index[ins], f'A_{c}'].sum():,.0f} of {W[c].sum():,.0f}")
    return out

inside = st[st.in_ttk]
say("\nBASE (inside stores only):")
base = type_mix(inside, "BASE")
m0 = pd.read_csv(F_M0, dtype={"id": str}).set_index("id")
chk = pd.Series([base.loc[i, f"A_{s}"] for i, s in zip(inside.index, inside.segment)], index=inside.id.values)
dif = (chk - m0.Q.reindex(chk.index)).abs()
say(f"check vs m0_stores.csv Q (A_own-type): max |diff| {dif.max():.4f}, corr {np.corrcoef(chk, m0.Q.reindex(chk.index))[0,1]:.6f}")
res = [inside[["id", "chain", "format", "segment", "area_m2", "dist_ttk_edge_m"]].assign(variant="BASE").join(base)]

for om in OUT_M:
    both = st[st.in_ttk | (st.dist_ttk_edge_m <= om)]
    tag = f"E6_{int(om)}"
    say(f"\n{tag} (+ outside stores within {om:.0f} m: {int((~both.in_ttk).sum())} "
        f"{both[~both.in_ttk].segment.value_counts().to_dict()}):")
    mix = type_mix(both, tag)
    lost = {c: mix.loc[both.index[(~both.in_ttk) & (both.segment == c)], f"A_{c}"].sum() / W[c].sum() for c in SEGS}
    say(f"  share of own-type mass captured by outside stores: " + ", ".join(f"{c} {v*100:.1f}%" for c, v in lost.items()))
    keep = both.in_ttk.values
    res.append(both[keep][["id", "chain", "format", "segment", "area_m2", "dist_ttk_edge_m"]].assign(variant=tag)
               .join(mix[keep]))

R = pd.concat(res, ignore_index=True)
R["Q_m0"] = [r[f"A_{r.segment}"] for _, r in R.iterrows()]
k = 0.3
say(f"check A = A_R + 0.3 A_W: max |diff| {max((R[f'A_{t}'] - R[f'A_R_{t}'] - k * R[f'A_W_{t}']).abs().max() for t in SEGS):.6f}")
R.to_csv(OUT + "calib_Amt.csv", index=False)
say("\nper type of store: share of each consumer type in its Area mass (BASE)")
B = R[R.variant == "BASE"]
for c in SEGS:
    s = B[B.segment == c][[f"A_{t}" for t in SEGS]].sum()
    say(f"  {c} stores: " + ", ".join(f"{t} {v/s.sum():.3f}" for t, v in s.items()))
say("per format: consumer-type composition of Area (BASE) -> identification of E1 within a store type")
fm = B.groupby(["segment", "format"])[[f"A_{t}" for t in SEGS]].sum()
fm = fm.div(fm.sum(axis=1), axis=0).round(3)
say(fm.to_string())
E = R.pivot_table(index="id", columns="variant", values="Q_m0")
say("\nE6 vs BASE, own-type demand of inside stores: " + ", ".join(
    f"{v}: total {E[v].sum()/E['BASE'].sum():.3f}, corr {np.corrcoef(E[v], E['BASE'])[0,1]:.3f}, "
    f"stores losing >20% {int((E[v] < 0.8*E['BASE']).sum())}" for v in E.columns if v != "BASE"))
log.close()
