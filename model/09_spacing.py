### .venv\Scripts\python.exe model\09_spacing.py
# P4c. Does the observed placement fit M0? M0: stores compete only within their type -> a store gains Area by moving away
# from same-type stores, not from other types. Test on the walking graph (MODEL §4): nearest-neighbour (NN) distance to a
# same-type store vs a permutation null that shuffles type labels over the SAME 538 locations (controls for geography of
# demand and for where retail space exists). Second test inside a type: NN to own chain vs other chains (E4 cannibalisation).
# In : New Documents/lines.ttk.csv (graph, teammates' rules as in 05_m0.py), model/data/m0_stores.csv
# Out: model/data/spacing_stores.csv (NN distances per store), model/data/spacing_log.txt
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial import cKDTree

F_LINES = "New Documents/lines.ttk.csv"
F_ST = "model/data/m0_stores.csv"
OUT = "model/data/"
CRS_M = 32637
SNAP = 0.1
BAD = ["construction", "proposed", "platform", "street_lamp", "raceway", "bus_stop"]
NPERM = 2000
SEED = 1
SEGS = ["L", "M", "H"]

log = open(OUT + "spacing_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")

# ---------- graph (copy of 05_m0.py build_graph, base rules) ----------
lines = pd.read_csv(F_LINES, usecols=["WKT", "highway"])
lines = lines[lines.highway.notna() & ~lines.highway.isin(BAD)]
g = shapely.from_wkt(lines.WKT.values)
xy, idx = shapely.get_coordinates(g, return_index=True)
tr = Transformer.from_crs(4326, CRS_M, always_xy=True)
x, y = tr.transform(xy[:, 0], xy[:, 1])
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
e = e[e.a != e.b].groupby(["a", "b"], as_index=False).w.min()
n = len(keys)
A = coo_matrix((e.w.values, (e.a.values, e.b.values)), shape=(n, n)).tocsr()
_, lab = connected_components(A, directed=False)
main = lab == np.bincount(lab).argmax()
say(f"graph: {len(lines)} lines, {n} nodes, main component {main.mean()*100:.1f}% nodes")

st = pd.read_csv(F_ST, dtype={"id": str})
sx, sy = tr.transform(st.lon.values, st.lat.values)
idm = np.flatnonzero(main)
sd, j = cKDTree(np.c_[nx_[idm], ny_[idm]]).query(np.c_[sx, sy])
node = idm[j]
un, pos = np.unique(node, return_inverse=True)
Dn = dijkstra(A, directed=False, indices=un)[:, un]                      # node x node
DM = Dn[pos][:, pos] + sd[:, None] + sd[None, :]                         # store x store, m (snap both ends)
np.fill_diagonal(DM, np.inf)
assert np.isfinite(DM[~np.eye(len(st), dtype=bool)]).all()
say(f"stores {len(st)}, unique graph nodes {len(un)}")

seg = st.segment.values
chain = st.chain.values

def nn_by_label(D, labels, cats):
    """mean over stores of category c of NN distance to another store of the same category"""
    out = {}
    for c in cats:
        m = labels == c
        out[c] = np.median(D[np.ix_(m, m)].min(axis=1))
    return out

def nn_cross(D, labels, a, b):
    ma, mb = labels == a, labels == b
    return np.median(D[np.ix_(ma, mb)].min(axis=1))

rng = np.random.default_rng(SEED)
obs = nn_by_label(DM, seg, SEGS)
obs_x = {(a, b): nn_cross(DM, seg, a, b) for a in SEGS for b in SEGS if a != b}
perm, perm_x = {c: [] for c in SEGS}, {k: [] for k in obs_x}
for _ in range(NPERM):
    p = rng.permutation(seg)
    r = nn_by_label(DM, p, SEGS)
    for c in SEGS:
        perm[c].append(r[c])
    for (a, b) in obs_x:
        perm_x[(a, b)].append(nn_cross(DM, p, a, b))

say(f"\nTEST 1: median NN walking distance to a SAME-type store, m (null: {NPERM} permutations of type labels)")
for c in SEGS:
    pc = np.array(perm[c])
    say(f"  {c}: observed {obs[c]:.0f} | null median {np.median(pc):.0f} [5%-95%: {np.quantile(pc,.05):.0f}-{np.quantile(pc,.95):.0f}] "
        f"| ratio {obs[c]/np.median(pc):.2f} | p(null >= obs) {np.mean(pc >= obs[c]):.3f}")
say("  cross-type: median NN distance from a type-a store to the nearest type-b store")
for (a, b), o in obs_x.items():
    pc = np.array(perm_x[(a, b)])
    say(f"  {a}->{b}: observed {o:.0f} | null median {np.median(pc):.0f} | ratio {o/np.median(pc):.2f} | "
        f"p(null <= obs) {np.mean(pc <= o):.3f} (small p = attraction)")

# TEST 2 inside a type: own chain vs rival chains (permute chain labels within the type)
say(f"\nTEST 2: inside a type, median NN distance to an OWN-chain store (null: chain labels permuted within type)")
rows = []
for c in SEGS:
    m = np.flatnonzero(seg == c)
    Dc = DM[np.ix_(m, m)]
    ch = chain[m]
    cats = [k for k in pd.unique(ch) if (ch == k).sum() >= 5]
    o = nn_by_label(Dc, ch, cats)
    pr = {k: [] for k in cats}
    for _ in range(NPERM):
        p = rng.permutation(ch)
        r = nn_by_label(Dc, p, cats)
        for k in cats:
            pr[k].append(r[k])
    for k in cats:
        pk = np.array(pr[k])
        say(f"  {c} {k} (n={(ch==k).sum()}): observed {o[k]:.0f} | null {np.median(pk):.0f} | ratio {o[k]/np.median(pk):.2f} "
            f"| p(null >= obs) {np.mean(pk >= o[k]):.3f}")

# per-store output
out = st[["id", "chain", "format", "segment", "district"]].copy()
for c in SEGS:
    mc = seg == c
    out[f"nn_{c}_m"] = DM[:, mc].min(axis=1)
own = np.array([DM[i, (chain == chain[i])].min() for i in range(len(st))])
out["nn_own_chain_m"] = own
out.to_csv(OUT + "spacing_stores.csv", index=False)
say("\nwrote spacing_stores.csv")
log.close()
