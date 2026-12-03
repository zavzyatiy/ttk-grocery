### .venv\Scripts\python.exe model\19c_listings_game.py
# P7d priority 1 (owner 2026-11-30): robustness of the P7 recommendations on REAL vacant premises (Cian, P7c), variant B
# of the entry cost F = rate(listing) x format area.
#  a) every recommended point of P7 (best replies p7_br.csv, equilibria p7_full_eq.csv / p7_exit_eq.csv): nearest
#     listing with area >= format area (walking graph), its rate vs the district rate r_d;
#  b) strategy set L_B(format) = graph nodes with at least one listing inside TTK with area >= format area (variant:
#     street level only); rent = cheapest fitting listing rate x format area (listed rate = base, net of VAT = check);
#     best replies (level 1) and the games with exit (L, H exact reaction functions; M best-response dynamics) with the
#     same model code (model/p7_dynlib.py = copy of p7_exitlib.py), cache built here for the listing points.
# In : model/data/p7_listings.csv (P7c), p7_graph.npz, p7_feasible.csv, calib_dist.npz, stores.csv, p7_br.csv,
#      p7_full_eq.csv, p7_exit_eq.csv; New Documents/lines.ttk.csv (graph rebuilt exactly as 16_candidates.py for node xy)
# Out: model/data/p7_dyn_pts_<tag>.csv, p7_dyn_cache_<tag>.npz, p7_lst_near.csv, p7_lst_br.csv, p7_lst_eq.csv,
#      p7_lst_log.txt
import os
os.environ["PYTHONPATH"] = os.path.abspath("model")      # before the first worker starts
import time
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from joblib import Parallel, delayed
import p7_dynlib as L_

OUT = "model/data/"
F_LINES = "New Documents/lines.ttk.csv"
CRS_M, SNAP = 32637, 0.1
BAD = ["construction", "proposed", "platform", "street_lamp", "raceway", "bus_stop"]
MAX_SNAP_M = 150.0
LIM_M = 5000.0                    # point -> building distances kept up to the calib_dist cap
NEAR_LIM_M = 3000.0               # part a: search radius for the nearest fitting listing
N_JOBS = 4
SEGS, PLAYERS, TIE_M = L_.SEGS, L_.PLAYERS, L_.TIE_M
TAGS = {"lst_all": "all listings inside TTK", "lst_street": "street level / basement only"}
RUNS = [("lst_all", "listed", ["DIAG", "C0", "DIAG_m12"]),        # base
        ("lst_all", "novat", ["DIAG"]),                            # rate net of VAT
        ("lst_street", "listed", ["DIAG"])]                        # street level only
FMTS = sorted({f for c in SEGS for _, f in PLAYERS[c]})

log = open(OUT + "p7_lst_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

# ---------- 1. walking graph, rebuilt exactly as 16_candidates.py (node coordinates are not stored in p7_graph) ----------
to_m = Transformer.from_crs(4326, CRS_M, always_xy=True)
lines = pd.read_csv(F_LINES, usecols=["WKT", "highway"])
lines = lines[lines.highway.notna() & ~lines.highway.isin(BAD)]
gg = shapely.from_wkt(lines.WKT.values)
xy, idx = shapely.get_coordinates(gg, return_index=True)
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
g = L_.g
same_graph = (N == L_.N) and (G.nnz == len(g["data"])) and np.allclose(np.sort(G.data), np.sort(g["data"]))
say(f"graph rebuilt: nodes {N}, edges {G.nnz}; identical to p7_graph.npz: {same_graph}")
assert same_graph
GD, GI, GP = g["data"], g["indices"], g["indptr"]

# ---------- 2. listings -> graph nodes ----------
Lst = pd.read_csv(OUT + "p7_listings.csv")
n0 = len(Lst)
Lst = Lst[Lst.in_ttk]; n1 = len(Lst)
Lst = Lst[~Lst.rate_outlier]; n2 = len(Lst)
Lst["x"], Lst["y"] = to_m.transform(Lst.lng.values, Lst.lat.values)
Lst["node"], Lst["snap_m"] = snap(Lst.x.values, Lst.y.values)
Lst = Lst[Lst.snap_m <= MAX_SNAP_M].reset_index(drop=True); n3 = len(Lst)
say(f"listings {n0} -> inside TTK {n1} -> rate not an outlier {n2} -> within {MAX_SNAP_M:.0f} m of the graph {n3} "
    f"({Lst.node.nunique()} graph nodes; snap median {Lst.snap_m.median():.0f} m)")
ftree = cKDTree(np.c_[L_.C_STRICT.x.values, L_.C_STRICT.y.values])          # district + r_d of the nearest strict point
_, jn = ftree.query(np.c_[Lst.x.values, Lst.y.values])
Lst["district_m"] = L_.C_STRICT.district.values[jn]; Lst["r_d"] = L_.C_STRICT.r_d.values[jn]
for f in FMTS:
    q = Lst[Lst.total_area >= L_.AREA[f]]
    say(f"  {f:14s} area >= {L_.AREA[f]:5.0f} m2: listings {len(q):4d} ({q.node.nunique()} nodes), street level "
        f"{int(q.street_level.sum())}; rate listed median {q.rate_listed.median():.0f}, net of VAT "
        f"{q.rate_novat.median():.0f}, district r_d median {q.r_d.median():.0f} RUB/m2/month")

def dists_from(nodes, snaps, lim):
    """walking distance from points (graph node + snap) to every building, inf beyond lim; joblib over point chunks"""
    def chunk(nd, sn, GD, GI, GP, n, bn, bsd, lim):
        import numpy as np
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra
        G_ = csr_matrix((GD, GI, GP), shape=(n, n))
        dd = dijkstra(G_, directed=False, indices=nd, limit=lim)
        Dm = (dd[:, bn] + sn[:, None] + bsd[None, :]).astype(np.float32)
        Dm[Dm > lim] = np.inf
        return Dm
    parts = np.array_split(np.arange(len(nodes)), max(1, min(len(nodes), N_JOBS * 4)))
    res = Parallel(n_jobs=N_JOBS)(delayed(chunk)(nodes[p], snaps[p], GD, GI, GP, N, L_.bn, L_.bsd, lim) for p in parts)
    return np.vstack(res)

def node_dists(src, dst, lim):
    from scipy.sparse.csgraph import dijkstra
    dd = dijkstra(G, directed=False, indices=src, limit=lim)
    return dd[:, dst]

# ---------- 3. a) nearest fitting listing for every recommended point of P7 ----------
say("\n=== a) recommended points of P7 -> nearest listing with area >= format area ===")
br = pd.read_csv(OUT + "p7_br.csv")
br = br[br.L == "strict"]
rec = [dict(src="BR " + r.model, seg=r.seg, owner=r.owner, format=r.format, node=int(r.node), district=r.district)
       for r in br.itertuples()]
fe = pd.read_csv(OUT + "p7_full_eq.csv")
ndist = L_.C_STRICT.set_index("node").district.to_dict()
for r in fe.itertuples():
    for o, f in PLAYERS[r.seg]:
        nd_ = fe.loc[r.Index, o] if o in fe.columns else np.nan
        if pd.notna(nd_) and nd_ >= 0:
            rec.append(dict(src="EQ " + r.model, seg=r.seg, owner=o, format=f, node=int(nd_), district=ndist.get(int(nd_))))
xe = pd.read_csv(OUT + "p7_exit_eq.csv")
for r in xe.itertuples():
    if not isinstance(r.profile, str) or r.n_found == 0:
        continue
    for part in r.profile.split("; "):
        o, act = part.split(": ", 1)
        if act.startswith("open "):
            dname = act[5:]
            f = dict(PLAYERS[r.seg])[o]
            hit = [x for x in rec if x["owner"] == o and x["format"] == f and x["district"] == dname]
            rec.append(dict(src="EQX " + r.model, seg=r.seg, owner=o, format=f,
                            node=hit[0]["node"] if hit else -1, district=dname))
R = pd.DataFrame(rec)
R = R[R.node >= 0].groupby(["seg", "owner", "format", "node", "district"], as_index=False).src.agg(lambda s: ", ".join(sorted(set(s))))
say(f"recommended (point, format) pairs: {len(R)} (from p7_br strict, p7_full_eq, p7_exit_eq)")
lnodes = Lst.node.values
DN = node_dists(R.node.values, lnodes, NEAR_LIM_M) + Lst.snap_m.values[None, :]
fx = L_.C_STRICT.set_index("node")
rows = []
for i, r in enumerate(R.itertuples()):
    a = L_.AREA[r.format]
    rd = float(fx.r_d[r.node])
    out = dict(seg=r.seg, owner=r.owner, format=r.format, area=a, node=r.node, district=r.district, src=r.src, r_d=rd)
    for lab_, msk in [("", Lst.total_area.values >= a), ("street_", (Lst.total_area.values >= a) & Lst.street_level.values)]:
        d = np.where(msk, DN[i], np.inf)
        j = int(np.argmin(d))
        ok = np.isfinite(d[j])
        out.update({f"{lab_}dist_m": d[j] if ok else np.nan, f"{lab_}listing_id": Lst.id[j] if ok else np.nan,
                    f"{lab_}area": Lst.total_area[j] if ok else np.nan,
                    f"{lab_}rate_listed": Lst.rate_listed[j] if ok else np.nan,
                    f"{lab_}rate_novat": Lst.rate_novat[j] if ok else np.nan,
                    f"{lab_}n_500": int((d <= 500).sum()), f"{lab_}n_1000": int((d <= 1000).sum())})
    out["ratio_listed_rd"] = out["rate_listed"] / rd if pd.notna(out["rate_listed"]) else np.nan
    out["ratio_novat_rd"] = out["rate_novat"] / rd if pd.notna(out["rate_novat"]) else np.nan
    rows.append(out)
NEAR = pd.DataFrame(rows)
NEAR.to_csv(OUT + "p7_lst_near.csv", index=False)
for r in NEAR.itertuples():
    say(f"  {r.seg} {r.format:13s} {r.district:24s} [{r.src}]: nearest fitting listing {r.dist_m:6.0f} m "
        f"({r.area:.0f} m2, {r.rate_listed:.0f} / r_d {r.r_d:.0f} = {r.ratio_listed_rd:.2f}), within 500 m {r.n_500}, "
        f"1 km {r.n_1000}; street level {r.street_dist_m:.0f} m")
say(f"  summary: median distance {NEAR.dist_m.median():.0f} m, within 500 m {int((NEAR.dist_m <= 500).sum())} / {len(NEAR)}, "
    f"none within {NEAR_LIM_M:.0f} m {int(NEAR.dist_m.isna().sum())}; rate / r_d median {NEAR.ratio_listed_rd.median():.2f} "
    f"(net of VAT {NEAR.ratio_novat_rd.median():.2f})")

# ---------- 4. b) listing point sets + caches (same structure as p7_exit_cache.npz) ----------
rad = L_.DCUR.max(0)
for tag in TAGS:
    t0 = time.time()
    q = Lst if tag == "lst_all" else Lst[Lst.street_level]
    P = q.sort_values("snap_m").groupby("node", as_index=False).agg(snap_m=("snap_m", "first"), x=("x", "first"),
                                                                     y=("y", "first"), lon=("lng", "first"),
                                                                     lat=("lat", "first"), district=("district_m", "first"),
                                                                     r_d=("r_d", "first"), n_list=("id", "size"))
    for f in FMTS:
        fit = q[q.total_area >= L_.AREA[f]]
        P[f"listed_{f}"] = P.node.map(fit.groupby("node").rate_listed.min())
        P[f"novat_{f}"] = P.node.map(fit.groupby("node").rate_novat.min())
        P[f"lid_{f}"] = P.node.map(fit.sort_values("rate_listed").groupby("node").id.first())
    P = P[P[[f"listed_{f}" for f in FMTS]].notna().any(axis=1)].reset_index(drop=True)
    P.to_csv(OUT + f"p7_dyn_pts_{tag}.csv", index=False)
    Dm = dists_from(P.node.values, P.snap_m.values, LIM_M)                  # points x buildings
    k_, r_ = np.nonzero(Dm < rad[None, :])
    PR, PC, PD = r_, k_, Dm[k_, r_].astype(float)
    o_ = np.lexsort((PR, PC)); PR, PC, PD = PR[o_], PC[o_], PD[o_]
    CPTR = np.searchsorted(PC, np.arange(len(P) + 1))
    AFF, SR, SK, SD, APTR, SPTR = [], [], [], [], [0], [0]
    segidx = {c: i for i, c in enumerate(SEGS)}
    for j in range(len(L_.S)):
        c = L_.S.segment[j]; ci = segidx[c]
        aff = np.flatnonzero(L_.DIST[:, j] <= L_.DCUR[ci] + TIE_M)
        if len(aff):
            cols = L_.SEGCOL[c][L_.SEGCOL[c] != j]
            nd = L_.DIST[aff][:, cols].astype(float).min(1)
            kk, rr = np.nonzero(Dm[:, aff] < nd[None, :])
            SR.append(rr); SK.append(kk); SD.append(Dm[kk, aff[rr]].astype(float))
        AFF.append(aff); APTR.append(APTR[-1] + len(aff)); SPTR.append(SPTR[-1] + (len(SR[-1]) if len(aff) else 0))
    cat_ = lambda a, dt: np.concatenate(a).astype(dt) if a else np.zeros(0, dt)
    np.savez(OUT + f"p7_dyn_cache_{tag}.npz", PR=PR, PC=PC, PD=PD, CPTR=CPTR, APTR=np.array(APTR), SPTR=np.array(SPTR),
             AFF=cat_(AFF, np.int64), SR=cat_(SR, np.int64), SK=cat_(SK, np.int64), SD=cat_(SD, float))
    say(f"\npoint set {tag} ({TAGS[tag]}): {len(P)} nodes; per format allowed: "
        + ", ".join(f"{f} {int(P[f'listed_{f}'].notna().sum())}" for f in FMTS)
        + f"; cache {len(PR):,} pairs, per-store lists {SPTR[-1]:,} pairs ({time.time()-t0:.0f} s)")
    del Dm

# ---------- 5. b) best replies and games on the listing points ----------
strict_br = br.set_index(["model", "owner", "format"])
xe_ = xe.copy()
BR, EQ = [], []
for tag, rate, models in RUNS:
    L_.ensure(tag, rate)
    P = L_.C
    say(f"\n=== {tag} / rate {rate}: {L_.K} points ===")
    for mdl in models:
        for c in SEGS:
            ci = SEGS.index(c)
            res = Parallel(n_jobs=N_JOBS)(delayed(L_.br_chunk)(c, p, mdl, tag, rate) for p in range(len(PLAYERS[c])))
            for p, (bs, bv, gv, cv, cols) in enumerate(res):
                o, f = PLAYERS[c][p]
                ko = int(np.argmax(gv))
                sb = strict_br.loc[(mdl, o, f)] if (mdl, o, f) in strict_br.index else None
                row = dict(tag=tag, rate=rate, model=mdl, seg=c, owner=o, format=f, n_points=int(L_.ELIG[f].sum()),
                           n_profitable=int((gv > 0).sum()), node=int(P.node[ko]), district=P.district[ko],
                           rent=float(L_.RENT[f][ko]), gain_open=float(gv[ko]), best_overall=L_.sname(bs),
                           best_value=float(bv), listing_id=P[f"lid_{f}"][ko])
                if sb is not None:
                    row.update(strict_node=int(sb.node), strict_district=sb.district, strict_gain=float(sb.gain),
                               gain_ratio=float(gv[ko] / sb.gain))
                    row["dist_to_strict_m"] = float(node_dists([int(sb.node)], [int(P.node[ko])], 20000)[0, 0]
                                                    + P.snap_m[ko])
                BR.append(row)
                say(f"  BR {mdl:8s} {c} {f:13s}: best listing point {P.district[ko]} gain {gv[ko]/1e6:+.2f} M/mo "
                    f"(strict {row.get('strict_district', '-')} {row.get('strict_gain', np.nan)/1e6:+.2f}, ratio "
                    f"{row.get('gain_ratio', np.nan):.2f}, {row.get('dist_to_strict_m', np.nan):.0f} m apart); "
                    f"profitable points {row['n_profitable']} / {row['n_points']}; overall best move: {row['best_overall']}")
        for c in ["L", "H"]:
            ci = SEGS.index(c)
            A_, B_ = PLAYERS[c]
            chA = [-1] + list(np.flatnonzero(L_.ELIG[A_[1]])) + list(L_.K + L_.OWNCOL[(c, A_[0])])
            chB = [-1] + list(np.flatnonzero(L_.ELIG[B_[1]])) + list(L_.K + L_.OWNCOL[(c, B_[0])])
            t0 = time.time()
            RA = sum(Parallel(n_jobs=N_JOBS)(delayed(L_.react_chunk)(ci, c, 0, 1, b, mdl, tag, rate)
                                             for b in np.array_split(chB, N_JOBS * 4)), [])
            RB = sum(Parallel(n_jobs=N_JOBS)(delayed(L_.react_chunk)(ci, c, 1, 0, b, mdl, tag, rate)
                                             for b in np.array_split(chA, N_JOBS * 4)), [])
            bra = {int(y_): (int(s), v + cm) for y_, s, v, cm in RA}
            brb = {int(y_): (int(s), v + cm) for y_, s, v, cm in RB}
            eqs = [(bra[y_][0], y_) for y_ in chB if bra[y_][0] in brb and brb[bra[y_][0]][0] == y_]
            ref = xe_[(xe_.seg == c) & (xe_.model == mdl)].profile.tolist()
            say(f"  {c} {mdl} game with exit ({time.time()-t0:.0f} s): pure equilibria {len(eqs)} | 6 153 points: {ref}")
            for xa, yb in eqs:
                prof = f"{A_[0]}: {L_.sname(xa)}; {B_[0]}: {L_.sname(yb)}"
                pay = f"{A_[0]} {bra[yb][1]/1e6:+.2f}; {B_[0]} {brb[xa][1]/1e6:+.2f}"
                say(f"     {prof} | M/mo {pay}")
                EQ.append(dict(tag=tag, rate=rate, seg=c, model=mdl, method="reaction functions with exit (exact)",
                               n_found=len(eqs), profile=prof, payoffs=pay, strict_profile=" | ".join(ref),
                               nodeA=int(P.node[xa]) if 0 <= xa < L_.K else -1, nodeB=int(P.node[yb]) if 0 <= yb < L_.K else -1))
            if not eqs:
                EQ.append(dict(tag=tag, rate=rate, seg=c, model=mdl, method="reaction functions with exit (exact)",
                               n_found=0, profile="no pure equilibrium", strict_profile=" | ".join(ref)))
        c = "M"; ci = SEGS.index(c)
        t0 = time.time()
        out = Parallel(n_jobs=N_JOBS)(delayed(L_.dynamics)(ci, c, mdl, L_.SEED + s, tag, rate) for s in range(L_.M_STARTS))
        found = {}
        for prof, pays in out:
            if prof is not None:
                found.setdefault(prof, [pays, 0])[1] += 1
        ref = xe_[(xe_.seg == c) & (xe_.model == mdl)].profile.tolist()
        say(f"  M {mdl} BR dynamics with exit: {L_.M_STARTS} starts ({time.time()-t0:.0f} s) -> {len(found)} equilibria, "
            f"{sum(1 for r in out if r[0] is None)} without convergence | 6 153 points: {len(ref)} equilibria")
        for prof, (pays, hits) in sorted(found.items(), key=lambda kv: -kv[1][1])[:6]:
            desc = "; ".join(f"{o}: {L_.sname(s)}" for (o, _), s in zip(PLAYERS[c], prof))
            pv = "; ".join(f"{o} {v/1e6:+.2f}" for (o, _), v in zip(PLAYERS[c], pays))
            say(f"     [{hits}] {desc} | M/mo {pv}")
            EQ.append(dict(tag=tag, rate=rate, seg=c, model=mdl, method=f"BR dynamics with exit, {L_.M_STARTS} starts",
                           n_found=len(found), hits=hits, profile=desc, payoffs=pv, strict_profile=" | ".join(ref)))
pd.DataFrame(BR).to_csv(OUT + "p7_lst_br.csv", index=False)
pd.DataFrame(EQ).to_csv(OUT + "p7_lst_eq.csv", index=False)
say("\nwritten: p7_lst_near.csv, p7_lst_br.csv, p7_lst_eq.csv, p7_dyn_pts_<tag>.csv, p7_dyn_cache_<tag>.npz")
