### .venv\Scripts\python.exe model\18_phantom_exit.py
# P7 step 3 (owner 2026-11-29). Three checks on the whole feasible set, one entrant / one closure, others passive:
#  (A) outlier: workers of multifunctional complexes (Moscow-City) x 0.5 -> do the best points move?
#  (B) real EXIT: close one existing store m of owner o. Its buildings go to the next nearest same-type store;
#      dPi_exit = -MU*rho*(demand o loses to OTHER owners) + F_m (rent saved). Compared with the store's own P4 profit.
#  (C) phantom test: remove store m and find the owner's best response on the map without it (all 6 153 strict points).
#      Rank (percentile) of the real site among all points = out-of-sample check of the location model; benchmark = 50 %
#      (random point); also the rank by captured demand alone (pure geography, no rent).
#      Caveat: removing a store opens a hole exactly there, so part of a good rank is mechanical; the informative part
#      is whether the real site beats the rest of the map and the points next to it.
# Relocation = exit + best new point on the map without m (reported as a by-product).
# In : model/data/p7_graph.npz, p7_feasible.csv, calib_dist.npz (bld x store graph distances, P5), m0_buildings.parquet,
#      buildings_ttk.parquet, type_shares_base.csv, stores.csv, m0_profit.csv, params.csv, calib_c0*.csv
# Out: model/data/p7_outlier.csv, p7_exit.csv, p7_phantom.csv, p7_phantom_log.txt
import time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from pyproj import Transformer
from joblib import Parallel, delayed

OUT = "model/data/"
MU = 0.25
VAT = 1.10
C0_MULT = 0.409172  # REC3 KM k + density-priced formats (was 0.403430)
MU_OF = {"DIAG_m12": 0.12, "DIAG_m08": 0.08}
MODELS = ["DIAG", "C0", "DIAG_m12", "DIAG_m08"]
SEGS = ["L", "M", "H"]
PLAYERS = {"L": [("X5", "Пятёрочка"), ("Магнит", "Магнит")],
           "M": [("Магнолия", "Магнолия"), ("X5", "Перекрёсток"), ("Сладкая жизнь", "Eurospar"), ("Лента", "Супер Лента")],
           "H": [("ВкусВилл", "ВкусВилл"), ("Магнит", "Азбука вкуса")]}
MFC = "Многофункциональный комплекс"
MFC_FACTOR = 0.5
TIE_M = 0.5                    # m: building counts as served by store m if its distance to m is within this of dcur
N_JOBS = 8
SBATCH = 24

log = open(OUT + "p7_phantom_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

# ---------- inputs (same as 17b) ----------
par = pd.read_csv(OUT + "params.csv")
PB = par[par.param == "P_bar_BASE"].set_index("variant").value.to_dict()
cat = pd.read_csv(OUT + "calib_c0_category.csv")
LAM = cat[(cat.variant == "VAT+MOSCOW") & (cat.scope == "all538")].set_index("segment").lambda_c.to_dict()
def mu(m): return MU_OF.get(m, MU)
def rho(m, c): return (C0_MULT if m == "C0" else LAM[c]) * PB[c] / VAT
st = pd.read_csv(OUT + "stores.csv", dtype={"id": str})
AREA = st.groupby("format").area_m2.agg(lambda s: s.mode().iloc[0]).to_dict()
g = np.load(OUT + "p7_graph.npz")
N = int(g["N"])
bn, bsd, DCUR, W = g["bn"], g["bsd"], g["dcur"], g["w"]
WO = {c: g[f"Wo_{c}"] for c in SEGS}
OWN = {c: list(g[f"own_{c}"]) for c in SEGS}
C = pd.read_csv(OUT + "p7_feasible.csv")
C = C[C.strict].reset_index(drop=True)
K, RD = len(C), C.r_d.values
bld = pd.read_parquet(OUT + "buildings_ttk.parquet")
sh = pd.read_csv(OUT + "type_shares_base.csv").set_index("district")

# ---------- cache building x point (as in 17b) ----------
def pairs_chunk(A_data, A_ind, A_ptr, n, bidx, bnode, bsnap, rad, cnode, csnap, batch):
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    G_ = csr_matrix((A_data, A_ind, A_ptr), shape=(n, n))
    R, Cc, D = [], [], []
    for a in range(0, len(bidx), batch):
        ii = bidx[a:a + batch]
        dd = dijkstra(G_, directed=False, indices=bnode[ii], limit=float(rad[ii].max()))
        Dm = dd[:, cnode] + csnap[None, :] + bsnap[ii][:, None]
        r, k = np.nonzero(Dm < rad[ii][:, None])
        R.append(ii[r]); Cc.append(k); D.append(Dm[r, k])
    return np.concatenate(R), np.concatenate(Cc), np.concatenate(D)

t0 = time.time()
rad = DCUR.max(0)
order = np.argsort(rad)
parts = Parallel(n_jobs=N_JOBS)(delayed(pairs_chunk)(g["data"], g["indices"], g["indptr"], N, order[k::N_JOBS * 4],
                                                     bn, bsd, rad, C.node.values, C.snap_m.values, SBATCH)
                                for k in range(N_JOBS * 4))
PR = np.concatenate([p[0] for p in parts]); PC = np.concatenate([p[1] for p in parts])
PD = np.concatenate([p[2] for p in parts])
o_ = np.argsort(PR, kind="stable")
PR, PC, PD = PR[o_], PC[o_], PD[o_]
RPTR = np.searchsorted(PR, np.arange(len(bn) + 1))          # row slices: pairs of building i
say(f"cache {len(PR):,} pairs in {time.time()-t0:.0f} s")

def cap_base(ci, c, oi, w):
    m = PD < DCUR[ci][PR]
    return np.bincount(PC[m], weights=w[PR[m]] * (1.0 - WO[c][PR[m], oi]), minlength=K)

# ---------- A. outlier: multifunctional complexes, workers x 0.5 ----------
say(f"\n=== A. workers of '{MFC}' x {MFC_FACTOR} (Moscow-City etc.) ===")
mfc = (bld.dgis_purpose == MFC).values
say(f"  MFC buildings {mfc.sum()}, workers {bld.W[mfc].sum():,.0f} of {bld.W.sum():,.0f}")
Dalt = bld.R.values + 0.3 * bld.W.values * np.where(mfc, MFC_FACTOR, 1.0)
rows = []
for ci, c in enumerate(SEGS):
    walt = Dalt * bld.district.map(sh[f"p_{c}"]).values
    for o, f in PLAYERS[c]:
        oi = OWN[c].index(o)
        res = {}
        for tag, w in [("base", W[ci]), ("mfc_half", walt)]:
            gv = MU * rho("DIAG", c) * cap_base(ci, c, oi, w) - RD * AREA[f]
            k = int(np.argmax(gv))
            res[tag] = (k, gv[k])
        kb, ka = res["base"][0], res["mfc_half"][0]
        dist = float(np.hypot(C.x[kb] - C.x[ka], C.y[kb] - C.y[ka]))
        rows.append(dict(seg=c, owner=o, format=f, base_district=C.district[kb], base_gain=res["base"][1],
                         alt_district=C.district[ka], alt_gain=res["mfc_half"][1], moved_m=dist))
        say(f"  {c} {o}: best {C.district[kb]} {res['base'][1]/1e6:+.2f} -> {C.district[ka]} {res['mfc_half'][1]/1e6:+.2f} "
            f"M₽/mo (moved {dist:.0f} m)")
pd.DataFrame(rows).to_csv(OUT + "p7_outlier.csv", index=False)

# ---------- B, C. exit and phantom, every existing store ----------
z = np.load(OUT + "calib_dist.npz", allow_pickle=True)
DIST, ids = z["dist"], list(z["ids"])
assert list(z["bld"]) == list(bld.bld_id), "building order differs from calib_dist.npz"
S = pd.DataFrame({"id": ids}).merge(st[["id", "chain", "format", "segment", "owner_group", "address", "lat", "lon",
                                        "F_month", "district"]], on="id", how="left")
prof = pd.read_csv(OUT + "m0_profit.csv", dtype={"id": str})
S = S.merge(prof[["id", "pi_model"]], on="id", how="left")
to_m = Transformer.from_crs(4326, 32637, always_xy=True)
S["x"], S["y"] = to_m.transform(S.lon.values, S.lat.values)
S["site_d"], S["site_k"] = cKDTree(np.c_[C.x, C.y]).query(np.c_[S.x, S.y])
for ci, c in enumerate(SEGS):                                # consistency of calib_dist with M0 nearest distances
    cols = np.flatnonzero(S.segment.values == c)
    dmin = DIST[:, cols].min(1)
    say(f"check {c}: |min calib_dist - M0 dcur| <= {TIE_M} m for {(np.abs(dmin - DCUR[ci]) <= TIE_M).mean()*100:.2f}% "
        f"of buildings; real site -> nearest strict point median {S.site_d[S.segment == c].median():.1f} m")

def stores_chunk(js, A, S, OWN, AREA, RHO, MUS):
    """exit + phantom for stores js; big arrays come in A (memory-mapped by joblib)"""
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    G_ = csr_matrix((A["GD"], A["GI"], A["GP"]), shape=(A["N"], A["N"]))
    cx, cy, RD_ = A["cx"], A["cy"], A["RD"]
    res = []
    for j in js:
        r = S.iloc[j]
        c = r.segment; ci = SEGS.index(c); o = r.owner_group; oi = OWN[c].index(o)
        dc = A["DCUR"][ci]; Wo_ = A["WO_" + c]
        cols = np.flatnonzero((S.segment.values == c) & (np.arange(len(S)) != j))
        aff = np.flatnonzero(A["DIST"][:, j] <= dc + TIE_M)
        out = dict(id=r.id, chain=r.chain, format=r.format, segment=c, owner=o, district=r.district,
                   address=r.address, F_month=r.F_month, pi_model=r.pi_model, n_bld=len(aff),
                   Q_served=float(A["W"][ci][aff] @ Wo_[aff, oi]))
        if len(aff) == 0:
            res.append(out); continue
        d2 = A["DIST"][aff][:, cols].astype(float)
        jn = cols[d2.argmin(1)]
        new_d = d2.min(1)
        new_own = np.array([OWN[c].index(x) for x in S.owner_group.values[jn]])
        w = A["W"][ci][aff]
        Wold = Wo_[aff]
        Wnew = np.zeros_like(Wold); Wnew[np.arange(len(aff)), new_own] = 1.0
        lost = float(w @ (Wold[:, oi] - Wnew[:, oi]))            # demand o loses to other owners
        out["lost_to_rivals"] = lost
        for m in MODELS:
            out[f"exit_{m}"] = -MUS[m] * RHO[(m, c)] * lost + r.F_month
        # phantom: best response of o on the map without m
        cap = A[f"CAP_{c}_{oi}"].copy()
        PR_, PC_, PD_, RP_ = A["PR"], A["PC"], A["PD"], A["RPTR"]
        for i_, b_ in enumerate(aff):                            # remove the old contribution of affected buildings
            sl = slice(RP_[b_], RP_[b_ + 1])
            msk = PD_[sl] < dc[b_]
            np.subtract.at(cap, PC_[sl][msk], w[i_] * (1.0 - Wold[i_, oi]))
        dd = dijkstra(G_, directed=False, indices=A["bn"][aff], limit=float(new_d.max()))
        Dm = dd[:, A["cnode"]] + A["csnap"][None, :] + A["bsd"][aff][:, None]
        cap += (w * (1.0 - Wnew[:, oi])) @ (Dm < new_d[:, None])
        ks = int(r.site_k)
        for m in ["DIAG", "DIAG_m08"]:
            gv = MUS[m] * RHO[(m, c)] * cap - RD_ * AREA[r.format]
            k = int(np.argmax(gv))
            out[f"rank_{m}"] = float((gv > gv[ks]).mean())      # share of points strictly better than the real site
            out[f"br_dist_{m}"] = float(np.hypot(cx[k] - cx[ks], cy[k] - cy[ks]))
            out[f"br_gain_{m}"] = gv[k]; out[f"site_gain_{m}"] = gv[ks]
            out[f"reloc_{m}"] = out[f"exit_{m}"] + max(gv[k], 0.0)   # close m and open the best point instead
        out["rank_geo"] = float((cap > cap[ks]).mean())
        near = np.hypot(cx - cx[ks], cy - cy[ks]) <= 500
        out["rank_within_500m_geo"] = float((cap[near] > cap[ks]).mean())
        res.append(out)
    return res

A = dict(GD=g["data"], GI=g["indices"], GP=g["indptr"], N=N, cx=C.x.values, cy=C.y.values, RD=RD, DCUR=DCUR, W=W,
         DIST=DIST, PR=PR, PC=PC, PD=PD, RPTR=RPTR, bn=bn, bsd=bsd, cnode=C.node.values, csnap=C.snap_m.values,
         **{"WO_" + c: WO[c] for c in SEGS},
         **{f"CAP_{c}_{oi}": cap_base(ci, c, oi, W[ci]) for ci, c in enumerate(SEGS) for oi in range(len(OWN[c]))})
RHO = {(m, c): rho(m, c) for m in MODELS for c in SEGS}
MUS = {m: mu(m) for m in MODELS}
t0 = time.time()
R_ = sum(Parallel(n_jobs=N_JOBS)(delayed(stores_chunk)(js, A, S, OWN, AREA, RHO, MUS)
                                 for js in np.array_split(np.arange(len(S)), N_JOBS * 3)), [])
E = pd.DataFrame(R_)
say(f"\nexit + phantom for {len(E)} stores in {time.time()-t0:.0f} s; stores without own buildings (co-located, "
    f"tie to partner): {int((E.n_bld == 0).sum())}")
E.to_csv(OUT + "p7_phantom.csv", index=False)
E[[c for c in E.columns if not c.startswith(("rank", "br_", "site_"))]].to_csv(OUT + "p7_exit.csv", index=False)

say("\n=== B. real exit: closing a store pays (rent saved > margin on demand lost to rivals) ===")
for m in MODELS:
    pos = E[f"exit_{m}"] > 0
    say(f"  {m}: exit pays for {int(pos.sum())} of {E[f'exit_{m}'].notna().sum()} stores; by owner "
        + ", ".join(f"{k} {v}" for k, v in E[pos].groupby("owner").size().items())
        + f" | of P4 loss-making stores (pi_model<0, {int((E.pi_model < 0).sum())}): exit pays for "
        f"{int((pos & (E.pi_model < 0)).sum())}")
d = E[E.n_bld > 0]
say(f"  demand lost to rivals when a store closes: median {d.lost_to_rivals.median()/d.Q_served.median()*100:.0f}% "
    f"of its demand (rest stays in the own network)")
say("\n=== C. phantom test: rank of the real site among all 6 153 points in the owner's best response without it ===")
for m in ["DIAG", "DIAG_m08"]:
    rk = d[f"rank_{m}"]
    say(f"  {m}: median share of points better than the real site {rk.median()*100:.1f}% (random = 50%); real site in top "
        f"1% {(rk <= .01).mean()*100:.0f}%, top 5% {(rk <= .05).mean()*100:.0f}%, top 10% {(rk <= .10).mean()*100:.0f}% of "
        f"stores; BR within 500 m of the real site {(d[f'br_dist_{m}'] <= 500).mean()*100:.0f}%")
say(f"  geography only (captured demand, no rent): median {d.rank_geo.median()*100:.1f}%; within 500 m of the site the real "
    f"point beats {100 - d.rank_within_500m_geo.median()*100:.0f}% of neighbours (median)")
for ch, dd_ in d.groupby("chain"):
    say(f"    {ch}: n {len(dd_)}, median rank {dd_.rank_DIAG.median()*100:.1f}%, top-10% {(dd_.rank_DIAG <= .1).mean()*100:.0f}%, "
        f"BR within 500 m {(dd_.br_dist_DIAG <= 500).mean()*100:.0f}%")
say("\nwritten: p7_outlier.csv, p7_exit.csv, p7_phantom.csv")
