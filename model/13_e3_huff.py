### .venv\Scripts\python.exe model\13_e3_huff.py
# NOT USED IN RESULTS (owner 2026-11-29): areas are chain anchors for 526 of 538 stores -> Huff not identified; trial run only.
# P5d. E3 — Huff attraction inside a store type (MODEL §5 E3). Consumer of type t goes to type t (M0 rule), but splits
# among stores m of that type: P_im = S_m^alpha exp(-beta rho_im) / sum_m' S_m'^alpha exp(-beta rho_im').
# beta -> inf with alpha = 0 gives the M0 network Voronoi. Revenue R_k = lam * P_bar_c * sum_{m in k} sum_i D_i p_d(i)(c) P_im.
# Fitted: (alpha, beta, lam) = E3; (alpha, beta, lam_L, lam_M, lam_H) = E3_type. Same target / loss / fit set as 11, 12.
# rho = walking graph distance (same graph and snapping as model/05_m0.py), capped at LIMIT_M (beyond: weight 0).
# Store area S: stores.csv (P2a; mostly chain anchors, so alpha is identified across formats, not within chains).
# In : New Documents/lines.ttk.csv, model/data/calib_Amt.csv, stores.csv, buildings_ttk.parquet, type_shares_base.csv,
#      params.csv, calib_summary.csv (model/12_e1_optuna.py)
# Out: model/data/calib_dist.npz (bld x store distances, float32), calib_e3.csv (format fit), calib_e3_profile.csv,
#      calib_summary.csv (rows E3 appended), calib_e3_log.txt
import os
for _v in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:   # REC3: one BLAS thread per worker thread
    os.environ.setdefault(_v, "1")
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from concurrent.futures import ThreadPoolExecutor
from ckpt import ck                     # REC3: phase checkpoints when run by 25_rec3_chain.py (CKPT_DIR)

F_LINES = "New Documents/lines.ttk.csv"
F_A = "model/data/calib_Amt.csv"
F_ST = "model/data/stores.csv"
F_BLD = "model/data/buildings_ttk.parquet"
F_SHARES = "model/data/type_shares_base.csv"
F_PAR = "model/data/params.csv"
F_SUM = "model/data/calib_summary.csv"
OUT = "model/data/"
F_DIST = OUT + "calib_dist.npz"
CRS_M = 32637
SNAP = 0.1
BAD = ["construction", "proposed", "platform", "street_lamp", "raceway", "bus_stop"]
LIMIT_M = 5000.0
BATCH = 40
SEGS = ["L", "M", "H"]
N_STARTS = 8
N_THREADS = 10      # REC3 (owner 04.12): independent Nelder-Mead fits in threads (numpy releases the GIL; no copies of
                    # the distance matrices); start points drawn in the original order -> results identical to serial
ALPHAS = np.round(np.arange(0.0, 2.51, 0.25), 2)
BETAS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]   # per km, fixed decay: x exp(-beta*0.5) per extra 500 m

log = open(OUT + "calib_e3_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

st = pd.read_csv(F_ST, dtype={"id": str})
A = pd.read_csv(F_A, dtype={"id": str})
A = A[A.variant == "BASE"].reset_index(drop=True).merge(
    st[["id", "lat", "lon", "rev_month", "rev_src", "flags"]], on="id", validate="1:1")
A["placeholder"] = A["flags"].fillna("").str.contains("rev_same|rev_placeholder", regex=True) | \
    A.rev_src.str.contains("приравнен|подставлена|та же средняя", regex=True)
b = pd.read_parquet(F_BLD).merge(pd.read_csv(F_SHARES)[["district", "p_L", "p_M", "p_H"]], on="district", how="left")

# ---------- distances building x store on the walking graph (cached) ----------
if os.path.exists(F_DIST):
    z = np.load(F_DIST, allow_pickle=True)   # own cache file
    assert list(z["ids"]) == list(A.id), "store order changed -> delete calib_dist.npz"
    DIST = z["dist"]
    say(f"distances from cache {F_DIST}: {DIST.shape}")
else:
    lines = pd.read_csv(F_LINES, usecols=["WKT", "highway"])
    lines = lines[lines.highway.notna() & ~lines.highway.isin(BAD)]
    g = shapely.from_wkt(lines.WKT.values)
    xy, idx = shapely.get_coordinates(g, return_index=True)
    x, y = Transformer.from_crs(4326, CRS_M, always_xy=True).transform(xy[:, 0], xy[:, 1])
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
    tree = cKDTree(np.c_[NX[MAIN], NY[MAIN]])
    sx, sy = Transformer.from_crs(4326, CRS_M, always_xy=True).transform(A.lon.values, A.lat.values)
    sd, sj = tree.query(np.c_[sx, sy]); sn = MAIN[sj]
    bd, bj = tree.query(np.c_[b.x.values, b.y.values]); bn = MAIN[bj]
    DIST = np.full((len(b), len(A)), np.inf, dtype=np.float32)
    for k in range(0, len(A), BATCH):
        dd = dijkstra(G, directed=False, indices=sn[k:k + BATCH], limit=LIMIT_M)
        DIST[:, k:k + BATCH] = (dd[:, bn].T + sd[k:k + BATCH][None, :] + bd[:, None]).astype(np.float32)
        say(f"  dijkstra {min(k + BATCH, len(A))}/{len(A)}")
    DIST[DIST > LIMIT_M] = np.inf
    np.savez_compressed(F_DIST, dist=DIST, ids=np.array(A.id.tolist(), dtype="U"), bld=np.array(b.bld_id.tolist(), dtype="U"))
    say(f"distances computed and cached: {DIST.shape}, finite {np.isfinite(DIST).mean()*100:.1f}%")

par = pd.read_csv(F_PAR)
PB = par[par.param == "P_bar_BASE"].set_index("variant").value.to_dict()
fmts = A.groupby(["segment", "format"]).agg(n=("id", "size"), rev_rep=("rev_month", "sum"),
                                           placeholder=("placeholder", "any"), area=("area_m2", "mean")).reset_index()
fit = ~fmts.placeholder.values
logR = np.log(fmts.rev_rep.values)
fidx = {(r.segment, r.format): i for i, r in fmts.iterrows()}
SEG = {}
for c in SEGS:
    cols = np.flatnonzero(A.segment.values == c)
    Dm = DIST[:, cols].astype(np.float64)
    nearest = Dm.min(axis=1)
    assert np.isfinite(nearest).all(), f"{c}: building without a store within LIMIT_M"
    SEG[c] = dict(cols=cols, rel=(Dm - nearest[:, None]) / 1000.0, logS=np.log(A.area_m2.values[cols]),
                  w=(b.D * b[f"p_{c}"]).values, P=PB[c], fk=np.array([fidx[(c, f)] for f in A.format.values[cols]]))
    say(f"{c}: stores {len(cols)}, nearest distance median {np.median(nearest):.0f} m, max {nearest.max():.0f} m; "
        f"stores within 1 km of a building (median) {np.median((Dm <= 1000).sum(axis=1)):.0f}")

def store_Q(alpha, beta):
    """Huff within each type; rel = distance minus nearest (km), so exp never underflows for the nearest store."""
    Q = np.zeros(len(A))
    for c, s in SEG.items():
        lw = alpha * s["logS"][None, :] - beta * s["rel"]
        lw = lw - lw.max(axis=1, keepdims=True)
        wgt = np.exp(lw)
        Q[s["cols"]] = s["w"] @ (wgt / wgt.sum(axis=1, keepdims=True))
    return Q

def format_rev(alpha, beta):
    Q = store_Q(alpha, beta)
    R = np.zeros(len(fmts))
    for c, s in SEG.items():
        np.add.at(R, s["fk"], s["P"] * Q[s["cols"]])
    return R

def gaps(alpha, beta, mask):
    return logR[mask] - np.log(format_rev(alpha, beta)[mask])

def best_lam(g, by_type, mask):
    """optimal log level(s) for given gaps: mean gap overall or per store type (closed form for squared loss)."""
    if not by_type:
        return np.full(len(fmts), g.mean())
    segm = fmts.segment.values[mask]
    lam = pd.Series(g).groupby(segm).mean()
    return fmts.segment.map(lam).fillna(g.mean()).values

def loss(theta, by_type, mask):
    alpha, lb = theta
    g = gaps(alpha, np.exp(lb), mask)
    l = best_lam(g, by_type, mask)[mask]
    return float(np.sqrt(np.mean((g - l) ** 2)))

def fit_one(by_type, mask, x0, alpha_fix):
    if alpha_fix is None:
        r = minimize(lambda th: loss(th, by_type, mask), x0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-5))
        return r.fun, r.x
    r = minimize(lambda lb: loss([alpha_fix, lb[0]], by_type, mask), x0, method="Nelder-Mead")
    return r.fun, np.r_[alpha_fix, r.x]

def fit_e3(by_type, mask, starts=N_STARTS, seed=0, alpha_fix=None, pool=None):
    rng = np.random.default_rng(seed)                 # same draws, same order as the serial version
    x0s = [[rng.uniform(0, 2.5), rng.uniform(-1, 3)] if alpha_fix is None else [rng.uniform(-1, 3)] for _ in range(starts)]
    res = list(pool.map(lambda x0: fit_one(by_type, mask, x0, alpha_fix), x0s)) if pool else         [fit_one(by_type, mask, x0, alpha_fix) for x0 in x0s]
    best = (np.inf, None)
    for f_, th in res:                                # first strict minimum, as in the serial loop
        if f_ < best[0]:
            best = (f_, th)
    return best

POOL = ThreadPoolExecutor(N_THREADS)
def pmap(fn, items):
    return list(POOL.map(fn, items))

say(f"\nM0 check (alpha 0, beta large): rmse_log before level {np.sqrt(np.mean(gaps(0.0, 1e3, fit)**2)):.3f} (M0 1.356)")
rows, prof = [], []
for name, by_type, k in [("E3", False, 3), ("E3_type", True, 5)]:
    v, th = ck(f"{name}_fit", lambda: fit_e3(by_type, fit, pool=POOL))
    alpha, beta = th[0], np.exp(th[1])
    g = gaps(alpha, beta, fit)
    lam = best_lam(g, by_type, fit)
    R = format_rev(alpha, beta) * np.exp(lam)
    say(f"\n{name}: rmse_log {v:.3f}; alpha {alpha:.3f}, beta {beta:.3f} per km (exp decay: x{np.exp(-beta*0.5):.2f} "
        f"per extra 500 m); level " + (f"lam {np.exp(lam[0]):.3f} (outside o = {1-np.exp(lam[0]):.3f})" if not by_type else
        ", ".join(f"{c} lam {np.exp(lam[fmts.segment.values == c][0]):.3f}" for c in SEGS)))
    say("  per format reported / model: " + ", ".join(f"{f} {r:.2f}" for f, r in zip(fmts.format, fmts.rev_rep / R)))
    idx = np.flatnonzero(fit); loo = []
    def loo_fit(j):
        m2 = fit.copy(); m2[j] = False
        return fit_e3(by_type, m2, starts=6, seed=int(j))
    LOO = ck(f"{name}_loo", lambda: pmap(loo_fit, idx))
    for j, (vj, thj) in zip(idx, LOO):
        m2 = fit.copy(); m2[j] = False
        gj = gaps(thj[0], np.exp(thj[1]), np.ones(len(fmts), bool))
        same = m2 & (fmts.segment.values == fmts.segment.values[j])
        lj = gj[same].mean() if (by_type and same.any()) else gj[m2].mean()
        loo.append(gj[j] - lj)
    loo_r = float(np.sqrt(np.mean(np.square(loo))))
    say(f"  leave-one-format-out rmse_log {loo_r:.3f} (" + ", ".join(f"{fmts.format[j]} {l:+.2f}" for j, l in zip(idx, loo)) + ")")
    PA = ck(f"{name}_palpha", lambda: pmap(lambda af: fit_e3(by_type, fit, starts=4, seed=int(af * 100), alpha_fix=af), ALPHAS))
    for af, (va, tha) in zip(ALPHAS, PA):
        prof.append(dict(variant=name, alpha=af, beta=np.exp(tha[1]), rmse_log=va, profile="alpha"))
    pa = pd.DataFrame([p for p in prof if p["variant"] == name and p["profile"] == "alpha"])
    ok = pa[pa.rmse_log <= v * 1.10].alpha
    say(f"  profile alpha: rmse at alpha 0 {pa.rmse_log.iloc[0]:.3f}, 1 {pa[pa.alpha==1].rmse_log.iloc[0]:.3f}, "
        f"2 {pa[pa.alpha==2].rmse_log.iloc[0]:.3f}; alpha in [{ok.min():.2f}, {ok.max():.2f}] keeps rmse <= best x 1.10")
    pb = []
    def pbeta(bf):
        r = minimize(lambda a: loss([a[0], np.log(bf)], by_type, fit), [1.0], method="Nelder-Mead")
        return float(r.x[0]), float(r.fun)
    PB_ = ck(f"{name}_pbeta", lambda: pmap(pbeta, BETAS))
    for bf, (ra, rf) in zip(BETAS, PB_):
        r = pd.Series(dict(x=[ra], fun=rf))
        pb.append((bf, float(r.x[0]), r.fun))
        prof.append(dict(variant=name, alpha=float(r.x[0]), beta=bf, rmse_log=r.fun, profile="beta"))
    say("  profile beta (alpha refitted): " + ", ".join(f"beta {bf:g}/km -> alpha {a:.2f}, rmse {r:.3f}" for bf, a, r in pb))
    rows.append(dict(variant=name, k_params=k, fit_rmse_log=v, loo_rmse_log=loo_r,
                     level=float(fmts.rev_rep[fit].sum() / R[fit].sum()), alpha=alpha, beta_per_km=beta))
    fmts[f"rev_{name}"] = R
    fmts[f"ratio_{name}"] = fmts.rev_rep / R

fmts.to_csv(OUT + "calib_e3.csv", index=False)
pd.DataFrame(prof).to_csv(OUT + "calib_e3_profile.csv", index=False)
S = pd.read_csv(F_SUM) if os.path.exists(F_SUM) else pd.DataFrame(columns=["variant"])
S = pd.concat([S[~S.variant.isin(["E3", "E3_type"])], pd.DataFrame(rows)], ignore_index=True)
S.to_csv(F_SUM, index=False)
pd.set_option("display.width", 250)
say("\nsummary (all calibrations):")
say(S.round(3).to_string(index=False))
log.close()
