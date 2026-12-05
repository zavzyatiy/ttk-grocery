### .venv\Scripts\python.exe model\20_dynamics.py
# P7d priority 2: multi-period entry / exit dynamics -> where does competition inside TTK settle, how many stores
# "should" each chain have, which store cost rationalises the real density (revealed preference, Bresnahan-Reiss spirit).
# NOT a Markov perfect equilibrium (Ericson-Pakes 1995; state = all store configurations, infeasible, Pakes-McGuire):
# myopic chains, one move per chain per period (status quo | open one store at a strict feasible point | close one own
# store, old or new), best reply to the CURRENT map. Steady state = a full round without moves = no profitable single
# open / close for anybody (Nash equilibrium of the multi-store game against one-store deviations, with inaction band).
# Costs per store per month: (1 + m) * rent (rent = r_d * S; m * rent = other avoidable fixed costs, scanned) and, for a
# NEW store only, the capex annuity I_f * a(WACC, 10 y) / 12 (sunk once opened -> hysteresis). Margin 25 % (base) /
# 12 % / 8 % (IFRS alternative), revenue per buyer DIAG (base) / C0 - as in P7.
# Segments are independent (type-level capture), each simulated separately. Starts: "real" (538 stores of today),
# "empty" (no store of the segment: free-entry density).
# In : model/data/p7_graph.npz, p7_feasible.csv, calib_dist.npz, stores.csv, params.csv, calib_c0_category.csv,
#      p7_br.csv, p7_exit.csv (checks); data/financials/raw/smartlab_{X5,MGNT,LENT}.html, data/financials/msfo_smartlab.csv,
#      data/external/wacc/moex_zcyc_2026-11-27.json, moex_tqob_2026-11-27.json (MOEX ISS, saved 2026-11-30)
# Out: model/data/p7_dyn_{kptr,kr,kd,kk,bptr,bk,bd}.npy (pairs building - point <= 3 km), p7_dyn_wacc.csv,
#      p7_dyn_check.csv, p7_dyn_runs.csv (one row per run, appended as runs finish -> restartable), p7_dyn_maps.csv,
#      p7_dyn_implied.csv, p7_dyn_log.txt
import os
os.environ["PYTHONPATH"] = os.path.abspath("model")      # before the first worker starts
import sys
sys.path.insert(0, os.path.abspath("model"))             # also when started through a wrapper (20d_*.py, exec)
import re
import json
import hashlib
import shutil
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import p7_dynlib as L_

OUT = "model/data/"
N_JOBS = globals().get("N_JOBS_SET", 9)          # 10 physical cores here; wrappers 20d_grid_*.py may override
QDIR = globals().get("QUEUE_DIR_SET", OUT + "p7_dyn_queue")   # work queue (claims/results); a network share for 2 PCs
SUMMARY_ONLY = globals().get("SUMMARY_ONLY", False) # 20d_summary.py: merge the queue results, write summary, no runs
STALE_H = 1.0                     # a claim older than this without a result (dead machine) may be taken over
                                  # (REC3: 3 -> 1 h; the longest run is ~20 min)
MANAGER = globals().get("MANAGER_SET", False)        # REC3: the laptop -- moves stale results away, writes the manifest
PREPARE_ONLY = globals().get("PREPARE_ONLY_SET", False)  # REC3 20d_prepare.py: clean + manifest + jobs.csv, no runs
FP_STAMP = globals().get("FP_STAMP_SET", False)      # REC3 20d_fp_stamp.py: stamp existing results with the current inputs
import socket
HOST = globals().get("HOST_SET", socket.gethostname())   # REC3: side worker on the laptop = own label
PAIR_LIM = L_.DYN_CAP_M
# WACC (CAPM) and capex
BETA = 0.9                        # assumption (task: 0.8-1.0), equity beta of a Russian food retailer
ERP = 0.07                        # assumption: Russian equity risk premium 7 % (brokers' range 6-8 %)
TAX = 0.25                        # profit tax from 2025
LIFE_Y = 10
WACC_SENS = 0.03
CAPEX_NEW_SHARE = 0.5             # base: half of capex per new store is the opening itself (rest refurbishment, DCs, IT)
# scenario grid
# other fixed costs m (x rent): dense where m* lies (0.3-2.4 in the 30.11 rep-3 grid); cap 6 = 2x the plausible
# upper value: IFRS 2025 opex per store per month (staff + other, national average) X5 2.7 M, Magnit 1.8 M, Lenta
# 2.6 M vs TTK rent of a Пятёрочка 2.5 M -> m ~ 0.8-1.5 (up to ~3 with a Moscow wage premium)
M_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0]
M_GRID_SENS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]    # capex / WACC / nominal variants: around m* only
M_GRID_MARGIN = [0.0, 0.5, 1.0, 2.0]            # margins 12 / 8 %: real density not reached even at m = 0
SEEDS_REAL, SEEDS_EMPTY = 3, 3    # random player orders; empty-start seeds settle on different plateaus (H: up to
                                  # 16 stores apart, 20c_burnin.py) -> 3 to see the spread
SEEDS_MARGIN, SEEDS_SENS = 2, 2
PROBE_R = 50                       # probe: burn-in and window rounds
BURN_R, WIN_R = globals().get("BURN_WIN_SET", (L_.BURN_R, L_.WIN_R))   # rounds discarded / averaged per run (20c_burnin.py)

log = open(OUT + f"p7_dyn_log_{HOST}.txt", "a", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
say(f"\n##### run {time.strftime('%Y-%m-%d %H:%M')} ##### host {HOST}, {N_JOBS} workers, summary only {SUMMARY_ONLY}")

# ---------- 1. WACC and capex per m2 ----------
def smartlab(t):
    h = open(f"data/financials/raw/smartlab_{t}.html", encoding="utf-8").read()
    out = {}
    for f, body in re.findall(r'<tr[^>]*field="([^"]+)"[^>]*>(.*?)</tr>', h, re.S):
        vals = [re.sub("<[^>]+>", "", v).replace("&nbsp;", "").replace(" ", "").replace("%", "").strip()
                for v in re.findall(r"<td[^>]*>(.*?)</td>", body, re.S)]
        out[f] = [float(v) if re.fullmatch(r"-?\d+(\.\d+)?", v) else np.nan for v in vals]
    return out                                                     # row ends with: 2021..2025, gap, LTM
zc = json.load(open("data/external/wacc/moex_zcyc_2026-11-27.json", encoding="utf-8"))
yy = {r[2]: r[3] for r in zc["yearyields"]["data"]}
RF10, RF7 = yy[10.0] / 100, yy[7.0] / 100
tq = json.load(open("data/external/wacc/moex_tqob_2026-11-27.json", encoding="utf-8"))
md = {r[0]: r for r in tq["marketdata"]["data"]}
ofz_in = [md[s][1] for s in ["SU52004RMFS7", "SU52005RMFS4"] if md.get(s) and md[s][1]]
RF_REAL = float(np.mean(ofz_in)) / 100
PI_BE = (1 + RF7) / (1 + RF_REAL) - 1                              # breakeven inflation, 7-y nominal vs 2032-33 linkers
say(f"risk-free (MOEX G-curve 2026-11-27): 10 y {RF10*100:.2f} %, 7 y {RF7*100:.2f} %; OFZ-IN 52004/52005 real "
    f"{RF_REAL*100:.2f} % -> breakeven inflation {PI_BE*100:.2f} %")
fin = pd.read_csv("data/financials/msfo_smartlab.csv")
W_ROWS, CPM2 = [], []
for t in ["X5", "MGNT", "LENT"]:
    d = smartlab(t)
    E, ND, INT, DEBT = d["market_cap"][-1], d["net_debt"][-1], d["interest_expenses"][-1], d["debt"][-1]
    ke = RF10 + BETA * ERP; kd = INT / DEBT
    we = E / (E + ND)
    wacc = we * ke + (1 - we) * kd * (1 - TAX)
    row = dict(ticker=t, market_cap_bn=E, net_debt_bn=ND, interest_bn=INT, debt_bn=DEBT, ke=ke, kd=kd, w_equity=we,
               wacc_nominal=wacc, wacc_real=(1 + wacc) / (1 + PI_BE) - 1)
    for yr, col in [(2024, -4), (2025, -3)]:                        # row ends: ..., 2024, 2025, gap, LTM
        f_ = fin[(fin.ticker == t) & (fin.period == str(yr))].iloc[0]
        area = f_.revenue_bn * 1e9 / (f_.revenue_per_m2_k * 1e3) / f_.stores           # m2 per store (selling area)
        per_store = d["capex"][col] * 1e9 / d["new_stores_opened"][col]
        row[f"capex_per_new_store_{yr}_M"] = per_store / 1e6; row[f"area_per_store_{yr}"] = area
        row[f"capex_per_m2_{yr}"] = per_store / area
        if t in ["X5", "MGNT"]:
            CPM2.append(per_store / area)
    W_ROWS.append(row)
WACC = pd.DataFrame(W_ROWS)
wts = WACC.market_cap_bn + WACC.net_debt_bn
WACC_NOM = float((WACC.wacc_nominal * wts).sum() / wts.sum())
WACC_REAL = (1 + WACC_NOM) / (1 + PI_BE) - 1
CPM2_UP = float(np.mean(CPM2))
WACC.to_csv(OUT + "p7_dyn_wacc.csv", index=False)
for r in WACC.itertuples():
    say(f"  {r.ticker}: E {r.market_cap_bn:.0f} bn, net debt {r.net_debt_bn:.0f} bn, ke {r.ke*100:.1f} %, kd {r.kd*100:.1f} % "
        f"-> WACC {r.wacc_nominal*100:.1f} % nominal / {r.wacc_real*100:.1f} % real; capex per new store 2024 "
        f"{r.capex_per_new_store_2024_M:.0f} M (2025 {r.capex_per_new_store_2025_M:.0f}), per m2 {r.capex_per_m2_2024/1e3:.0f}k / "
        f"{r.capex_per_m2_2025/1e3:.0f}k")
say(f"sector WACC (EV-weighted) {WACC_NOM*100:.1f} % nominal, {WACC_REAL*100:.1f} % real (base: real - payoffs are "
    f"constant real RUB per month); capex per m2 upper bound (X5, Magnit 2024-25) {CPM2_UP/1e3:.0f}k RUB, base share "
    f"{CAPEX_NEW_SHARE}")
def annuity(r):
    return r / (1 - (1 + r) ** -LIFE_Y) / 12                          # per month per RUB of capex
FMTS = [f for c in L_.SEGS for _, f in L_.PLAYERS[c]]
def ann_of(share, r, key):
    a = {f: share * CPM2_UP * L_.AREA[f] * annuity(r) for f in FMTS}; a["_key"] = key; return a
ANN = {"base": ann_of(CAPEX_NEW_SHARE, WACC_REAL, "base"),
       "capex0": ann_of(0.0, WACC_REAL, "capex0"), "capex1": ann_of(1.0, WACC_REAL, "capex1"),
       "wacc-3": ann_of(CAPEX_NEW_SHARE, WACC_REAL - WACC_SENS, "wacc-3"),
       "wacc+3": ann_of(CAPEX_NEW_SHARE, WACC_REAL + WACC_SENS, "wacc+3"),
       "nominal": ann_of(CAPEX_NEW_SHARE, WACC_NOM, "nominal")}
for f in FMTS:
    say(f"  {f:13s} {L_.AREA[f]:5.0f} m2: capex base {CAPEX_NEW_SHARE*CPM2_UP*L_.AREA[f]/1e6:.0f} M -> annuity "
        f"{ANN['base'][f]/1e6:.2f} M/mo (upper {ANN['capex1'][f]/1e6:.2f}); rent at TTK median r_d "
        f"{np.median(L_.RD)*L_.AREA[f]/1e6:.2f} M/mo")

# ---------- 2. pairs building - strict point up to 3 km (both orientations), memory-mapped by the workers ----------
if not os.path.exists(OUT + "p7_dyn_bd.npy"):
    t0 = time.time()
    g = L_.g
    def chunk(ks, GD, GI, GP, n, cn, cs, bn, bsd, lim, batch=32):
        import numpy as np
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra
        G_ = csr_matrix((GD, GI, GP), shape=(n, n))
        K_, R_, D_ = [], [], []
        for a in range(0, len(ks), batch):
            kk = ks[a:a + batch]
            dd = dijkstra(G_, directed=False, indices=cn[kk], limit=lim)
            Dm = dd[:, bn] + cs[kk][:, None] + bsd[None, :]
            i, r = np.nonzero(Dm < lim)
            K_.append(kk[i].astype(np.int32)); R_.append(r.astype(np.int32)); D_.append(Dm[i, r].astype(np.float32))
        return np.concatenate(K_), np.concatenate(R_), np.concatenate(D_)
    parts = Parallel(n_jobs=N_JOBS)(delayed(chunk)(ks, g["data"], g["indices"], g["indptr"], L_.N, L_.C.node.values,
                                                   L_.C.snap_m.values, L_.bn, L_.bsd, PAIR_LIM)
                                    for ks in np.array_split(np.arange(L_.K), N_JOBS * 4))
    KK = np.concatenate([p[0] for p in parts]); RR = np.concatenate([p[1] for p in parts])
    DD = np.concatenate([p[2] for p in parts]); del parts
    o = np.lexsort((RR, KK)); KK, RR, DD = KK[o], RR[o], DD[o]
    np.save(OUT + "p7_dyn_kptr.npy", np.searchsorted(KK, np.arange(L_.K + 1)).astype(np.int64))
    np.save(OUT + "p7_dyn_kk.npy", KK); np.save(OUT + "p7_dyn_kr.npy", RR); np.save(OUT + "p7_dyn_kd.npy", DD)
    o = np.lexsort((KK, RR))
    np.save(OUT + "p7_dyn_bptr.npy", np.searchsorted(RR[o], np.arange(L_.NB + 1)).astype(np.int64))
    np.save(OUT + "p7_dyn_bk.npy", KK[o]); np.save(OUT + "p7_dyn_bd.npy", DD[o])
    say(f"\npairs building - point <= {PAIR_LIM:.0f} m: {len(KK):,} ({time.time()-t0:.0f} s)")
    # check against the P7 cache (pairs within each building's radius must coincide)
    X = np.load(OUT + "p7_exit_cache.npz")
    rad = L_.DCUR.max(0)
    m = DD < rad[RR]
    a = pd.DataFrame({"k": KK[m], "r": RR[m], "d": DD[m]}).merge(
        pd.DataFrame({"k": X["PC"], "r": X["PR"], "dx": X["PD"]}), on=["k", "r"], how="outer")
    say(f"  check vs p7_exit_cache: pairs within radius here {int(m.sum()):,}, P7 {len(X['PC']):,}, unmatched "
        f"{int(a.d.isna().sum() + a.dx.isna().sum())}, max |d diff| {np.nanmax(np.abs(a.d - a.dx)):.3f} m")
    del KK, RR, DD, X, a
L_.dyn_load()
say(f"pairs loaded: {len(L_.DY['kr']):,}")

# ---------- 3. checks: first step (no capex, m = 0) = P7 best replies (17b) and passive exit values (18) ----------
br = pd.read_csv(OUT + "p7_br.csv"); br = br[(br.L == "strict") & (br.model == "DIAG")].set_index(["owner", "format"])
ex = pd.read_csv(OUT + "p7_exit.csv", dtype={"id": str}).set_index("id")
CHK = []
for c in L_.SEGS:
    s = L_.Dyn(c, "DIAG", 0.0, ANN["capex0"], "real")
    wo_gap = max(np.abs(s.share(oi)[0] - L_.WO[c][:, oi]).max() for oi in range(len(L_.OWN[c])))
    for p, (o, f) in enumerate(L_.PLAYERS[c]):
        gv = s.open_vals(p)
        ko = int(np.argmax(gv))
        mine, cv = s.close_vals(p)
        e = ex.reindex(L_.S.id.values[s.ref[mine]]).exit_DIAG.values
        ok = np.isfinite(e)
        r = br.loc[(o, f)]
        CHK.append(dict(seg=c, owner=o, format=f, node=int(L_.C.node[ko]), node_17b=int(r.node), gain=gv[ko], gain_17b=r.gain,
                        close_pos=int((cv > 0).sum()), close_pos_18=int((e[ok] > 0).sum()),
                        close_maxdiff=float(np.max(np.abs(cv[ok] - e[ok]))), wo_gap=wo_gap))
        say(f"  check {c} {f:13s}: best point {L_.C.district[ko]} gain {gv[ko]/1e6:.3f} M vs 17b {r.district} "
            f"{r.gain/1e6:.3f}; close pays {CHK[-1]['close_pos']} vs 18: {CHK[-1]['close_pos_18']} (max |diff| "
            f"{CHK[-1]['close_maxdiff']/1e3:.1f}k RUB); max |share - P7 Wo| {wo_gap:.3f}")
pd.DataFrame(CHK).to_csv(OUT + "p7_dyn_check.csv", index=False)

# ---------- 4. timing probe ----------
t0 = time.time()
probe = [] if (SUMMARY_ONLY or PREPARE_ONLY or FP_STAMP) else Parallel(n_jobs=3)(delayed(L_.dyn_run)(c, "DIAG", 0.0, ANN["base"], "real", 0, burn=PROBE_R, win=PROBE_R)
                           for c in L_.SEGS)
for row, _ in probe:
    say(f"  probe {row['seg']} m=0 base capex: {row['rounds']} rounds, {row['moves']} moves in {row['sec']:.0f} s "
        f"({row['sec']/max(row['rounds'],1)*1e3:.0f} ms/round); window mean {row['total_mean']:.1f} stores")

# ---------- 5. scenario grid (restartable: finished runs are skipped) ----------
JOBS = []
for c in L_.SEGS:
    for mdl in ["DIAG", "C0"]:
        for m_ in M_GRID:
            JOBS += [(c, mdl, m_, "base", "real", sd) for sd in range(SEEDS_REAL)]
            JOBS += [(c, mdl, m_, "base", "empty", sd) for sd in range(SEEDS_EMPTY)]
    for mdl in ["DIAG_m12", "DIAG_m08"]:
        for m_ in M_GRID_MARGIN:
            JOBS += [(c, mdl, m_, "base", "real", sd) for sd in range(SEEDS_MARGIN)]
    for key in ["capex0", "capex1", "wacc-3", "wacc+3", "nominal"]:
        for m_ in M_GRID_SENS:
            JOBS += [(c, "DIAG", m_, key, "real", sd) for sd in range(SEEDS_SENS)]
BASE_COLS = ["seg", "model", "m_mult", "ann_key", "start", "seed", "converged", "outcome", "rounds", "moves", "burn",
             "win_rounds", "win_moves_per_round", "total_mean", "total_sd", "total_min", "total_max", "n_open", "n_close",
             "check_d1_gap_m", "check_best_dev", "steady_ok", "sec"]
KS = ["mean", "sd", "stores", "old_kept", "old_closed", "new_active", "new_closed", "profit"]   # mean/sd: window; rest: final
def seg_cols(c): return BASE_COLS + [f"{o}|{k}" for o, _ in L_.PLAYERS[c] for k in KS] + ["total_stores"]
RCOLS = list(dict.fromkeys(x for c in L_.SEGS for x in seg_cols(c)))   # one header for all segments (owner names per seg)
def cost(j): return (25 + 20 * j[2]) * (2 if j[4] == "empty" else 1)     # ms/round, measured 30.11 (m 0 / 4 empty / 32)
JOBS.sort(key=lambda j: (-cost(j), j))                                # longest first (shortest overall time)
if "MAX_JOBS_SET" in globals():                                       # test only: the cheapest few
    JOBS = JOBS[-MAX_JOBS_SET:]
def jkey(j): return "_".join([j[0], j[1], f"m{j[2]:g}", j[3], j[4], f"s{j[5]}"])
# work queue shared by all machines: a worker claims a job by creating claims/<key> atomically (O_EXCL), runs it, and
# commits results/<key>.csv (written to a temp name, then renamed). A crash loses only the jobs in progress.
for d in ["claims", "results", "maps", "traces", "errors"]:
    os.makedirs(os.path.join(QDIR, d), exist_ok=True)
def qp(d, k, ext=""): return os.path.join(QDIR, d, k + ext)
# REC3 (04.12): input fingerprint per job. A result counts as done only with results/<key>.fp equal to the fingerprint
# of the CURRENT inputs (lambda / C0 level, margin, stores of the segment and their rent, player areas, capex annuity,
# demand weights, engine constants). The manager (laptop) moves results computed on other inputs to stale_<time>/ and
# writes fp_manifest.json; a worker whose own fingerprints differ from the manifest (PC with old inputs) refuses to run.
def _h(a): return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:12]
def _g9(x): return f"{float(x):.9g}"
def fp_of(c, mdl, key):
    cols = L_.SEGCOL[c]
    d = dict(rho=_g9(L_.rho(mdl, c)), mu=_g9(L_.mu(mdl)), own=[str(x) for x in L_.S.owner_group.values[cols]],
             F=[_g9(x) for x in L_.S.F_month.values[cols]], players=L_.PLAYERS[c],
             area={f: _g9(L_.AREA[f]) for _, f in L_.PLAYERS[c]}, ann={f: _g9(ANN[key][f]) for _, f in L_.PLAYERS[c]},
             w=_h(L_.W[L_.SEGS.index(c)]), wo=_h(L_.WO[c]), rd=_h(L_.RD), eps=L_.EPS, burn=BURN_R, win=WIN_R,
             maxm=L_.MAX_MOVES)
    return hashlib.sha1(json.dumps(d, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
FPS = {}
for j in JOBS:
    if (j[0], j[1], j[3]) not in FPS:
        FPS[(j[0], j[1], j[3])] = fp_of(j[0], j[1], j[3])
FP = {jkey(j): FPS[(j[0], j[1], j[3])] for j in JOBS}
def fp_read(k):
    try:
        with open(qp("results", k, ".fp"), encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return None
F_MAN = os.path.join(QDIR, "fp_manifest.json")
if FP_STAMP:                                  # one-off: results on disk were computed on the current inputs (REC2 end)
    n_st = 0
    for j in JOBS:
        k = jkey(j)
        if os.path.exists(qp("results", k, ".csv")) and fp_read(k) is None:
            with open(qp("results", k, ".fp"), "w", encoding="utf-8") as fh:
                fh.write(FP[k])
            n_st += 1
    say(f"FP_STAMP: {n_st} existing results stamped with the current input fingerprints "
        f"({len(set(FP.values()))} distinct fingerprints)")
    raise SystemExit
if MANAGER:
    stale = [jkey(j) for j in JOBS if os.path.exists(qp("results", jkey(j), ".csv")) and fp_read(jkey(j)) != FP[jkey(j)]]
    if stale:
        sd_ = os.path.join(QDIR, "stale_" + time.strftime("%Y%m%d_%H%M%S"))
        for d in ["results", "maps", "traces", "claims", "errors"]:
            os.makedirs(os.path.join(sd_, d), exist_ok=True)
        for k in stale:
            for d, ext in [("results", ".csv"), ("results", ".fp"), ("maps", ".csv"), ("traces", ".csv"), ("claims", ""),
                           ("errors", ".txt")]:
                if os.path.exists(qp(d, k, ext)):
                    shutil.move(qp(d, k, ext), os.path.join(sd_, d, k + ext))
        say(f"MANAGER: {len(stale)} results computed on other inputs moved to {sd_}: " + ", ".join(
            f"{a} {b}" for a, b in pd.Series(["_".join(k.split("_")[:2]) for k in stale]).value_counts().items()))
    for k in os.listdir(os.path.join(QDIR, "claims")):              # claims of finished jobs: not needed any more
        if os.path.exists(qp("results", k, ".csv")):
            os.remove(qp("claims", k))
    with open(F_MAN + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(FP, fh)
    os.replace(F_MAN + ".tmp", F_MAN)
elif not SUMMARY_ONLY:
    if not os.path.exists(F_MAN):
        say("no fp_manifest.json in the queue: start the laptop first (25_rec3_chain.py / 20d_prepare.py)"); raise SystemExit
    man = json.load(open(F_MAN, encoding="utf-8"))
    bad = [k for k in FP if man.get(k) != FP[k]]
    if bad:
        say(f"STOP: {len(bad)} job fingerprints differ from the laptop's manifest (e.g. {bad[0]}): this machine has old "
            f"inputs or code -> rerun pc_run.bat (it pulls transfer_pc) after the laptop re-packed it")
        raise SystemExit
def done(k): return os.path.exists(qp("results", k, ".csv")) and fp_read(k) == FP[k]
n_rel = 0
if not SUMMARY_ONLY:                                                  # own claims without a result = killed earlier -> free
    for k in os.listdir(os.path.join(QDIR, "claims")):
        try:
            with open(qp("claims", k), encoding="utf-8") as fh:
                host = fh.read().split(" ")[0]
        except OSError:
            continue
        if host == HOST and not os.path.exists(qp("results", k, ".csv")):
            os.remove(qp("claims", k)); n_rel += 1
n_done = sum(done(jkey(j)) for j in JOBS)
say(f"\nscenario grid: {len(JOBS)} runs, done {n_done}, queue {QDIR}, host {HOST}, {N_JOBS} workers, own stale claims "
    f"released {n_rel}; burn-in {BURN_R} rounds, window {WIN_R} rounds")
if not SUMMARY_ONLY:                                                  # job list for the progress monitor 20f_progress.py
    pd.DataFrame([dict(key=jkey(j), cost=cost(j), seg=j[0], model=j[1], m_mult=j[2], ann_key=j[3], start=j[4], seed=j[5])
                  for j in JOBS]).to_csv(os.path.join(QDIR, f"jobs_{HOST}.tmp"), index=False)
    os.replace(os.path.join(QDIR, f"jobs_{HOST}.tmp"), os.path.join(QDIR, "jobs.csv"))
def n_results(): return sum(f.endswith(".csv") for f in os.listdir(os.path.join(QDIR, "results")))


def task(i):
    """claim the first free job (longest first) and run it; returns (key, row or None, message)"""
    host = HOST                                                     # REC3: label of this worker process
    for j in JOBS:
        k = jkey(j)
        if done(k):
            continue
        try:
            fd = os.open(qp("claims", k), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:                                                      # claim of a dead machine: steal after STALE_H
                if time.time() - os.path.getmtime(qp("claims", k)) > STALE_H * 3600:
                    os.remove(qp("claims", k))
            except OSError:
                pass
            continue
        os.write(fd, f"{host} {time.strftime('%Y-%m-%d %H:%M:%S')}".encode()); os.close(fd)
        c, mdl, m_, key, start, sd = j
        try:
            row, mp, tr = L_.dyn_run(c, mdl, m_, ANN[key], start, sd, keep_map=(sd == 0), burn=BURN_R, win=WIN_R, trace=True)
        except Exception as e:                                        # keep the queue going; the error is kept on disk
            with open(qp("errors", k, ".txt"), "w", encoding="utf-8") as fh:
                fh.write(f"{host} {e!r}")
            os.remove(qp("claims", k))
            return k, None, f"ERROR {e!r}"
        row["host"] = host
        tr.insert(4, "model", mdl); tr.insert(5, "ann_key", key)
        tr.to_csv(qp("traces", k, ".csv.tmp"), index=False); os.replace(qp("traces", k, ".csv.tmp"), qp("traces", k, ".csv"))
        if mp is not None:
            mp.insert(2, "ann_key", key)
            mp.to_csv(qp("maps", k, ".csv.tmp"), index=False); os.replace(qp("maps", k, ".csv.tmp"), qp("maps", k, ".csv"))
        with open(qp("results", k, ".fp"), "w", encoding="utf-8") as fh:   # REC3: fingerprint first, then the commit
            fh.write(FP[k])
        pd.DataFrame([row]).reindex(columns=RCOLS + ["host"]).to_csv(qp("results", k, ".csv.tmp"), index=False)
        os.replace(qp("results", k, ".csv.tmp"), qp("results", k, ".csv"))   # commit
        return k, row, "ok"
    return None, None, "queue empty"


if PREPARE_ONLY:
    say(f"PREPARE_ONLY: queue ready ({n_done} of {len(JOBS)} results valid for the current inputs), manifest written")
    raise SystemExit
t0 = time.time(); n = 0
if not SUMMARY_ONLY:
    for k, row, msg in Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(delayed(task)(i) for i in range(len(JOBS))):
        if k is None:
            continue
        n += 1
        if row is None:
            say(f"  {k}: {msg}")
        else:                                                         # one line per finished run; ETA: 20f_progress.py
            n_all = n_results()
            say(f"  {time.strftime('%H:%M')} [{n_all}/{len(JOBS)} = {n_all/len(JOBS):.0%} all machines | {n} here, "
                f"{(time.time()-t0)/60:.0f} min] {k}: {row['total_mean']:.1f} stores (sd {row['total_sd']:.1f}), "
                f"{row['outcome']}, {row['sec']/60:.1f} min")
    n_all = sum(done(jkey(j)) for j in JOBS)
    say(f"this machine: {n} runs in {(time.time()-t0)/60:.0f} min; all machines: {n_all} / {len(JOBS)} done")
    if n_all < len(JOBS):
        say("  other machines still running (or jobs failed: see errors/) -> run 20d_summary.py when all are done")
        raise SystemExit
    if "MAX_JOBS_SET" in globals():                                     # test run: never overwrite the real summary
        say("  test run (MAX_JOBS_SET): summary skipped"); raise SystemExit

# ---------- 6. summary + implied cost ----------
import glob
def cat(d):
    fs = sorted(glob.glob(os.path.join(QDIR, d, "*.csv")))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
R = cat("results")
if SUMMARY_ONLY:                                                      # REC3: every merged result must match the inputs
    nv = sum(done(jkey(j)) for j in JOBS)
    if nv < len(JOBS) or len(R) != len(JOBS):
        say(f"STOP summary: {nv} valid results of {len(JOBS)} jobs, {len(R)} files in results/"); raise SystemExit(1)
say(f"\nresults: {len(R)} runs of {len(JOBS)} ({R.host.value_counts().to_dict() if len(R) else {}})")
R.to_csv(OUT + "p7_dyn_runs.csv", index=False)
cat("maps").to_csv(OUT + "p7_dyn_maps.csv", index=False)
cat("traces").to_csv(OUT + "p7_dyn_traces.csv", index=False)
real_n = L_.S.groupby(["segment", "owner_group"]).size()
say("\n=== long-run stores: mean over the averaging window and seeds; real in brackets ===")
IMP = []
for (c, mdl, key, start), d in R.groupby(["seg", "model", "ann_key", "start"]):
    owners = [o for o, _ in L_.PLAYERS[c]]
    agg = d.groupby("m_mult")[[f"{o}|mean" for o in owners] + ["total_mean", "moves"]].mean()
    conv = d.groupby("m_mult").steady_ok.mean(); sdv = d.groupby("m_mult").total_mean.std()
    say(f"  {c} {mdl} {key} start={start}: " + " | ".join(
        f"m={m_:g}: " + ", ".join(f"{o} {agg.loc[m_, f'{o}|mean']:.0f}" for o in owners) + f" (seed sd {sdv[m_]:.1f}, steady {conv[m_]:.0%})"
        for m_ in agg.index) + "  [real: " + ", ".join(f"{o} {real_n.get((c, o), 0)}" for o in owners) + "]")
    for who in owners + ["total"]:
        y = agg[f"{who}|mean"] if who != "total" else agg.total_mean
        target = real_n.get((c, who), 0) if who != "total" else sum(real_n.get((c, o), 0) for o in owners)
        ms, ys = np.array(agg.index), y.values
        hit = np.nan
        for i in range(len(ms) - 1):                               # first crossing, linear in log(1 + m)
            if (ys[i] - target) * (ys[i + 1] - target) <= 0 and ys[i] != ys[i + 1]:
                a0, a1 = np.log1p(ms[i]), np.log1p(ms[i + 1])
                hit = float(np.expm1(a0 + (target - ys[i]) / (ys[i + 1] - ys[i]) * (a1 - a0))); break
        IMP.append(dict(seg=c, model=mdl, ann_key=key, start=start, who=who, real=target, m_star=hit,
                        n_at_m0=float(ys[0]), n_at_mmax=float(ys[-1])))
IMP = pd.DataFrame(IMP)
IMP.to_csv(OUT + "p7_dyn_implied.csv", index=False)
say("\n=== implied other fixed costs m* (x rent) at which the steady-state number of stores = real ===")
for r in IMP[IMP.who == "total"].itertuples():
    say(f"  {r.seg} {r.model} {r.ann_key} {r.start}: m* = {r.m_star:.2f} (stores at m=0 {r.n_at_m0:.0f}, at m=max "
        f"{r.n_at_mmax:.0f}, real {r.real})")
say("\nwritten: p7_dyn_runs.csv, p7_dyn_maps.csv, p7_dyn_implied.csv, p7_dyn_wacc.csv, p7_dyn_check.csv")
