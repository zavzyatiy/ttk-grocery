### .venv\Scripts\python.exe model\24_rec_b2_dyn.py
# REC B2, dynamics part (owner 2026-12-03): implied other fixed costs m* at the UPPER Moscow coefficient k (lambda_c
# VAT+MOSCOW_high: L 0.342 -> 0.497, M 0.708 -> 0.912 after REC2 Eurospar k (was 0.635 -> 0.806); H unchanged -> not run). Same engine as 20_dynamics.py
# (p7_dynlib.dyn_run, untouched; every worker task overrides p7_dynlib.LAM before building the state), same grid as the
# P7e base: model DIAG, start "real", capex annuity "base", M_GRID x 3 seeds, burn 1000 + window 1000 rounds.
# CHECK first: one base-k run (L, m 0.5, seed 0) must equal its row in p7_dyn_runs.csv.
# m* = first crossing of the window-mean store count with today's count, linear in log(1 + m) (as 20_dynamics.py).
# Needs model/data/p7_dyn_*.npy (written by 20_dynamics.py). Out: model/data/rec_b2_dyn_runs.csv (appended as runs
# finish -> restartable; rec_b2_dyn_runs_L.csv / _M.csv), rec_b2_dyn_implied.csv, rec_b2_dyn_log.txt
import os
os.environ["PYTHONPATH"] = os.path.abspath("model")
import sys
sys.path.insert(0, os.path.abspath("model"))
import json
import hashlib
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import p7_dynlib as L_

OUT = "model/data/"
N_JOBS = 10
SEGS_RUN = ["L", "M", "H"]           # REC3: + H (KM changed k of ВкусВилл / Азбука вкуса -> H upper k differs)
FP_STAMP = globals().get("FP_STAMP_SET", False)   # REC3: stamp the existing run files with the current inputs, exit
M_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0]   # = 20_dynamics.M_GRID
SEEDS = 3
CAPEX_NEW_SHARE, LIFE_Y = 0.5, 10                                          # = 20_dynamics.py
F_RUNS = OUT + "rec_b2_dyn_runs_{}.csv"           # one file per segment (L and M rows have different columns)
F_FP = OUT + "rec_b2_dyn_fp.json"                 # REC3: input fingerprint per segment of the rows in F_RUNS
def load_runs():
    fs = [F_RUNS.format(c) for c in SEGS_RUN if os.path.exists(F_RUNS.format(c))]
    if not fs:
        return pd.DataFrame(columns=["variant", "seg", "m_mult", "seed"])
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
def append_run(row):
    f = F_RUNS.format(row["seg"])
    pd.DataFrame([row]).to_csv(f, mode="a", header=not os.path.exists(f), index=False)
log = open(OUT + "rec_b2_dyn_log.txt", "a", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

cat = pd.read_csv(OUT + "calib_c0_category.csv")
def lam_of(v):
    return cat[(cat.variant == v) & (cat.scope == "all538")].set_index("segment").lambda_c.to_dict()
LAMS = {"BASE": lam_of("VAT+MOSCOW"), "HIGH": lam_of("VAT+MOSCOW_high")}

# capex annuity "base", as 20_dynamics.py section 1 (inputs: p7_dyn_wacc.csv written there, MOEX files)
W = pd.read_csv(OUT + "p7_dyn_wacc.csv")
zc = json.load(open("data/external/wacc/moex_zcyc_2026-11-27.json", encoding="utf-8"))
RF7 = {r[2]: r[3] for r in zc["yearyields"]["data"]}[7.0] / 100
tq = json.load(open("data/external/wacc/moex_tqob_2026-11-27.json", encoding="utf-8"))
md = {r[0]: r for r in tq["marketdata"]["data"]}
RF_REAL = float(np.mean([md[s][1] for s in ["SU52004RMFS7", "SU52005RMFS4"] if md.get(s) and md[s][1]])) / 100
PI_BE = (1 + RF7) / (1 + RF_REAL) - 1
wts = W.market_cap_bn + W.net_debt_bn
WACC_REAL = (1 + float((W.wacc_nominal * wts).sum() / wts.sum())) / (1 + PI_BE) - 1
xm = W[W.ticker.isin(["X5", "MGNT"])]
CPM2_UP = float(np.mean(list(xm.capex_per_m2_2024) + list(xm.capex_per_m2_2025)))
ann_r = WACC_REAL / (1 - (1 + WACC_REAL) ** -LIFE_Y) / 12
FMTS = [f for c in L_.SEGS for _, f in L_.PLAYERS[c]]
ANN = {f: CAPEX_NEW_SHARE * CPM2_UP * L_.AREA[f] * ann_r for f in FMTS}; ANN["_key"] = "base"
say(f"\n##### run {time.strftime('%Y-%m-%d %H:%M')} #####")
say(f"WACC real {WACC_REAL*100:.2f} %, capex {CPM2_UP/1e3:.0f}k/m2 -> annuity Пятёрочка {ANN['Пятёрочка']/1e6:.2f} M/mo "
    f"(p7_dyn_log: 6.1 %, 202k, 0.63); lambda BASE {LAMS['BASE']['L']:.3f}/{LAMS['BASE']['M']:.3f}, HIGH "
    f"{LAMS['HIGH']['L']:.3f}/{LAMS['HIGH']['M']:.3f} (L/M)")

# REC3 (04.12): input fingerprint per segment (upper-k lambda, stores of the segment and their rent, player areas,
# capex annuity, demand weights, engine constants). A segment file computed on other inputs is moved aside and rerun.
def _h(a): return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:12]
def _g9(x): return f"{float(x):.9g}"
def fp_seg(c):
    cols = L_.SEGCOL[c]
    d = dict(rho={v: _g9(LAMS[v][c] * L_.PB[c] / L_.VAT) for v in LAMS}, mu=_g9(L_.mu("DIAG")),
             own=[str(x) for x in L_.S.owner_group.values[cols]], F=[_g9(x) for x in L_.S.F_month.values[cols]],
             players=L_.PLAYERS[c], area={f: _g9(L_.AREA[f]) for _, f in L_.PLAYERS[c]},
             ann={f: _g9(ANN[f]) for _, f in L_.PLAYERS[c]}, w=_h(L_.W[L_.SEGS.index(c)]), wo=_h(L_.WO[c]), rd=_h(L_.RD),
             eps=L_.EPS, burn=L_.BURN_R, win=L_.WIN_R, maxm=L_.MAX_MOVES)
    return hashlib.sha1(json.dumps(d, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
FPC = {c: fp_seg(c) for c in SEGS_RUN}
FPD = json.load(open(F_FP, encoding="utf-8")) if os.path.exists(F_FP) else {}
if FP_STAMP:
    for c in SEGS_RUN:
        if os.path.exists(F_RUNS.format(c)) and c not in FPD:
            FPD[c] = FPC[c]; say(f"FP_STAMP: {F_RUNS.format(c)} stamped {FPC[c]}")
    json.dump(FPD, open(F_FP, "w", encoding="utf-8"), indent=1)
    raise SystemExit
for c in SEGS_RUN:
    f = F_RUNS.format(c)
    if os.path.exists(f) and FPD.get(c) != FPC[c]:
        dst = f.replace(".csv", f"_stale_{time.strftime('%Y%m%d_%H%M%S')}.csv")
        os.replace(f, dst); say(f"REC3: {f} was computed on other inputs -> moved to {dst}, segment {c} reruns")
    FPD[c] = FPC[c]
json.dump(FPD, open(F_FP, "w", encoding="utf-8"), indent=1)

def task(var, c, m_, seed):
    import p7_dynlib as M_
    lam = LAMS[var]
    if M_.LAM != lam:
        M_.LAM.clear(); M_.LAM.update(lam)
    row, _ = M_.dyn_run(c, "DIAG", m_, ANN, "real", seed)
    row["variant"] = var
    return row

# ---------- check: base k reproduces P7e ----------
old = pd.read_csv(OUT + "p7_dyn_runs.csv")
o = old[(old.seg == "L") & (old.model == "DIAG") & (old.ann_key == "base") & (old.start == "real") & (old.m_mult == 0.5)
        & (old.seed == 0)].iloc[0]
done = load_runs()
if not ((done.variant == "BASE") & (done.seg == "L")).any():
    r = Parallel(n_jobs=1)([delayed(task)("BASE", "L", 0.5, 0)])[0]
    append_run(r)
    done = load_runs()
r = done[(done.variant == "BASE") & (done.seg == "L")].iloc[0]
same = abs(r.total_mean - o.total_mean) < 1e-9 and r.moves == o.moves
say(f"CHECK base k L m=0.5 seed 0: total_mean {r.total_mean:.3f} vs p7_dyn_runs {o.total_mean:.3f}, moves {r.moves} vs "
    f"{o.moves} -> {'IDENTICAL' if same else 'DIFFERENT'}")
if not same:
    raise SystemExit("base check failed: engine or inputs differ from P7e")

# ---------- grid at the upper k ----------
JOBS = [("HIGH", c, m_, sd) for c in SEGS_RUN for m_ in M_GRID for sd in range(SEEDS)]
have = set(zip(done.variant, done.seg, done.m_mult.round(4), done.seed))
JOBS = [j for j in JOBS if (j[0], j[1], round(j[2], 4), j[3]) not in have]
JOBS.sort(key=lambda j: -(25 + 20 * j[2]))                                  # longest first (20_dynamics cost)
say(f"grid HIGH: {len(JOBS)} runs left, {N_JOBS} workers")
t0 = time.time(); n = 0
for row in Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(delayed(task)(*j) for j in JOBS):
    append_run(row)
    n += 1
    say(f"  {time.strftime('%H:%M')} [{n}/{len(JOBS)}, {(time.time()-t0)/60:.0f} min] {row['seg']} m={row['m_mult']:g} "
        f"seed {row['seed']}: {row['total_mean']:.1f} stores, {row['sec']/60:.1f} min")

# ---------- implied m* ----------
R = load_runs()
R = R[R.variant == "HIGH"]
real_n = L_.S.groupby(["segment", "owner_group"]).size()
base_imp = pd.read_csv(OUT + "p7_dyn_implied.csv")
base_imp = base_imp[(base_imp.model == "DIAG") & (base_imp.ann_key == "base") & (base_imp.start == "real")]
IMP = []
for c, d in R.groupby("seg"):
    owners = [o_ for o_, _ in L_.PLAYERS[c]]
    agg = d.groupby("m_mult")[[f"{o_}|mean" for o_ in owners] + ["total_mean"]].mean()
    say(f"\n{c} HIGH k, window-mean stores by m: " + " | ".join(
        f"m={m_:g}: " + ", ".join(f"{o_} {agg.loc[m_, f'{o_}|mean']:.0f}" for o_ in owners) for m_ in agg.index)
        + "  [real: " + ", ".join(f"{o_} {real_n.get((c, o_), 0)}" for o_ in owners) + "]")
    for who in owners + ["total"]:
        y = agg[f"{who}|mean"] if who != "total" else agg.total_mean
        target = real_n.get((c, who), 0) if who != "total" else sum(real_n.get((c, o_), 0) for o_ in owners)
        ms, ys = np.array(agg.index), y.values
        hit = np.nan
        for i in range(len(ms) - 1):
            if (ys[i] - target) * (ys[i + 1] - target) <= 0 and ys[i] != ys[i + 1]:
                a0, a1 = np.log1p(ms[i]), np.log1p(ms[i + 1])
                hit = float(np.expm1(a0 + (target - ys[i]) / (ys[i + 1] - ys[i]) * (a1 - a0))); break
        b = base_imp[(base_imp.seg == c) & (base_imp.who == who)].m_star
        IMP.append(dict(seg=c, who=who, real=target, m_star_high=hit, m_star_base=float(b.iloc[0]) if len(b) else np.nan,
                        n_at_m0=float(ys[0]), n_at_mmax=float(ys[-1])))
        say(f"  m* {c} {who}: base {IMP[-1]['m_star_base']:.2f} -> HIGH k {hit:.2f} (real {target})")
pd.DataFrame(IMP).to_csv(OUT + "rec_b2_dyn_implied.csv", index=False)
say("written: rec_b2_dyn_runs_L.csv, rec_b2_dyn_runs_M.csv, rec_b2_dyn_implied.csv")
log.close()
