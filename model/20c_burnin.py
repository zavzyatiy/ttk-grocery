### .venv\Scripts\python.exe model\20c_burnin.py
# P7d: how long is the burn-in of the entry/exit dynamics and how long must the averaging window be?
# Random player order -> the dynamics is a Markov chain over store maps; it almost never rests (best-reply cycles), so a
# run is summarised MCMC-style: discard BURN rounds, average store counts over WIN rounds. Here: long traces (R_LONG
# rounds) for L/M/H x m 0,1,4 x real/empty x 3 seeds (DIAG, base capex), block means of the total store count, and
# the first round after which every later block mean stays within TOL stores of the tail mean (= burn-in), plus the
# between-seed spread of tail means (Gelman-Rubin spirit).
# In : as 20_dynamics.py (pairs p7_dyn_*.npy must exist). Out: model/data/p7_dyn_traces_diag.csv, p7_dyn_burnin.csv
import os
import sys
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

OUT = "model/data/"
MODEL_DIR = os.path.abspath("model")
N_JOBS = 8
R_LONG = 3000
BLOCK = 100
TAIL = 1000                          # tail used as reference mean
TOL = 2.0                            # stores
SEGS = ["L", "M", "H"]
M_LIST = [0.0, 1.0, 4.0]
SEEDS = [0, 1, 2]
WACC_REAL, LIFE_Y, CPM2_UP, SHARE = 0.061, 10, 202e3, 0.5    # base annuity as in 20_dynamics.py (p7_dyn_wacc.csv)


def one(c, m_, st, sd):
    sys.path.insert(0, MODEL_DIR)
    import p7_dynlib as L_
    a = WACC_REAL / (1 - (1 + WACC_REAL) ** -LIFE_Y) / 12
    ann = {f: SHARE * CPM2_UP * L_.AREA[f] * a for cc in L_.SEGS for _, f in L_.PLAYERS[cc]}; ann["_key"] = "base"
    row, _, tr = L_.dyn_run(c, "DIAG", m_, ann, st, sd, burn=R_LONG, win=0, trace=True)
    tr["total"] = tr.iloc[:, 6:].sum(1)
    return row, tr[["seg", "m_mult", "start", "seed", "round", "moves", "total"]]


t0 = time.time()
jobs = [(c, m_, st, sd) for c in SEGS for m_ in M_LIST for st in ["real", "empty"] for sd in SEEDS]
res = Parallel(n_jobs=N_JOBS)(delayed(one)(*j) for j in jobs)
TR = pd.concat([r[1] for r in res], ignore_index=True)
TR.to_csv(OUT + "p7_dyn_traces_diag.csv", index=False)
print(f"{len(jobs)} traces x {R_LONG} rounds in {time.time()-t0:.0f} s")

B = []
for (c, m_, st, sd), d in TR.groupby(["seg", "m_mult", "start", "seed"]):
    y = d.total.values
    if len(y) < R_LONG:                                    # true steady state reached
        B.append(dict(seg=c, m_mult=m_, start=st, seed=sd, steady_at=len(y), burn=len(y), tail_mean=y[-1], tail_sd=0.0)); continue
    ref = y[-TAIL:].mean()
    bm = np.array([y[i:i + BLOCK].mean() for i in range(0, len(y), BLOCK)])
    bad = np.flatnonzero(np.abs(bm - ref) > TOL)
    burn = 0 if len(bad) == 0 else int((bad.max() + 1) * BLOCK)
    B.append(dict(seg=c, m_mult=m_, start=st, seed=sd, steady_at=np.nan, burn=burn, tail_mean=ref, tail_sd=y[-TAIL:].std(),
                  mean_1000_2000=y[1000:2000].mean(), mean_2000_3000=y[2000:].mean()))
B = pd.DataFrame(B)
B.to_csv(OUT + "p7_dyn_burnin.csv", index=False)
pd.set_option("display.width", 200)
print(B.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
g = B.groupby(["seg", "m_mult", "start"]).tail_mean.agg(["mean", "min", "max"])
print("\nbetween-seed spread of tail means:\n", g.to_string(float_format=lambda v: f"{v:.1f}"))
print(f"\nburn-in (rounds until block means stay within {TOL:g} stores of the tail mean): median {B.burn.median():.0f}, "
      f"90 % {B.burn.quantile(.9):.0f}, max {B.burn.max():.0f}")
