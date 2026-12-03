### .venv\Scripts\python.exe model\20b_repeat_test.py
# P7d: is a 3-fold repetition enough to call a best-reply cycle? 36 settings (L/M/H x m 0,1,4 x real/empty x 2 seeds),
# DIAG, base capex, stop at 3 vs 30 repetitions of a state. Out: model/data/p7_dyn_reptest.csv (copied from scratch run 30.11).
# NOT RERUNNABLE (FIG2, 03.12): p7_dynlib dropped the repeat-stop rule (REPEAT_N, cycle_len) after this test, so the script
# fails with KeyError 'cycle_len'. The csv is kept as a historical diagnostic of the dropped rule (pre-REC2 lambda_M).
import os, time
os.environ["PYTHONPATH"] = os.path.abspath("model")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
r = 0.061; a = r / (1 - (1 + r) ** -10) / 12
def one(c, m_, st, sd, rep):
    import sys; import os; sys.path.insert(0, os.path.abspath("model")); import p7_dynlib as L_
    L_.REPEAT_N = rep; L_.KEEP_STATES = 400
    ann = {f: 0.5 * 202e3 * L_.AREA[f] * a for cc in L_.SEGS for _, f in L_.PLAYERS[cc]}; ann["_key"] = "base"
    row, _ = L_.dyn_run(c, "DIAG", m_, ann, st, sd, max_moves=20000)
    return dict(seg=c, m=m_, start=st, seed=sd, rep=rep, outcome=row["outcome"], rounds=row["rounds"], moves=row["moves"],
                cyc=row["cycle_len"], flip=row["cyc_flip"], tot=row["total_stores"], tmin=row["cyc_tot_min"], tmax=row["cyc_tot_max"],
                dev=row["check_best_dev"] / 1e6, sec=row["sec"])
jobs = [(c, m_, st, sd, rep) for c in ["L", "M", "H"] for m_ in [0.0, 1.0, 4.0] for st in ["real", "empty"] for sd in [0, 1]
        for rep in [3, 30]]
t0 = time.time()
R = pd.DataFrame(Parallel(n_jobs=8)(delayed(one)(*j) for j in jobs))
R.to_csv("model/data/p7_dyn_reptest.csv", index=False)
k = ["seg", "m", "start", "seed"]
W = R[R.rep == 3].merge(R[R.rep == 30], on=k, suffixes=("_3", "_30"))
pd.set_option("display.width", 250)
print(W[k + ["outcome_3", "tot_3", "rounds_3", "cyc_3", "outcome_30", "tot_30", "tmin_30", "tmax_30", "rounds_30", "cyc_30", "flip_30"]].to_string(index=False))
print("same outcome:", (W.outcome_3 == W.outcome_30).mean(), "| |tot diff| max", (W.tot_3 - W.tot_30).abs().max(),
      "| steady with 30:", (W.outcome_30 == "steady").sum(), f"| {time.time()-t0:.0f} s")
