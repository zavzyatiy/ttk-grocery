### .venv\Scripts\python.exe model\19b_preempt.py
# P7: preemption value of keeping a store, corrected measure (2026-11-30). Replaces part 1 of 19_exit_game.py.
# exit_passive    = rent saved - margin on demand lost to rivals, rivals do nothing;
# exit_with_reply = same, but each rival best-responds to the map after my exit, NET of what that rival would do anyway
#                   on the map without my exit (difference in differences); the most harmful rival is reported;
# preemption      = exit_passive - exit_with_reply (how much the threat of a rival's entry is worth to the store).
# Needs model/data/p7_exit_cache.npz (19_exit_game.py). Out: model/data/p7_exit_preempt.csv, p7_preempt_log.txt
import os
os.environ["PYTHONPATH"] = os.path.abspath("model")
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import p7_exitlib as L_

OUT = "model/data/"
MODELS = ["DIAG", "C0", "DIAG_m12", "DIAG_m08"]
N_JOBS = 8
log = open(OUT + "p7_preempt_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

PRE = []
for mdl in MODELS:
    t0 = time.time()
    rows = sum(Parallel(n_jobs=N_JOBS)(delayed(L_.preempt_chunk)(js, mdl)
                                       for js in np.array_split(np.arange(len(L_.S)), N_JOBS * 3)), [])
    P_ = pd.DataFrame(rows)
    PRE += rows
    say(f"{mdl} ({time.time()-t0:.0f} s): exit pays with rivals passive {int((P_.exit_passive > 0).sum())} / {len(P_)}; "
        f"with the rival's reply {int((P_.exit_with_reply > 0).sum())}; preemption value median "
        f"{P_.preemption.median()/1e6:.2f} M₽/mo, p90 {P_.preemption.quantile(.9)/1e6:.2f}, zero for "
        f"{(P_.preemption.abs() < 1).mean()*100:.0f}% of stores")
    for k, d in P_.groupby("owner"):
        say(f"    {k}: stores {len(d)}, exit pays {int((d.exit_passive > 0).sum())} -> {int((d.exit_with_reply > 0).sum())}, "
            f"median preemption {d.preemption.median()/1e6:.2f} M₽/mo; typical rival reply: "
            f"{d.rival_action.value_counts().index[0] if len(d) else '-'}")
pd.DataFrame(PRE).to_csv(OUT + "p7_exit_preempt.csv", index=False)
say("written: p7_exit_preempt.csv")
