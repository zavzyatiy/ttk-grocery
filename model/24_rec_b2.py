### .venv\Scripts\python.exe model\24_rec_b2.py
# REC B2 (2026-12-03): closures and games with exit at the UPPER Moscow level coefficient k (Пятёрочка 2.38,
# Перекрёсток 2.23, Магнит 3.19; level_coef.csv 'high'). k enters P7 only through lambda_c (calib_c0_category.csv,
# variant VAT+MOSCOW -> VAT+MOSCOW_high, scope all538): L 0.342 -> 0.497, M 0.635 -> 0.806, H unchanged.
# Same code as 19b_preempt.py (closures) and 19_exit_game.py part 2 (L with exit, exact reaction functions; M with exit,
# BR dynamics), p7_exitlib untouched: every worker task overrides p7_exitlib.LAM before running.
# Pass BASE first (must reproduce p7_preempt_log: X5 86 of 140 at 25 %), then HIGH.
# Out: model/data/rec_b2_log.txt, rec_b2_preempt.csv, rec_b2_eq.csv
import os
os.environ["PYTHONPATH"] = os.path.abspath("model")
import sys
sys.path.insert(0, os.path.abspath("model"))
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import p7_exitlib as L_
from ckpt import ck                     # REC3: phase checkpoints when run by 25_rec3_chain.py (CKPT_DIR)

OUT = "model/data/"
N_JOBS = 8
M_STARTS, SEED = 300, 0
cat = pd.read_csv(OUT + "calib_c0_category.csv")
def lam_of(v):
    return cat[(cat.variant == v) & (cat.scope == "all538")].set_index("segment").lambda_c.to_dict()
LAMS = {"BASE": lam_of("VAT+MOSCOW"), "HIGH": lam_of("VAT+MOSCOW_high")}
PRE_MODELS = ["DIAG", "DIAG_m12", "DIAG_m08"]
EQ_L_MODELS = ["DIAG", "DIAG_m12", "DIAG_m08"]
EQ_M_MODELS = ["DIAG", "DIAG_m12", "DIAG_m08"]
log = open(OUT + "rec_b2_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

def task(lam, fn, *args):
    import p7_exitlib as M_
    if M_.LAM != lam:
        M_.LAM.clear(); M_.LAM.update(lam); M_.BR0.clear()
    return getattr(M_, fn)(*args)

say("lambda_c BASE", {k: round(v, 3) for k, v in LAMS["BASE"].items()}, "| HIGH",
    {k: round(v, 3) for k, v in LAMS["HIGH"].items()})
K, S = L_.K, L_.S
PRE, EQ = [], []
for var in ["BASE", "HIGH"]:
    lam = LAMS[var]
    say(f"\n######## {var} ########")
    for mdl in PRE_MODELS:
        t0 = time.time()
        rows = ck(f"pre_{var}_{mdl}", lambda: sum(Parallel(n_jobs=N_JOBS)(delayed(task)(lam, "preempt_chunk", js, mdl)
                                           for js in np.array_split(np.arange(len(S)), N_JOBS * 3)), []))
        P_ = pd.DataFrame(rows); P_["variant"] = var
        PRE.append(P_)
        say(f"closures {mdl} ({time.time()-t0:.0f} s): exit pays (rivals passive) {int((P_.exit_passive > 0).sum())} / "
            f"{len(P_)}, with reply {int((P_.exit_with_reply > 0).sum())}; by owner: "
            + ", ".join(f"{k} {int((d.exit_passive > 0).sum())}/{len(d)}" for k, d in P_.groupby("owner")))
        x5 = P_[P_.owner == "X5"]
        say("    X5 by chain: " + ", ".join(f"{k} {int((d.exit_passive > 0).sum())}/{len(d)}" for k, d in x5.groupby("chain")))
    if var == "BASE":
        continue                                                  # games: base numbers are in p7_exit_log.txt
    c = "L"; ci = L_.SEGS.index(c)
    A_, B_ = L_.PLAYERS[c]
    chA = [-1] + list(range(K)) + list(K + L_.OWNCOL[(c, A_[0])])
    chB = [-1] + list(range(K)) + list(K + L_.OWNCOL[(c, B_[0])])
    for mdl in EQ_L_MODELS:
        t0 = time.time()
        RA = ck(f"ra_{var}_{mdl}", lambda: sum(Parallel(n_jobs=N_JOBS)(delayed(task)(lam, "react_chunk", ci, c, 0, 1, b, mdl)
                                         for b in np.array_split(chB, N_JOBS * 4)), []))
        RB = ck(f"rb_{var}_{mdl}", lambda: sum(Parallel(n_jobs=N_JOBS)(delayed(task)(lam, "react_chunk", ci, c, 1, 0, b, mdl)
                                         for b in np.array_split(chA, N_JOBS * 4)), []))
        bra = {int(y): (int(s), v + cm) for y, s, v, cm in RA}
        brb = {int(y): (int(s), v + cm) for y, s, v, cm in RB}
        eqs = [(bra[y][0], y) for y in chB if bra[y][0] in brb and brb[bra[y][0]][0] == y]
        nclose = sum(1 for y in chB if bra[y][0] >= K), sum(1 for y in chA if brb[y][0] >= K)
        say(f"\n=== L {mdl} HIGH k with exit ({time.time()-t0:.0f} s): pure equilibria {len(eqs)}; best reply is a "
            f"closure for {nclose[0]} / {nclose[1]} of rival choices; X5 reply to Магнит status quo: "
            f"{L_.sname(bra[-1][0])} ({bra[-1][1]/1e6:+.2f}) ===")
        for xa, yb in eqs:
            say(f"     {A_[0]}: {L_.sname(xa)}; {B_[0]}: {L_.sname(yb)} | M₽/mo {A_[0]} {bra[yb][1]/1e6:+.2f}, "
                f"{B_[0]} {brb[xa][1]/1e6:+.2f}")
            EQ.append(dict(variant=var, seg=c, model=mdl, n_found=len(eqs),
                           profile=f"{A_[0]}: {L_.sname(xa)}; {B_[0]}: {L_.sname(yb)}",
                           payoffs=f"{A_[0]} {bra[yb][1]/1e6:+.2f}; {B_[0]} {brb[xa][1]/1e6:+.2f}"))
        if not eqs:
            EQ.append(dict(variant=var, seg=c, model=mdl, n_found=0, profile="no pure equilibrium"))
    c = "M"; ci = L_.SEGS.index(c)
    for mdl in EQ_M_MODELS:
        t0 = time.time()
        out = ck(f"m_{var}_{mdl}", lambda: Parallel(n_jobs=N_JOBS)(delayed(task)(lam, "dynamics", ci, c, mdl, SEED + s) for s in range(M_STARTS)))
        found = {}
        for prof, pays in out:
            if prof is not None:
                found.setdefault(prof, [pays, 0])[1] += 1
        say(f"\n=== M {mdl} HIGH k with exit: {M_STARTS} starts in {time.time()-t0:.0f} s -> {len(found)} equilibria, "
            f"{sum(1 for r in out if r[0] is None)} runs without convergence ===")
        for prof, (pays, hits) in sorted(found.items(), key=lambda kv: -kv[1][1])[:6]:
            desc = "; ".join(f"{o}: {L_.sname(s)}" for (o, _), s in zip(L_.PLAYERS[c], prof))
            pv = "; ".join(f"{o} {v/1e6:+.2f}" for (o, _), v in zip(L_.PLAYERS[c], pays))
            say(f"     [{hits}] {desc} | M₽/mo {pv}")
            EQ.append(dict(variant=var, seg=c, model=mdl, n_found=len(found), hits=hits, profile=desc, payoffs=pv))
pd.concat(PRE).to_csv(OUT + "rec_b2_preempt.csv", index=False)
pd.DataFrame(EQ).to_csv(OUT + "rec_b2_eq.csv", index=False)
say("\nwritten: rec_b2_preempt.csv, rec_b2_eq.csv")
log.close()
