### .venv\Scripts\python.exe model/22_r2_checks.py
# R2 verification of two numbers written into paper/final/p30/sections/03_model.tex (owner 2026-12-02: verify):
#  (a) correlation of log revenue per store across the 10 formats with real revenue, model vs reports,
#      without and with the Moscow coefficient k (draft: -0.023 = M1 vs raw reports, 07_profit.py)
#  (b) stores loss-making under M3: MU * y_c * Q - F_month < 0, y_c = lambda_c * P_bar_c / VAT (as 19_exit_game.py)
# Out: model/data/r2_checks.csv, model/data/r2_checks_log.txt
import numpy as np
import pandas as pd

OUT = "model/data/"
MU, VAT = 0.25, 1.10
MARGINS = [0.25, 0.12, 0.08]

lines = []
def say(s):
    print(s)
    lines.append(s)

P = pd.read_csv(OUT + "m0_profit.csv", dtype={"id": str})
par = pd.read_csv(OUT + "params.csv")
PB = par[par.param == "P_bar_BASE"].set_index("variant").value.to_dict()
cat = pd.read_csv(OUT + "calib_c0_category.csv")
LAM = cat[(cat.variant == "VAT+MOSCOW") & (cat.scope == "all538")].set_index("segment").lambda_c.to_dict()
lc = pd.read_csv(OUT + "level_coef.csv")
K = lc[lc.param == "k_moscow"].set_index("format").value.to_dict()
YC = {c: LAM[c] * PB[c] / VAT for c in ["L", "M", "H"]}
say(f"stores {len(P)} | lambda {LAM} | P_bar {PB} | y_c {{{', '.join(f'{c}: {v:.0f}' for c, v in YC.items())}}}")

# ---------- (a) correlation across formats ----------
P["rev_m3"] = P.segment.map(YC) * P.Q
real = P[P.placeholder_rev == False]
F = real.groupby("format").agg(n=("id", "size"), seg=("segment", "first"), m1=("rev_model", "mean"),
                               m3=("rev_m3", "mean"), rep=("rev_month", "mean")).reset_index()
F["k"] = F.format.map(K)
say(f"formats with real revenue: {len(F)}; k missing for: {list(F[F.k.isna()].format)}")
F["rep_k"] = F.rep * F.k
rows = []
for mod in ["m1", "m3"]:
    for rep in ["rep", "rep_k"]:
        r = np.corrcoef(np.log(F[mod]), np.log(F[rep]))[0, 1]
        rows.append({"check": "corr_log_rev_per_store", "model": mod.upper(), "reports": rep, "value": round(r, 3)})
        say(f"corr log rev/store {mod.upper()} vs {rep}: {r:.3f}")
say("ratio max/min reported rev per store (raw): %.1f" % (F.rep.max() / F.rep.min()))
say(F.round(0).to_string(index=False))

# ---------- (b) loss-making stores under M3 ----------
for mu in MARGINS:
    pi = mu * P.rev_m3 - P.F_month
    neg = P[pi < 0]
    bys = neg.segment.value_counts().to_dict()
    rows.append({"check": "loss_making_M3", "model": "M3", "reports": f"margin {mu}", "value": len(neg)})
    say(f"M3 margin {mu}: loss-making {len(neg)} of {len(P)}, by segment {bys}")
neg1 = (P.pi_model < 0).sum()
say(f"for reference M1 (pi_model in m0_profit.csv, margin 0.25): {neg1}")

pd.DataFrame(rows).to_csv(OUT + "r2_checks.csv", index=False)
open(OUT + "r2_checks_log.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
