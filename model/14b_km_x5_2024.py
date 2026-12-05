### .venv\Scripts\python.exe model\14b_km_x5_2024.py
# KM step K1: the 14_level_coef.py method (X5 sales share / store share by federal district, WLS on Rosstat food
# turnover per capita, extrapolated to Moscow) re-run on FRESH data: X5 AR2024 (stores eop 2024, net retail sales
# 2024 by FD, 8 FDs incl. Far East) + Rosstat Regiony Rossii 2025 (2024 for every FD). Writes only a log; the model's
# level_coef.csv is NOT touched (candidate table = K5).
import sys
import numpy as np
import pandas as pd

F_IN = "data/external/moscow_coef/km/inputs_km.csv"
LOG = "model/data/level_coef_KM_k1_log.txt"
FDS = ["CFD", "VFD", "NWFD", "UFD", "SFD", "SibFD", "NCFD", "FEFD"]
OLD = {"pyat": (1.67, 1.41, 2.38), "perek": (1.53, 1.31, 2.23)}   # 14_level_coef.py on AR2017

sys.stdout.reconfigure(encoding="utf-8")
out = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

I = pd.read_csv(F_IN)
def v(k, r):
    q = I[(I.key == k) & (I.region == r)]
    return float(q.value.iloc[0]) if len(q) else np.nan
food = lambda r: v("turn_pc", r) * v("food_sh", r) / 100
r24 = food("Moscow") / food("RF")
say(f"food turnover pc 2024: Moscow / RF = {r24:.3f}")

for ch, name in [("pyat", "Пятёрочка"), ("perek", "Перекрёсток")]:
    d = pd.DataFrame(dict(fd=FDS))
    d["n"] = [v(f"{ch}_stores", f) for f in FDS]
    d["sales"] = [v(f"{ch}_sales", f) for f in FDS]
    d = d[(d.n > 0) & d.sales.notna()].copy()
    d["s"] = (d.sales / d.sales.sum()) / (d.n / d.n.sum())
    d["y"] = [food(f) / food("RF") for f in d.fd]
    x, ls, w = np.log(d.y.values), np.log(d.s.values), d.n.values
    X = np.c_[np.ones(len(d)), x]
    beta = np.linalg.solve(X.T @ (X * w[:, None]), (X * w[:, None]).T @ ls)
    e = ls - X @ beta
    wn = w / w.mean()
    s2 = (wn * e**2).sum() / (len(d) - 2)
    se_b = float(np.sqrt(s2 * np.linalg.inv(X.T @ (X * wn[:, None]))[1, 1]))
    a1 = float(np.average(ls - x, weights=w))
    # unweighted OLS as a robustness row
    bo = np.linalg.lstsq(X, ls, rcond=None)[0]
    say(f"\n{name} 2024 by FD (s = sales per store / chain avg, y = food turnover pc / RF):")
    say(d.round(3).to_string(index=False))
    say(f"  WLS(stores): ln s = {beta[0]:.3f} + {beta[1]:.3f} ln y (se b {se_b:.3f}); b=1: a = {a1:.3f}; "
        f"OLS: a {bo[0]:.3f} b {bo[1]:.3f}")
    ks = {"WLS b_fit": np.exp(beta[0] + beta[1] * np.log(r24)), "b=1": np.exp(a1 + np.log(r24)),
          "OLS": np.exp(bo[0] + bo[1] * np.log(r24)),
          "WLS b±1se lo": np.exp(beta[0] + (beta[1] - se_b) * np.log(r24)),
          "WLS b±1se hi": np.exp(beta[0] + (beta[1] + se_b) * np.log(r24))}
    s_cfd = float(d.loc[d.fd == "CFD", "s"].iloc[0])
    say("  Moscow k (2024): " + ", ".join(f"{k} {x:.2f}" for k, x in ks.items())
        + f"; CFD observed s = {s_cfd:.2f} (Moscow sits inside CFD)")
    o = OLD[ch]
    say(f"  old (AR2017): base {o[0]} range {o[1]}-{o[2]}")
    if ch == "perek":
        b_perek = beta[1]

# Eurospar: same formula as 14_level_coef.py (REC2), only the Perekrestok slope is now the 2024 fit (owner 04.12).
# k = 1 / (w_M + (1 - w_M) (y_rest / y_Msk)^b); w_M = Moscow share of the operator's own stores (ES: ~50 of 135);
# rest = Volga FD or Нижегородская обл. (2024: 415 363 x 47.3 %, Rosstat Regiony Rossii 2025, as in 14_level_coef.py).
ratio = {"VFD": food("Moscow") / food("VFD"), "NN": food("Moscow") / (415363 * 0.473)}
k_es = {(bl, r, wl): 1 / (w + (1 - w) * ratio[r] ** (-b))
        for bl, b in [("b_fit", b_perek), ("b_1", 1.0)] for r in ratio for wl, w in [("50/135", 50 / 135), ("56/135", 56 / 135)]}
say(f"\nEurospar (Perekrestok slope 2024 b {b_perek:.3f}): Moscow / rest food pc " + ", ".join(f"{r} {x:.3f}" for r, x in ratio.items()))
say("  k: " + ", ".join(f"{'/'.join(key)} {x:.3f}" for key, x in k_es.items()))
say(f"  base (b_fit, VFD, 50/135) {k_es[('b_fit', 'VFD', '50/135')]:.3f}, range {min(k_es.values()):.3f}-{max(k_es.values()):.3f}; "
    "old (AR2017 slope 1.50): 1.561 (1.21-1.82)")

open(LOG, "w", encoding="utf-8").write("\n".join(out) + "\n")
