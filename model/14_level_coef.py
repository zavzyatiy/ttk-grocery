### .venv\Scripts\python.exe model\14_level_coef.py
# P5b. Moscow coefficient k_f: how much more a store in Moscow sells than the chain's national average store
# (reported revenue per store in stores.csv = national average, P2a). Used in 11_c0.py: reported revenue x k_f.
# Method: X5 AR2017 gives Pyaterochka and Perekrestok net retail sales share AND store count by federal district ->
#   relative sales per store s_f = sales share / store share. Regress ln s_f = a + b ln(y_f / y_RF), y = Rosstat food
#   retail turnover per capita (t.16.3 x t.16.9), 2017 = log-interpolation 2015/2020, weights = stores.
#   Moscow prediction k = exp(a + b ln(y_Msk / y_RF)) with the 2017 ratio (same year as the fit) and the 2024 ratio
#   (Moscow's lead shrank: 2.0 in 2015 -> 1.55 in 2024); base = 2024 ratio, range = min/max over {b fitted, b = 1} x years.
#   Chains whose national average is already a Moscow-region average (ВкусВилл, Азбука, Магнолия): k = 1.
#   Eurospar (REC2): mixed Moscow / Volga operator -> k from its store footprint with the Perekrestok slope (below).
# In : data/external/moscow_coef/inputs.csv (typed from the PDFs in that folder and Region_Pokaz_2025)
# Out: model/data/level_coef.csv, model/data/level_coef_log.txt
import numpy as np
import pandas as pd

F_IN = "data/external/moscow_coef/inputs.csv"
OUT = "model/data/level_coef.csv"
LOG = "model/data/level_coef_log.txt"
W2015 = 0.6          # 2017 = exp(0.6 ln y2015 + 0.4 ln y2020)
VAT = 1.10           # VAT correction (Q9, accepted) — written to level_coef.csv for 11_c0.py
KAPPA_BASE = 0.3

log = open(LOG, "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")

I = pd.read_csv(F_IN)
v = lambda k, r, y: float(I[(I.key == k) & (I.region == r) & (I.year == y)].value.iloc[0])
def food(r, y):
    return v("turn_pc", r, y) * v("food_sh", r, y) / 100
def food17(r):
    return np.exp(W2015 * np.log(food(r, 2015)) + (1 - W2015) * np.log(food(r, 2020)))
FDS = ["CFD", "VFD", "NWFD", "UFD", "SFD", "SibFD", "NCFD"]
r17 = food17("Moscow") / food17("RF")
r24 = food("Moscow", 2024) / food("RF", 2024)
say(f"food turnover per capita Moscow / RF: 2015 {food('Moscow',2015)/food('RF',2015):.3f}, 2017 {r17:.3f}, "
    f"2020 {food('Moscow',2020)/food('RF',2020):.3f}, 2024 {r24:.3f} (Moscow {food('Moscow',2024):,.0f} ₽/yr)")

res = {}
for ch, name in [("x5", "Пятёрочка"), ("pk", "Перекрёсток")]:
    d = pd.DataFrame(dict(fd=FDS))
    d["n"] = [v(f"{ch}_stores", f, 2017) for f in FDS]
    d["sales"] = [v(f"{ch}_sales", f, 2017) if ((I.key == f"{ch}_sales") & (I.region == f)).any() else np.nan for f in FDS]
    d = d[(d.n > 0) & d.sales.notna()].copy()
    d["s"] = (d.sales / d.sales.sum()) / (d.n / d.n.sum())      # sales per store / chain average
    d["x"] = np.log([food17(f) / food17("RF") for f in d.fd])
    w = d.n.values
    X = np.c_[np.ones(len(d)), d.x.values]
    WX = X * w[:, None]
    beta = np.linalg.solve(X.T @ WX, WX.T @ np.log(d.s.values))
    e = np.log(d.s.values) - X @ beta
    wn = w / w.mean()                                                   # weights normalised to mean 1
    s2 = (wn * e**2).sum() / (len(d) - 2)
    se_b = float(np.sqrt(s2 * np.linalg.inv(X.T @ (X * wn[:, None]))[1, 1]))
    a1 = float(np.average(np.log(d.s.values) - d.x.values, weights=w))     # b fixed at 1
    say(f"\n{name} 2017 by federal district (s = sales per store / chain average, y = food turnover pc / RF):")
    say(d.assign(y=np.exp(d.x)).round(3).to_string(index=False))
    say(f"  WLS: ln s = {beta[0]:.3f} + {beta[1]:.3f} ln y   (se b {se_b:.3f}); b=1: a = {a1:.3f}")
    ks = {}
    for lab, a, b in [("b_fit", beta[0], beta[1]), ("b_1", a1, 1.0)]:
        for yr, r in [("2017", r17), ("2024", r24)]:
            ks[f"{lab}_{yr}"] = float(np.exp(a + b * np.log(r)))
    say("  Moscow k: " + ", ".join(f"{k} {x:.2f}" for k, x in ks.items()))
    res[name] = dict(base=ks["b_fit_2024"], low=min(ks.values()), high=max(ks.values()), b=beta[1], ks=ks)

P, K = res["Пятёрочка"], res["Перекрёсток"]
SRC_X5 = "X5 AR2017 (sales share & stores by FD) + Rosstat food turnover pc; 14_level_coef.py"
rows = []
def add(fmt, seg, val, lo, hi, src):
    rows.append(dict(param="k_moscow", segment=seg, format=fmt, value=round(val, 3), low=round(lo, 3),
                     high=round(hi, 3), source=src))
add("Пятёрочка", "L", P["base"], P["low"], P["high"], SRC_X5 + " (Pyaterochka regression)")
# Magnit: no FD split found (AR2025 PDF fonts not extractable); footprint is poorer (South/Volga) than X5 ->
# base = Pyaterochka k, high = Moscow vs mean of SFD/VFD with the Pyaterochka slope (assumption)
ysv17 = np.exp(np.mean([np.log(food17("SFD")), np.log(food17("VFD"))])) / food17("RF")
hi_m = float(np.exp(P["b"] * np.log(r17 / ysv17)))
add("Магнит", "L", P["base"], P["low"], max(P["high"], hi_m),
    "ASSUMPTION: as Pyaterochka; high = Moscow vs South/Volga FD with Pyaterochka slope (no Magnit FD split found)")
# Дикси: ~80 % of stores in Moscow, MO, SPb, LO (Yu. Semenov, retail.ru 2025) -> between 1 and Pyaterochka
add("Дикси", "L", (1 + P["base"]) / 2, 1.0, P["base"],
    "ASSUMPTION: chain concentrated in Moscow/SPb regions (80 % of stores, retail.ru 2025 interview) -> mid of 1 and Pyaterochka k")
add("Перекрёсток", "M", K["base"], K["low"], K["high"], SRC_X5 + " (Perekrestok regression)")
add("Перекрёсток Select", "M", K["base"], K["low"], K["high"], "same revenue per store as Перекрёсток")
add("Eurospar Express", "M", K["base"], K["low"], K["high"], "revenue placeholder = Перекрёсток -> same k")
add("Супер Лента", "M", (1 + K["base"]) / 2, 1.0, K["base"],
    "ASSUMPTION: Lenta supermarkets concentrated in Moscow/SPb regions -> mid of 1 and Perekrestok k")
# Eurospar (REC2, owner 2026-12-03): revenue per store = RAS of ООО "Спар Миддл Волга" / 135 own stores, a MIXED
# average: the operator runs the Moscow Eurospars itself (56th Moscow Eurospar opened by it, new-retail.ru 19.08.2021)
# and ~50 of its stores are in Moscow (retail.ru 16.04.2026, search snippet), the rest mostly in the Volga FD (HQ Нижний
# Новгород; Пенза, Чувашия, Мордовия, Марий Эл, Татарстан). Same relation as the X5 fit: s_r ~ y_r^b ->
# k = s_Msk / chain mean = 1 / (w_M + (1 - w_M) (y_rest / y_Msk)^b). Base: Perekrestok b, 2024, rest = Volga FD,
# w_M = 50/135; range over b {fit, 1} x {2017, 2024} x rest {Volga FD, Нижегородская обл.} x w_M {50, 56}/135.
# Rosstat «Регионы России 2025» t.16.3 x t.16.9 (2024 not in inputs.csv): Volga FD 339 836 x 47.0 %, Нижегородская обл.
# 2015 192 316 x 47.8 %, 2020 239 290 x 48.6 %, 2024 415 363 x 47.3 %.
F24_VFD = 339836 * 0.470
F_NN = {2015: 192316 * 0.478, 2020: 239290 * 0.486, 2024: 415363 * 0.473}
nn17 = np.exp(W2015 * np.log(F_NN[2015]) + (1 - W2015) * np.log(F_NN[2020]))
RATIO_ES = {("VFD", "2017"): food17("Moscow") / food17("VFD"), ("VFD", "2024"): food("Moscow", 2024) / F24_VFD,
            ("NN", "2017"): food17("Moscow") / nn17, ("NN", "2024"): food("Moscow", 2024) / F_NN[2024]}
W_MSK_ES = {"base": 50 / 135, "alt": 56 / 135}
k_es = {(b_lab, r, w_lab): 1 / (w + (1 - w) * RATIO_ES[r] ** (-b))
        for b_lab, b in [("b_fit", K["b"]), ("b_1", 1.0)] for r in RATIO_ES for w_lab, w in W_MSK_ES.items()}
say("\nEurospar: food turnover pc Moscow / rest: " + ", ".join(f"{r[0]} {r[1]} {x:.3f}" for r, x in RATIO_ES.items()))
say("  Moscow k: " + ", ".join(f"{'/'.join(map(str, (a, *r, w)))} {x:.3f}" for (a, r, w), x in k_es.items()))
add("Eurospar", "M", k_es[("b_fit", ("VFD", "2024"), "base")], min(k_es.values()), max(k_es.values()),
    "operator footprint: ~50 of 135 own stores in Moscow, rest Volga FD; Perekrestok slope; Rosstat food turnover pc "
    "(REC2, 14_level_coef.py)")
for f, seg in [("Магнолия", "M"), ("ВкусВилл", "H"), ("Азбука вкуса", "H"), ("Азбука daily", "H")]:
    add(f, seg, 1.0, 1.0, 1.0, "chain average is already a Moscow(-region) average -> k = 1")
rows.append(dict(param="vat", segment="ALL", format="", value=VAT, low=VAT, high=VAT,
                 source="food VAT 10 %: model spending incl. VAT, reports excl. VAT (Q9 accepted)"))
rows.append(dict(param="kappa", segment="ALL", format="", value=KAPPA_BASE, low=0.1, high=0.3,
                 source="MODEL §1 (8 of 24 h); no external evidence found in P5b; 0.1 = sensitivity only"))
R = pd.DataFrame(rows)
R.to_csv(OUT, index=False)
say("\n" + R.to_string(index=False))
log.close()
