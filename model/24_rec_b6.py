### .venv\Scripts\python.exe model\24_rec_b6.py
# REC B6 (2026-12-03): reconcile the opening capex of the dynamics (20_dynamics.py: 202k rub/m2 = mean of X5 and Magnit
# 2024-25 capex per new store / national average store area, x share 0.5 x format area) with "X5 <= 62 M per store"
# (P7.md: 157 bn / 2 543 openings 2024, all capex). Reads p7_dyn_wacc.csv (written by 20_dynamics.py) and
# p7_dyn_implied.csv (m* for capex share 0 / 0.5 / 1). Out: model/data/rec_b6_log.txt
import numpy as np
import pandas as pd

D = "model/data/"
AREA_P = 550                       # Пятёрочка standard area, m2 (AREA mode)
SHARE = 0.5
WACC_R, LIFE = 0.061, 10           # sector real WACC (p7_dyn_log), years
log = open(D + "rec_b6_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); log.write(s + "\n"); log.flush()

W = pd.read_csv(D + "p7_dyn_wacc.csv")
ann = WACC_R / (1 - (1 + WACC_R) ** -LIFE) / 12
for r in W.itertuples():
    say(f"{r.ticker}: all capex per new store 2024 {r.capex_per_new_store_2024_M:.0f} M / 2025 "
        f"{r.capex_per_new_store_2025_M:.0f} M; national avg selling area {r.area_per_store_2024:.0f} / "
        f"{r.area_per_store_2025:.0f} m2 -> {r.capex_per_m2_2024/1e3:.0f}k / {r.capex_per_m2_2025/1e3:.0f}k rub per m2")
x5 = W[W.ticker == "X5"].iloc[0]; mg = W[W.ticker == "MGNT"].iloc[0]
cpm = [x5.capex_per_m2_2024, x5.capex_per_m2_2025, mg.capex_per_m2_2024, mg.capex_per_m2_2025]
say(f"\nmodel base: mean of 4 = {np.mean(cpm)/1e3:.0f}k rub/m2; Пятёрочка {AREA_P} m2 x {SHARE}: "
    f"{np.mean(cpm)*AREA_P*SHARE/1e6:.1f} M -> annuity {np.mean(cpm)*AREA_P*SHARE*ann/1e6:.2f} M/mo")
for lab, v in [("X5 only 2024", x5.capex_per_m2_2024), ("X5 only 2025", x5.capex_per_m2_2025),
               ("X5 mean 2024-25", (x5.capex_per_m2_2024 + x5.capex_per_m2_2025) / 2)]:
    say(f"  {lab}: {v/1e3:.0f}k/m2 -> all capex for {AREA_P} m2 {v*AREA_P/1e6:.0f} M, x {SHARE} = {v*AREA_P*SHARE/1e6:.1f} M, "
        f"annuity {v*AREA_P*SHARE*ann/1e6:.2f} M/mo; equivalent share of the model's 202k = {v*SHARE/np.mean(cpm):.2f}")
say("\nconsistency: model opening capex 56 M (half of 111 M) vs X5 all capex per opening 62-75 M at ~410 m2 "
    "= 83-102 M at 550 m2; half = 42-51 M. Model value is 10-34 % above the X5-only value (Magnit 2025 276k raises the mean).")
I = pd.read_csv(D + "p7_dyn_implied.csv")
I = I[(I.model == "DIAG") & (I.start == "real") & (I.seg == "L")]
say("\nm* L (DIAG, real start) by capex variant (capex0 = share 0, base = 0.5, capex1 = 1):")
say(I[I.ann_key.isin(["capex0", "base", "capex1"])][["ann_key", "who", "m_star"]].round(2).to_string(index=False))
log.close()
