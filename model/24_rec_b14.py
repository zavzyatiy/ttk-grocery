### .venv\Scripts\python.exe model\24_rec_b14.py
# REC B14 (TXT3 04.12, CRIT_p30 3.1-3.3): is the X5 recommendation "open Pyaterochka in Krasnoselsky" profitable
# (a) with other store costs m x rent (m 0.6-1.3, IFRS), (b) whatever Magnit does, (c) at margins 12 / 8 %?
# Uses the exact L reaction functions of 17b_fullgame.py: for every Magnit choice (status quo or any strict feasible
# point) X5's best response and its gain vs not opening (25 % margin minus rent; gain already includes -1 x rent).
# Other costs: gain - m * rent of the chosen point (Pyaterochka area x district rate), as in 4.6 (dynamics).
# In : model/data/p7_full_react_L.csv, p7_feasible.csv, stores.csv. Out: model/data/rec_b14_log.txt
import pandas as pd

D = "model/data/"
M_IFRS = [0.6, 1.3]
log = open(D + "rec_b14_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); log.write(s + "\n"); log.flush()

C = pd.read_csv(D + "p7_feasible.csv"); C = C[C.strict].reset_index(drop=True)
st = pd.read_csv(D + "stores.csv", dtype={"id": str})
S = st[st.format == "Пятёрочка"].area_m2.mode().iloc[0]
R = pd.read_csv(D + "p7_full_react_L.csv")
x = R[R.player == "X5"].copy()
g = R[R.player == "Магнит"].copy()
iK = C.index[C.node == 200841][0]; iN = C.index[C.node == 262100][0]       # equilibrium points (p7_full_eq.csv)
say(f"X5 equilibrium point idx {iK} ({C.district[iK]}), Magnit {iN} ({C.district[iN]}); Pyaterochka area {S:.0f} m2")
x["F"] = C.r_d.values[x.br_DIAG.values] * S
x["dist"] = C.district.values[x.br_DIAG.values]

def row(r, tag):
    say(f"{tag}: X5 BR {r.dist}, gain M3 {r.gain_DIAG/1e6:.2f}, rent {r.F/1e6:.2f}; with m = "
        + ", ".join(f"{m}: {(r.gain_DIAG - m*r.F)/1e6:.2f}" for m in M_IFRS)
        + f"; margin 12 %: {r.gain_DIAG_m12/1e6:.2f}, 8 %: {r.gain_DIAG_m08/1e6:.2f} mln rub/month")
row(x[x.rival == -1].iloc[0], "Magnit stays (status quo)")
row(x[x.rival == iN].iloc[0], "Magnit enters its equilibrium point")
# Magnit's other plausible entries: its 20 best points vs status quo (own gain), incl. Donskoy / Yuzhnoportovy
gb = pd.read_csv(D + "p7_feasible.csv"); gb = gb[gb.strict].reset_index(drop=True)
mg_sq = g[g.rival == -1].iloc[0]
say(f"Magnit BR to status quo: idx {mg_sq.br_DIAG} ({C.district[mg_sq.br_DIAG]})")
xx = x[x.rival >= 0]
say(f"over all {len(xx)} Magnit entry points: X5 BR in {C.district[iK]} {(xx.dist == C.district[iK]).mean()*100:.1f} %, "
    f"at the same point {(xx.br_DIAG == iK).mean()*100:.1f} %")
for m in M_IFRS:
    net = xx.gain_DIAG - m * xx.F
    say(f"m = {m}: X5 best opening gain min {net.min()/1e6:.2f}, median {net.median()/1e6:.2f} mln/month, "
        f"positive in {(net > 0).mean()*100:.1f} % of Magnit entries")
for col, lab in [("gain_DIAG_m12", "12 %"), ("gain_DIAG_m08", "8 %")]:
    say(f"margin {lab}: X5 best opening gain min {xx[col].min()/1e6:.2f}, positive in {(xx[col] > 0).mean()*100:.1f} %")
for k in ["Донской", "Южнопортовый"]:
    idx = C.index[C.district.str.contains(k)]
    sub = xx[xx.rival.isin(idx)]
    say(f"Magnit enters anywhere in {k} ({len(sub)} points): X5 BR in {C.district[iK]} {(sub.dist == C.district[iK]).mean()*100:.0f} %, "
        f"gain M3 {sub.gain_DIAG.min()/1e6:.2f}-{sub.gain_DIAG.max()/1e6:.2f}, with m 1.3 min {(sub.gain_DIAG - 1.3*sub.F).min()/1e6:.2f}")
# conclusion sentence: in L and H entry pays for each holding whatever the rival does (M3, 25 % minus rent)
for seg in ["L", "H"]:
    rr = pd.read_csv(D + f"p7_full_react_{seg}.csv")
    for p, gg in rr.groupby("player"):
        say(f"{seg} {p}: best opening gain over all rival choices min {gg.gain_DIAG.min()/1e6:.2f} mln/month, "
            f"positive in {(gg.gain_DIAG > 0).mean()*100:.1f} %")
log.close()
