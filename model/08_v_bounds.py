### .venv\Scripts\python.exe model\08_v_bounds.py
# P4b. Minimal format values v_{t,c} that make the M0 rule ("type t -> nearest store of format t") optimal (MODEL §2):
#   u = R + v_{t,c} - tau * rho - P_bar_c;  M0 optimal for type t at x  <=>  for all c != t:
#   dv_{t,c} := v_{t,t} - v_{t,c} >= (P_bar_t - P_bar_c) + tau * (rho_t(x) - rho_c(x)).
# Per trip: P_bar / N_TRIPS, tau = K_VOT * wage per minute, rho = round-trip walking time (2 x one way, minutes).
# Base tau_{t,c} = tau (one value of time); type-specific tau only rescales the time term (variants K_VOT).
# In : model/data/m0_buildings.parquet (P3: walking time to nearest L/M/H store), type_shares_base.csv (P2c),
#      params.csv (P2d: P_bar_BASE).
# Out: model/data/v_bounds.csv (required dv by coverage quantile, per trip and per month, variants),
#      model/data/v_curve.csv (share of type-t demand for which M0 is rational vs dv, base), v_bounds_log.txt
import numpy as np
import pandas as pd

F_BLD = "model/data/m0_buildings.parquet"
F_SH = "model/data/type_shares_base.csv"
F_PAR = "model/data/params.csv"
OUT = "model/data/"
WAGE = 162600.0        # ₽/month, Moscow average wage 2024 (Росстат, Регионы России 2025, tab. 1.1; P2_data.md)
HOURS = 164.9          # h/month, 2024 production calendar, 40-h week (1 979 h / 12)
VOT_MIN = WAGE / HOURS / 60          # ₽ per minute of work time = 16.4
K_VOT = [0.0, 0.25, 0.5, 1.0]        # walking time valued at k x wage; base 0.5 (non-work time rule of thumb)
K_BASE = 0.5
N_TRIPS = [8, 16, 30]                # grocery trips per person per month; base 16 (T-Data 2023 via t-j.ru)
N_BASE = 16
ROUND = 2.0                          # round trip
QS = [0.5, 0.9, 0.95, 0.99, 1.0]     # coverage: share of type-t demand for which the inequality must hold
SEGS = ["L", "M", "H"]

log = open(OUT + "v_bounds_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")

par = pd.read_csv(F_PAR)
PB = par[par.param == "P_bar_BASE"].set_index("variant").value.to_dict()
b = pd.read_parquet(F_BLD)
sh = pd.read_csv(F_SH).set_index("district")
n0 = len(b)
b = b.join(sh[["p_L", "p_M", "p_H"]], on="district")
assert b[["p_L", "p_M", "p_H"]].notna().all().all()
say(f"buildings {n0}, D {b.D.sum():.0f}; VOT {VOT_MIN:.2f} ₽/min of work; P_bar {PB}")
for c in SEGS:
    say(f"  one-way walking time to nearest {c}: median {b[f't_{c}'].median():.1f}, max {b[f't_{c}'].max():.1f} min")

def wq(x, w, q):
    o = np.argsort(x); x, w = x[o], w[o]
    cw = np.cumsum(w) / w.sum()
    return x[min(np.searchsorted(cw, q - 1e-12), len(x) - 1)]

rows, curves = [], []
for t in SEGS:
    w = (b.D * b[f"p_{t}"]).values
    keep = w > 0
    for c in SEGS:
        if c == t:
            continue
        dt = ROUND * (b[f"t_{t}"].values - b[f"t_{c}"].values)       # extra round-trip minutes to own format
        for k in K_VOT:
            for N in N_TRIPS:
                tau = k * VOT_MIN
                req = (PB[t] - PB[c]) / N + tau * dt                   # ₽ per trip
                r = dict(t=t, c=c, k_vot=k, tau_rub_min=round(tau, 2), n_trips=N,
                         price_gap_trip=(PB[t] - PB[c]) / N, base=(k == K_BASE and N == N_BASE))
                for q in QS:
                    v = wq(req[keep], w[keep], q)
                    r[f"dv_trip_q{int(q*100)}"] = v
                    r[f"dv_month_q{int(q*100)}"] = v * N
                rows.append(r)
                if k == K_BASE and N == N_BASE:
                    grid = np.linspace(req[keep].min(), req[keep].max(), 201)
                    o = np.argsort(req[keep]); xs, cw = req[keep][o], np.cumsum(w[keep][o]) / w[keep].sum()
                    cov = cw[np.clip(np.searchsorted(xs, grid, side="right") - 1, 0, None)]
                    curves.append(pd.DataFrame({"t": t, "c": c, "dv_trip": grid, "coverage": cov}))
        # share of type-t demand whose own format is farther than format c (time term > 0)
        say(f"type {t} vs {c}: own format farther for {w[keep][dt[keep] > 0].sum()/w[keep].sum()*100:.1f}% of type-{t} demand; "
            f"extra round trip p99 {wq(dt[keep], w[keep], 0.99):.1f}, max {dt[keep].max():.1f} min")

V = pd.DataFrame(rows)
V.to_csv(OUT + "v_bounds.csv", index=False)
pd.concat(curves).to_csv(OUT + "v_curve.csv", index=False)

pd.set_option("display.width", 250)
say(f"\nBASE (k={K_BASE} -> tau {K_BASE*VOT_MIN:.1f} ₽/min, N={N_BASE} trips/month): required dv_(t,c) in ₽ per trip")
cols = ["t", "c", "price_gap_trip"] + [f"dv_trip_q{int(q*100)}" for q in QS]
say(V[V.base][cols].round(0).to_string(index=False))
say("\nsame in ₽ per month")
say(V[V.base][["t", "c"] + [f"dv_month_q{int(q*100)}" for q in QS]].round(0).to_string(index=False))
say("\nsensitivity: dv for 100% / 95% coverage, ₽ per trip")
piv = V.pivot_table(index=["t", "c"], columns=["k_vot", "n_trips"], values="dv_trip_q100").round(0)
say("q100:\n" + piv.to_string())
piv = V.pivot_table(index=["t", "c"], columns=["k_vot", "n_trips"], values="dv_trip_q95").round(0)
say("q95:\n" + piv.to_string())

# L type with zero format value: largest tau at which the price gap alone keeps L-buyers in L (coverage q)
say("\nL type, dv = 0: max tau (₽/min) such that the price gap alone keeps type L in L, N = base")
for c in ["M", "H"]:
    w = (b.D * b.p_L).values; keep = w > 0
    dt = ROUND * (b.t_L.values - b[f"t_{c}"].values)
    gap = (PB[c] - PB["L"]) / N_BASE
    for q in [0.9, 0.95, 0.99, 1.0]:
        m = wq(dt[keep], w[keep], q)
        say(f"  vs {c}: gap {gap:.0f} ₽/trip; coverage {q:.2f}: extra time {m:.1f} min -> tau_max "
            f"{(gap / m if m > 0 else np.inf):.1f} ₽/min ({(gap / m / VOT_MIN if m > 0 else np.inf):.2f} x wage)")

# common format value v_{t,c} = v_c (same for all buyer types)? For a pair a < b (L < M < H):
#   type b needs v_b - v_a >= dv_{b,a}(q);  type a needs v_a - v_b >= dv_{a,b}(q)  ->  v_b - v_a <= -dv_{a,b}(q).
say("\nCOMMON format value v_c (not type-specific): feasible interval for v_b - v_a, ₽ per trip, N base")
for k in K_VOT:
    for (a, bb) in [("L", "M"), ("M", "H"), ("L", "H")]:
        s = []
        for q in [0.5, 0.95, 1.0]:
            V0 = V[(V.k_vot == k) & (V.n_trips == N_BASE)].set_index(["t", "c"])
            lo = V0.loc[(bb, a), f"dv_trip_q{int(q*100)}"]; hi = -V0.loc[(a, bb), f"dv_trip_q{int(q*100)}"]
            s.append(f"q{int(q*100)}: [{lo:.0f}, {hi:.0f}] {'ok' if lo <= hi else 'EMPTY'}")
        say(f"  k={k} {bb}-{a}: " + " | ".join(s))
say("  -> with tau > 0 the interval is empty at high coverage: M0 needs type-specific format values "
    "(v_{t,c} increasing in t for higher c: the rich value the expensive format more).")
log.close()
