### .venv\Scripts\python.exe model\20e_dyn_diag_plots.py
# P7d: figures that motivate how a dynamics run is summarised (burn-in + averaging window instead of "stop at a repeated
# state"). Data are cached by 20b_repeat_test.py and 20c_burnin.py; nothing is recomputed here.
# In : model/data/p7_dyn_traces_diag.csv (54 traces x 3 000 rounds), p7_dyn_burnin.csv, p7_dyn_reptest.csv
# Out: paper/figures/appendix/a7d_dyn_traces.png    - total stores by round (L/M/H x m 0, 1, 4; real / empty start)
#      paper/figures/appendix/a7d_dyn_settled.png   - share of trajectories already on their plateau, by round
#      paper/figures/appendix/a7d_dyn_window.png    - error of the window mean vs window length (after the burn-in)
#      paper/figures/appendix/a7d_dyn_repeat.png    - stop at 3 vs 30 repetitions of a state (why the stop rule was dropped)
#      model/data/p7_dyn_diag_numbers.csv           - the numbers quoted in the text
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "model/data/"
FIG = "paper/figures/appendix/"
BLOCK = 100          # rounds per block mean (as 20c_burnin.py)
TAIL = 1000          # reference = mean of the last TAIL rounds
TOL = 2.0            # stores: "on the plateau" = every later block mean within TOL of the reference
BURN_SHOW = [500, 1000]
W_GRID = [50, 100, 200, 300, 500, 750, 1000, 1500, 2000]
B_FOR_W = 500        # burn-in used in the window panel
SEG_NAME = {"L": "L (дискаунтеры)", "M": "M (средний сегмент)", "H": "H (премиум)"}
C_REAL, C_EMPTY, C3 = "#257de0", "#f47230", "#00b894"          # categorical slots 1-3 (dataviz reference palette)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})

TR = pd.read_csv(OUT + "p7_dyn_traces_diag.csv")
BI = pd.read_csv(OUT + "p7_dyn_burnin.csv")
RT = pd.read_csv(OUT + "p7_dyn_reptest.csv")
SEGS = ["L", "M", "H"]
MS = sorted(TR.m_mult.unique())
NUM = []

# ---------- 1. traces ----------
fig, ax = plt.subplots(len(MS), 3, figsize=(10, 7.2), sharex=True)
for i, m_ in enumerate(MS):
    for j, c in enumerate(SEGS):
        a = ax[i, j]
        for st, col in [("real", C_REAL), ("empty", C_EMPTY)]:
            for sd, d in TR[(TR.seg == c) & (TR.m_mult == m_) & (TR.start == st)].groupby("seed"):
                a.plot(d["round"], d.total, color=col, lw=1.0, alpha=0.85,
                       label=("старт: реальная карта" if st == "real" else "старт: пустая карта") if (sd == 0 and i == 0 and j == 0) else None)
        for b in BURN_SHOW:
            a.axvline(b, color=INK2, lw=0.8, ls=(0, (3, 3)))
        if i == 0:
            a.set_title(SEG_NAME[c], fontsize=10, color=INK)
        if j == 0:
            a.set_ylabel(f"m = {m_:g}\nмагазинов", color=INK)
        if i == len(MS) - 1:
            a.set_xlabel("раунд")
fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(FIG + "a7d_dyn_traces.png", dpi=200); plt.close(fig)

# ---------- 2. share of trajectories on their plateau, by round ----------
def settled_curve(y, rs):
    ref = y[-TAIL:].mean()
    bm = np.array([y[k:k + BLOCK].mean() for k in range(0, len(y), BLOCK)])
    bad = np.flatnonzero(np.abs(bm - ref) > TOL)
    last_bad_end = 0 if len(bad) == 0 else (bad.max() + 1) * BLOCK
    return (rs >= last_bad_end).astype(float), last_bad_end
rs = np.arange(0, 3001, 50)
fig, a = plt.subplots(figsize=(6.4, 3.6))
for c, col in zip(SEGS, [C_REAL, C_EMPTY, C3]):
    cur, burns = [], []
    for _, d in TR[TR.seg == c].groupby(["m_mult", "start", "seed"]):
        y = d.total.values
        if len(y) < 3000:                                            # true steady state reached early
            cur.append((rs >= len(y)).astype(float)); burns.append(len(y)); continue
        s_, b_ = settled_curve(y, rs); cur.append(s_); burns.append(b_)
    sh = np.mean(cur, 0)
    a.plot(rs, sh * 100, color=col, lw=2, label=SEG_NAME[c])
    for b in BURN_SHOW:
        NUM.append(dict(what=f"settled_share_at_{b}", seg=c, value=float(np.mean(np.array(burns) <= b))))
    NUM.append(dict(what="burn_median", seg=c, value=float(np.median(burns))))
    NUM.append(dict(what="burn_max", seg=c, value=float(np.max(burns))))
for b in BURN_SHOW:
    a.axvline(b, color=INK2, lw=0.8, ls=(0, (3, 3)))
a.set_xlabel("раунд"); a.set_ylabel("траекторий на плато, %"); a.set_ylim(0, 102)
a.legend(loc="lower right")
fig.tight_layout(); fig.savefig(FIG + "a7d_dyn_settled.png", dpi=200); plt.close(fig)

# ---------- 3. error of the window mean vs window length (burn-in B_FOR_W) ----------
fig, a = plt.subplots(figsize=(6.4, 3.6))
for c, col in zip(SEGS, [C_REAL, C_EMPTY, C3]):
    med, mx = [], []
    for W in W_GRID:
        e = []
        for _, d in TR[TR.seg == c].groupby(["m_mult", "start", "seed"]):
            y = d.total.values
            if len(y) < 3000:
                continue
            ref = y[-TAIL:].mean()
            e.append(abs(y[B_FOR_W:B_FOR_W + W].mean() - ref))
        med.append(np.median(e)); mx.append(np.max(e))
        NUM.append(dict(what=f"win_err_max_W{W}", seg=c, value=float(np.max(e))))
    a.plot(W_GRID, med, color=col, lw=2, marker="o", ms=4, label=f"{SEG_NAME[c]}: медиана")
    a.plot(W_GRID, mx, color=col, lw=1, ls=(0, (4, 2)), marker="o", ms=3, label=f"{SEG_NAME[c]}: максимум")
a.set_xscale("log"); a.set_xticks(W_GRID); a.set_xticklabels([str(w) for w in W_GRID])
a.set_xlabel(f"длина окна усреднения, раундов (после разгона {B_FOR_W})")
a.set_ylabel("|среднее по окну − долгое среднее|,\nмагазинов")
a.legend(fontsize=7, ncol=2, loc="upper right")
fig.tight_layout(); fig.savefig(FIG + "a7d_dyn_window.png", dpi=200); plt.close(fig)

# ---------- 4. repetition stop: 3 vs 30 ----------
fig, a = plt.subplots(figsize=(4.6, 4.2))
W_ = RT.pivot_table(index=["seg", "m", "start", "seed"], columns="rep", values="tot").reset_index()
lo, hi = W_[[3, 30]].min().min() - 10, W_[[3, 30]].max().max() + 10
a.plot([lo, hi], [lo, hi], color=INK2, lw=0.8)
for c, col in zip(SEGS, [C_REAL, C_EMPTY, C3]):
    d = W_[W_.seg == c]
    a.scatter(d[3], d[30], s=28, color=col, edgecolor="white", linewidth=1.2, label=SEG_NAME[c], zorder=3)
a.set_xlabel("магазинов: остановка после 3 повторов")
a.set_ylabel("магазинов: остановка после 30 повторов")
a.legend(loc="upper left")
fig.tight_layout(); fig.savefig(FIG + "a7d_dyn_repeat.png", dpi=200); plt.close(fig)
dif = (W_[30] - W_[3]).abs()
NUM += [dict(what="repeat_abs_diff_median", seg="all", value=float(dif.median())),
        dict(what="repeat_abs_diff_max", seg="all", value=float(dif.max()))]

pd.DataFrame(NUM).to_csv(OUT + "p7_dyn_diag_numbers.csv", index=False)
print(pd.DataFrame(NUM).pivot_table(index="what", columns="seg", values="value").to_string(float_format=lambda v: f"{v:.2f}"))
print("written: a7d_dyn_traces.png, a7d_dyn_settled.png, a7d_dyn_window.png, a7d_dyn_repeat.png, p7_dyn_diag_numbers.csv")
