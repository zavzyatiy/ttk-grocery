### .venv\Scripts\python.exe model\06_p3_figures.py
# P3 figures for the owner and the paper.
# In : New Documents/lines.ttk.csv (graph, same rules as 05_m0.py), model/data/m0_buildings.parquet, m0_stores.csv,
#      ARCH/ttk.geojson
# Out: paper/figures/p3_map_time.png   — walking graph + buildings coloured by time to own-type store, L/M/H
#      paper/figures/p3_check.png      — per-store Q: our replication vs teammates, our base vs teammates
#      paper/figures/p3_time_hist.png  — demand-weighted distribution of walking time, 20-min line
import os
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
from pyproj import Transformer

ARCH = "New Documents/ДАННЫЕ И МОДЕЛЬ ДЛЯ РЕБЯТ/данные/"
F_LINES = "New Documents/lines.ttk.csv"
OUT = "paper/figures/"
BAD = ["construction", "proposed", "platform", "street_lamp", "raceway", "bus_stop"]
CAP_MIN = 20
SEG_COL = {"L": "#257de0", "M": "#f47230", "H": "#00b894"}       # validated categorical slots 1-3
SEG_NAME = {"L": "L — у дома", "M": "M — супермаркеты", "H": "H — премиум"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#bbbbbb"})

st = pd.read_csv("model/data/m0_stores.csv", dtype={"id": str})
b = pd.read_parquet("model/data/m0_buildings.parquet")
to_m = Transformer.from_crs(4326, 32637, always_xy=True)
st["x"], st["y"] = to_m.transform(st.lon.values, st.lat.values)
ttk = gpd.read_file(ARCH + "ttk.geojson").to_crs(32637).geometry.union_all()
ttk_draw = ttk.buffer(-60).buffer(60)            # drop the thin spike of the source ring (drawing only)

# ---------- 1. map ----------
ln = pd.read_csv(F_LINES, usecols=["WKT", "highway"])
ln = ln[ln.highway.notna() & ~ln.highway.isin(BAD)]
g = shapely.from_wkt(ln.WKT.values)
xy, idx = shapely.get_coordinates(g, return_index=True)
x, y = to_m.transform(xy[:, 0], xy[:, 1])
same = idx[:-1] == idx[1:]
segs = np.stack([np.c_[x[:-1][same], y[:-1][same]], np.c_[x[1:][same], y[1:][same]]], axis=1)

bounds = [0, 3, 6, 9, 12, 15, 20, 40]
cmap = LinearSegmentedColormap.from_list("b", BLUE_RAMP, N=len(BLUE_RAMP))
norm = BoundaryNorm(bounds, cmap.N)
x0, y0, x1, y1 = ttk.bounds
fig, axs = plt.subplots(1, 3, figsize=(16, 5.5), dpi=200, gridspec_kw={"wspace": 0.03})
for ax, c in zip(axs, "LMH"):
    ax.add_collection(LineCollection(segs, colors="#d4d4d4", linewidths=0.15, zorder=1))
    bx, by = np.asarray(ttk_draw.exterior.xy)
    ax.plot(bx, by, color=INK2, lw=0.8, zorder=2)
    o = np.argsort(b[f"t_{c}"].values)
    sc = ax.scatter(b.x.values[o], b.y.values[o], c=b[f"t_{c}"].values[o], s=np.clip(b.D.values[o] / 40, 1.5, 25),
                    cmap=cmap, norm=norm, linewidths=0, zorder=3)
    s = st[st.segment == c]
    ax.scatter(s.x, s.y, s=9, c=INK, marker="o", linewidths=0.6, edgecolors="white", zorder=4)
    q = b[f"Q_{c}"]
    ax.set_title(f"{SEG_NAME[c]}\n{len(s)} магазинов, медиана времени {np.median(b[f't_{c}']):.1f} мин".replace(".", ","), fontsize=11,
                 loc="left", color=INK)
    ax.set_xlim(x0 + 600, x1 + 200); ax.set_ylim(y0 - 200, y1 + 200); ax.set_aspect("equal"); ax.axis("off")
cb = fig.colorbar(sc, ax=axs, orientation="horizontal", fraction=0.04, pad=0.03, aspect=60,
                  ticks=bounds, spacing="uniform")
cb.set_label("Время пешком по графу до ближайшего магазина своего типа, мин. Точка — здание (размер ∝ спросу D), "
             "чёрные точки — магазины, серое — пеший граф", color=INK2)
cb.outline.set_visible(False)
fig.suptitle("Модель M0 на пешем графе: 13 863 здания, 538 магазинов, граф 5 533 км (95 тыс. линий OSM)",
             x=0.125, y=1.0, ha="left", fontsize=13, color=INK)
fig.savefig(OUT + "p3_map_time.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------- 2. check vs teammates ----------
fig, axs = plt.subplots(1, 2, figsize=(12, 5.6), dpi=200, sharex=True, sharey=True)
lim = max(st.Q_tm.max(), st.Q.max(), st.Q_tm20.max()) * 1.05
panels = [("Q_tm20", "а) Их постановка на нашем графе", "наш расчёт в их постановке (порог 20 мин, магазины за кольцом,\n"
           "их доли типов), покупателей"),
          ("Q", "б) Наша база (новые доли типов P2c, без порога)", "наша база, покупателей")]
for ax, (col, title, ylab) in zip(axs, panels):
    ax.plot([0, lim], [0, lim], color=INK2, lw=1, ls="--", zorder=1)
    for c in "LMH":
        s = st[st.segment == c]
        ax.scatter(s.Q_tm, s[col], s=14, color=SEG_COL[c], alpha=0.75, linewidths=0.4, edgecolors="white",
                   label=f"{SEG_NAME[c]} (r = {np.corrcoef(s.Q_tm, s[col])[0,1]:.2f})".replace(".", ","), zorder=2)
    r = np.corrcoef(st.Q_tm, st[col])[0, 1]
    ax.set_title(f"{title}\nкорреляция по 538 магазинам r = {r:.2f}".replace(".", ","), loc="left", fontsize=11, color=INK)
    ax.set_xlabel("спрос магазина у сокомандников (demand_by_store.csv), покупателей")
    ax.set_ylabel(ylab)
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
ex = st.loc[st.address == "1-й Красногвардейский проезд, 15"].iloc[0]
axs[0].annotate("Дикси у Москва-Сити:\nдва гигантских здания", (ex.Q_tm, ex.Q_tm20), xytext=(6500, 11000),
                fontsize=8.5, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
ex = st.loc[st.address == "Автомобильный проезд, 4"].iloc[0]
axs[1].annotate("Пятёрочка, Нижегородский р-н:\nдоля L 0,81 у нас vs 0,06 у них", (ex.Q_tm, ex.Q), xytext=(2200, 11600),
                fontsize=8.5, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
fig.suptitle("Сверка спроса по магазинам с сокомандниками: граф воспроизводится, отличия — из-за долей типов",
             x=0.02, ha="left", fontsize=13, color=INK)
fig.tight_layout()
fig.savefig(OUT + "p3_check.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------- 3. time distribution ----------
fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200)
edges = np.arange(0, 38, 1)
for c in "LMH":
    t = b[f"t_{c}"].values; w = b[f"Q_{c}"].values
    h, _ = np.histogram(t, bins=edges, weights=w)
    ax.step(edges[:-1], h / w.sum() * 100, where="post", color=SEG_COL[c], lw=2,
            label=f"{SEG_NAME[c]}: дальше 20 мин {w[t > CAP_MIN].sum() / w.sum() * 100:.2f} % спроса".replace(".", ","))
ax.axvline(CAP_MIN, color=INK2, lw=1, ls="--")
ax.text(CAP_MIN + 0.4, ax.get_ylim()[1] * 0.9, "порог 20 мин\n(research §8)", color=INK2, fontsize=9, va="top")
ax.set_xlabel("время пешком до ближайшего магазина своего типа, мин")
ax.set_ylabel("доля спроса типа, % на 1 мин")
ax.set_title("Порог доступности не связывает: почти весь спрос — в пределах 15 минут", loc="left", fontsize=12,
             color=INK)
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
ax.set_xlim(0, 37)
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(OUT + "p3_time_hist.png", bbox_inches="tight", facecolor="white")
plt.close(fig)
print("written:", OUT + "p3_map_time.png", OUT + "p3_check.png", OUT + "p3_time_hist.png")
