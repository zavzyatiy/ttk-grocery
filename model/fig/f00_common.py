### (imported by model/fig/f01..f05; not run directly)
# Common style, paths, loaders and the walking graph for all paper figures (task FIG).
# Style = P3 maps (model/06_p3_figures.py): segment colours, grey walking graph, TTK outline, no titles in paper figures.
import os
import re
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import FuncFormatter
from pyproj import Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ARCH = "New Documents/ДАННЫЕ И МОДЕЛЬ ДЛЯ РЕБЯТ/данные/"
F_LINES = "New Documents/lines.ttk.csv"
D = "model/data/"
FIG = "paper/figures/"
FIG_APP = "paper/figures/appendix/"
TAB = "paper/tables/"
TAB_APP = "paper/tables/appendix/"
CACHE = "model/fig/_cache/"
BAD = ["construction", "proposed", "platform", "street_lamp", "raceway", "bus_stop"]
SNAP = 0.1                                   # same node rounding as model/16_candidates.py
CRS_M = 32637
SPEED = 75.0                                 # m/min
SEGS = ["L", "M", "H"]
SEG_COL = {"L": "#257de0", "M": "#f47230", "H": "#00b894"}
# owner 30.11 (FIG round 4): segment written as "name (letter)" everywhere: legends, panels, tables
SEG_NAME = {"L": "Магазины у дома (L)", "M": "Супермаркеты (M)", "H": "Премиум (H)"}
TYPE_NAME = {"L": "Дешевое жилье (L)", "M": "Среднее (M)", "H": "Дорогое (H)"}
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIV_NEG, DIV_POS = "#d6453d", "#2370cd"     # diverging pair (loss / gain)
for p in (FIG, FIG_APP, TAB, TAB_APP, CACHE, "paper/appendix/"):
    os.makedirs(p, exist_ok=True)
# Figures are drawn at their final size: full text width ~7.2 in (included at 0.95-1.0 \textwidth), so 10 pt here
# stays ~9-10 pt in the PDF. No titles inside: panel letters only, the rest goes to the caption and the text.
FW = 7.2
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                     "axes.labelsize": 10, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.5,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#bbbbbb",
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 250})


def stores_on(ax, s, size=10):
    """Stores on a coloured (blue) background: white disc with dark edge, visible on light and dark cells."""
    ax.scatter(s.x, s.y, s=size, c="white", edgecolors=INK, linewidths=0.7, zorder=4)


def legend_panel(fig, ax, sc, ticks, label, store_label="магазины сегмента"):
    """4th cell of a 2x2 grid of 3 maps: colour bar + store marker legend, large and readable."""
    from matplotlib.lines import Line2D
    ax.axis("off")
    cax = ax.inset_axes([0.06, 0.62, 0.88, 0.08])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=ticks)
    cb.set_label(label, fontsize=10); cb.outline.set_visible(False)
    cb.ax.set_xticklabels([num(t) for t in ticks])
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=6, mfc="white", mec=INK, mew=0.9, label=store_label)],
              loc="upper center", bbox_to_anchor=(0.5, 0.35), frameon=False, fontsize=10)


def panel(ax, letter, text=None, size=11):
    """Panel title above the axes, left. Owner 30.11 (round 4): panels with their own titles are NOT numbered;
    the number '1)' is drawn only when a panel has no title."""
    ax.set_title(text if text else f"{letter})", loc="left", fontsize=size, color=INK, pad=4)
to_m = Transformer.from_crs(4326, CRS_M, always_xy=True)
to_ll = Transformer.from_crs(CRS_M, 4326, always_xy=True)


# owner 04.12 (tables rule): the model keeps sub-formats apart, every TABLE shows them merged into the parent chain
PARENT = {"Перекрёсток Select": "Перекрёсток", "Eurospar Express": "Eurospar", "Азбука daily": "Азбука вкуса"}
SUBS = {p: [f for f, q in PARENT.items() if q == p] for p in set(PARENT.values())}


def num(x, nd=0):
    """Number: thousands written solid (1000), decimal POINT (owner 30.11)."""
    s = f"{x:,.{nd}f}".replace(",", "")
    return s


COMMA = FuncFormatter(lambda v, _: num(v, 0) if abs(v) >= 100 or float(v).is_integer() else num(v, 1))


def noyo(t):
    """Paper style: no letter yo."""
    return str(t).replace("ё", "е").replace("Ё", "Е")


def short(d):
    """District name without 'район'."""
    return noyo(str(d).replace("район ", "").replace(" район", "").strip())


def ttk():
    g = gpd.read_file(ARCH + "ttk.geojson").to_crs(CRS_M).geometry.union_all()
    return g, g.buffer(-60).buffer(60)


def districts():
    d = gpd.read_file("data/districts.gpkg").to_crs(CRS_M)
    return d[d.touches_ttk | (d.share_in_ttk > 0)].copy()


def graph_segs():
    f = CACHE + "graph_segs.npy"
    if os.path.exists(f):
        return np.load(f)
    ln = pd.read_csv(F_LINES, usecols=["WKT", "highway"])
    ln = ln[ln.highway.notna() & ~ln.highway.isin(BAD)]
    g = shapely.from_wkt(ln.WKT.values)
    xy, idx = shapely.get_coordinates(g, return_index=True)
    x, y = to_m.transform(xy[:, 0], xy[:, 1])
    same = idx[:-1] == idx[1:]
    segs = np.stack([np.c_[x[:-1][same], y[:-1][same]], np.c_[x[1:][same], y[1:][same]]], axis=1)
    np.save(f, segs)
    return segs


def graph():
    """Walking graph exactly as model/16_candidates.py: CSR, node coords, main component, snap()."""
    segs = graph_segs().astype(np.float64)
    x1, y1, x2, y2 = segs[:, 0, 0], segs[:, 0, 1], segs[:, 1, 0], segs[:, 1, 1]
    k1 = np.round(x1 / SNAP).astype(np.int64) * 10**9 + np.round(y1 / SNAP).astype(np.int64)
    k2 = np.round(x2 / SNAP).astype(np.int64) * 10**9 + np.round(y2 / SNAP).astype(np.int64)
    keys, inv = np.unique(np.concatenate([k1, k2]), return_inverse=True)
    u, v = inv[:len(k1)], inv[len(k1):]
    NX, NY = np.zeros(len(keys)), np.zeros(len(keys))
    NX[u], NY[u] = x1, y1
    NX[v], NY[v] = x2, y2
    e = pd.DataFrame({"a": np.minimum(u, v), "b": np.maximum(u, v), "w": np.hypot(x2 - x1, y2 - y1)})
    e = e[e.a != e.b].groupby(["a", "b"], as_index=False).w.min()
    N = len(keys)
    G = coo_matrix((e.w.values, (e.a.values, e.b.values)), shape=(N, N)).tocsr()
    _, lab = connected_components(G, directed=False)
    MAIN = np.flatnonzero(lab == np.bincount(lab).argmax())
    tree = cKDTree(np.c_[NX[MAIN], NY[MAIN]])

    def snap(px, py):
        d, j = tree.query(np.c_[px, py]); return MAIN[j], d
    return G, NX, NY, snap


def base_map(ax, T, segs=None, lw=0.15, gcol="#d4d4d4"):
    if segs is not None:
        ax.add_collection(LineCollection(segs, colors=gcol, linewidths=lw, zorder=1))
    bx, by = np.asarray(T[1].exterior.xy)
    ax.plot(bx, by, color=INK2, lw=0.8, zorder=2)
    x0, y0, x1, y1 = T[0].bounds
    ax.set_xlim(x0 + 600, x1 + 200); ax.set_ylim(y0 - 200, y1 + 200); ax.set_aspect("equal"); ax.axis("off")


def stores_ttk():
    s = pd.read_csv(D + "stores.csv", dtype={"id": str})
    s = s[s.in_ttk & (s.format != "Фасоль")].copy()          # owner 02.12: Фасоль out of all tables and figures
    k = pd.read_csv(D + "level_coef.csv").query("param == 'k_moscow'").set_index("format").value
    s["rev_corr"] = s.rev_year_mln * s.format.map(k)          # reported revenue per store x Moscow coefficient (P5b)
    s["x"], s["y"] = to_m.transform(s.lon.values, s.lat.values)
    return s


def clean(ax, grid="y"):
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6); ax.set_axisbelow(True)


def save(fig, name, app=False):
    p = (FIG_APP if app else FIG) + name
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  fig", p)


def tex(df, name, colfmt=None, app=False, note=None):
    """LaTeX booktabs fragment (tabular only; caption/label go to the paper)."""
    p = (TAB_APP if app else TAB) + name
    colfmt = colfmt or ("l" + "r" * (df.shape[1] - 1))
    esc = lambda v: noyo(str(v).replace(r"\%", "%").replace("%", r"\%"))   # cells may contain $math$; write % plainly
    rows = [r"\begin{tabular}{" + colfmt + "}", r"\toprule", " & ".join(esc(c) for c in df.columns) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        rows.append(" & ".join(esc(v) for v in r.values) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    if note:
        rows.append(r"% " + note)
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    print("  tab", p)


# column types for table(): wrapped text (X shares the free width), fixed-width wrapped text, numbers
# \hspace{0pt}: TeX never hyphenates the first word of a paragraph, so a long first word in a narrow cell overflows
XL = r">{\raggedright\arraybackslash\hspace{0pt}}X"
XC = r">{\centering\arraybackslash\hspace{0pt}}X"   # numbers: equal stretchable centred columns, plain headers wrap
def PL(w):
    return r">{\raggedright\arraybackslash\hspace{0pt}}p{" + str(w) + r"\textwidth}"
def H(*lines):
    """Header cell: plain text that wraps inside X / p columns (owner: headers must break, not widen the table)."""
    return " ".join(lines)


def _cell(v):
    s = noyo(str(v)).replace(r"\%", "%").replace("%", r"\%")
    s = re.sub(r"(?<=\d)[ ’](?=\d{3}(?!\d))", "", s)          # 1 234 -> 1234 (owner 30.11: thousands solid)
    s = re.sub(r"(?<=\d)[ ’](?=\d{3}(?!\d))", "", s)
    s = re.sub(r" \(([LMH])\)", r"~(\1)", s)                   # "у дома (L)": the letter never starts a line
    return s


def table(name, df, caption, label, colspec, source, note=None, app=False, size=r"\small", stretch=1.25,
          wide=True, groups=None):
    """Full LaTeX table float (owner's VKR style): caption, label, booktabs, tabularx to \\textwidth when wide,
    wrapped cells, \\source{...} line (macro of the paper), optional note in footnotesize.
    groups: {row index: 'subheading'} -> a full-width italic subheading row before that row."""
    p = (TAB_APP if app else TAB) + name
    env, arg = ("tabularx", r"{\textwidth}") if wide else ("tabular", "")
    out = [r"\begin{table}[H]", r"\centering" + size, r"\renewcommand{\arraystretch}{" + str(stretch) + "}",
           r"\caption{" + caption + "}", r"\label{" + label + "}",
           r"\begin{" + env + "}" + arg + "{" + colspec + "}", r"\toprule",
           " & ".join(_cell(c) for c in df.columns) + r" \\", r"\midrule"]
    for i, (_, r) in enumerate(df.iterrows()):
        if groups and i in groups:
            if i:
                out.append(r"\addlinespace[2pt]")
            out.append(r"\multicolumn{" + str(df.shape[1]) + r"}{l}{\textit{" + _cell(groups[i]) + r"}} \\")
        out.append(" & ".join(_cell(v) for v in r.values) + r" \\")
    out += [r"\bottomrule", r"\end{" + env + "}", r"\source{" + source + "}"]
    if note:
        out += [r"\par\vspace{0.3em}\raggedright\footnotesize\textit{Примечание}. " + _cell(note)]
    out += [r"\end{table}"]
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("  table", p)
