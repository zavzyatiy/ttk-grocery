### .venv\Scripts\python.exe model\fig\f04_p7.py
# P7 figures from FINISHED runs (16_candidates, 17_game part A, 17b_fullgame, 18_phantom_exit). P7d -> f06_p7d.py.
# Payoff of opening at point x for owner o (paper: model M3, margin 25 %):
#   gain = MU * y_c * (dQ_c(x) - cap_{c,o}(x)) - r_d(x) * S_o, checked against p7_br.csv at the best point.
# Best ZONE: point maximising the median gain of all feasible points within ZONE_M (incl. itself); a best point whose
# 300-m neighbours lose money is an isolated peak (one huge building taken from a store a few metres farther).
# In : model/data/p7_feasible.csv, p7_br.csv, p7_full_statusquo.csv, p7_full_eq.csv, p7_exit_eq.csv,
#      p7_full_react_{L,H}.csv, p7_phantom.csv, p7_exit.csv, p7_graph.npz, m0_buildings.parquet, stores.csv
# Out: paper/figures/p7_*.png, paper/figures/appendix/a7_*.png, paper/tables/p7_*.tex, model/fig/_cache/p7_zone.csv
import sys
sys.path.insert(0, "model/fig")
from f00_common import *
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Circle
from matplotlib.lines import Line2D
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

MU = 0.25
MU_ALT = [0.12, 0.08]
CLIP = 15.0                                     # M RUB/month: colour scale -5 .. +15
ZONE_M = 300.0
OWN_COL = {"X5": "#2370cd", "Магнит": "#d6453d", "Магнолия": "#8e5bd0", "Лента": "#e8a317",
           "Сладкая жизнь": "#00a3a3", "ВкусВилл": "#3aa845"}
SRC_P7 = "расчеты авторов по данным 2ГИС, OpenStreetMap, ГИС ЖКХ, Росстата, akgrnm.ru и отчетности сетей."
T = ttk(); segs = graph_segs()
F = pd.read_csv(D + "p7_feasible.csv")
FS = F[F.strict].reset_index(drop=True)          # 6153 base points; reaction-function indices refer to this order
br = pd.read_csv(D + "p7_br.csv")
sq = pd.read_csv(D + "p7_full_statusquo.csv")
PLY = sq[["seg", "owner", "format", "S", "rho_DIAG"]].copy()
PLY["key"] = PLY.seg + ":" + PLY.owner
PLY = PLY.set_index("key")
st = stores_ttk()
tree = cKDTree(FS[["x", "y"]].values)
NB = tree.query_ball_point(FS[["x", "y"]].values, ZONE_M)
ORDER_LH = ["L:X5", "L:Магнит", "H:ВкусВилл", "H:Магнит"]
ORDER_M = ["M:Магнолия", "M:X5", "M:Сладкая жизнь", "M:Лента"]


def player(key):
    r = PLY.loc[key]; return pd.Series(dict(r, seg=key[0], owner=key[2:]))


def gain(r, mu=MU, pts=FS):
    return mu * r.rho_DIAG * (pts[f"{r.seg}_dQ"] - pts[f"{r.seg}_cap_{r.owner}"]) - pts.r_d * r.S


def label(r):
    f = {"Магнит": "Магнит у дома"}.get(r.format, r.format)
    return noyo(r.owner) if r.owner == r.format else f"{noyo(r.owner)}, формат {noyo(f)}"


zone = []
for key in ORDER_LH + ORDER_M:
    r = player(key); g = gain(r).values
    zmed = np.array([np.median(g[n]) for n in NB])
    k, kz = int(g.argmax()), int(zmed.argmax())
    b0 = br[(br.model == "DIAG") & (br.L == "strict") & (br.seg == r.seg) & (br.owner == r.owner) & (br.S == r.S)].iloc[0]
    print(f"  check {key}: max gain {g.max()/1e6:.3f} vs p7_br {b0.gain/1e6:.3f}")
    zone.append(dict(key=key, seg=r.seg, owner=r.owner, format=r.format, best=k, best_d=FS.district[k], best_g=g[k] / 1e6,
                     nb_med=np.median(g[[i for i in NB[k] if i != k]]) / 1e6 if len(NB[k]) > 1 else np.nan,
                     zone=kz, zone_d=FS.district[kz], zone_med=zmed[kz] / 1e6,
                     dist=float(np.hypot(FS.x[k] - FS.x[kz], FS.y[k] - FS.y[kz])), share=(g > 0).mean(),
                     cannib=b0.cannib_share))
Z = pd.DataFrame(zone).set_index("key")
Z.to_csv(CACHE + "p7_zone.csv")
print(Z[["best_d", "best_g", "nb_med", "zone_d", "zone_med", "dist"]].round(1).to_string())

# ---------- 1. gain maps: two figures 2x2 ----------
cmap = LinearSegmentedColormap.from_list("d", ["#b2182b", "#ef8a62", "#fbe3d6", "#f7f7f7", "#d1e5f0", "#67a9cf", "#2166ac"])
norm = TwoSlopeNorm(vmin=-CLIP / 3, vcenter=0, vmax=CLIP)


def gain_fig(keys, name):
    fig, axs = plt.subplots(2, 2, figsize=(FW, FW * 1.06), gridspec_kw={"wspace": 0.03, "hspace": 0.1})
    for ax, key, L_ in zip(axs.flat, keys, "1234"):
        r = player(key); g = gain(r) / 1e6; z = Z.loc[key]
        base_map(ax, T, segs, lw=0.07, gcol="#e8e8e8")
        o = np.argsort(g.values)
        sc = ax.scatter(FS.x.values[o], FS.y.values[o], c=np.clip(g.values[o], -CLIP / 3, CLIP), s=3.0, cmap=cmap,
                        norm=norm, linewidths=0, zorder=3)
        s = st[st.segment == r.seg]; own = s.owner_group == r.owner
        ax.scatter(s.x[~own], s.y[~own], s=6, marker="o", facecolors="none", edgecolors="#555555", lw=0.45, zorder=4)
        ax.scatter(s.x[own], s.y[own], s=9, c=INK, edgecolors="white", linewidths=0.6, zorder=4)
        kz = int(z.zone); k = int(z.best)
        ax.add_patch(Circle((FS.x[kz], FS.y[kz]), ZONE_M, fill=False, ec=INK, lw=1.2, ls=(0, (2, 1.5)), zorder=5))
        ax.scatter(FS.x[k], FS.y[k], s=150, facecolors="none", edgecolors="#ffb000", lw=2.2, zorder=6)
        panel(ax, L_, label(r))
    cb = fig.colorbar(sc, ax=axs, orientation="horizontal", fraction=0.035, pad=0.03, aspect=50)
    cb.set_label("выигрыш сети от открытия магазина в точке, млн руб. в месяц"); cb.outline.set_visible(False)
    cb.ax.xaxis.set_major_formatter(COMMA)
    h = [Line2D([], [], marker="o", ls="", ms=10, mfc="none", mec="#ffb000", mew=2.2, label="лучшая точка"),
         Line2D([], [], marker="o", ls="", ms=12, mfc="none", mec=INK, mew=1.2, label=f"лучшая окрестность {int(ZONE_M)} м"),
         Line2D([], [], marker="o", ls="", ms=4, mfc=INK, mec=INK, label="свои магазины"),
         Line2D([], [], marker="o", ls="", ms=4, mfc="none", mec="#555555", label="магазины соперников")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.075), ncol=4, frameon=False, fontsize=9)
    save(fig, name)


gain_fig(ORDER_LH, "p7_gain_maps_LH.png")
gain_fig(ORDER_M, "p7_gain_maps_M.png")

# ---------- 2. best-reply table (with cannibalisation and the best zone) ----------
t = pd.DataFrame({"Формат": [noyo(player(k).format) for k in Z.index],
                  "Точка": Z.best_d.map(short), "Выигрыш, млн руб.": Z.best_g.map(lambda v: num(v, 1)),
                  "У своих, \\%": (Z.cannib * 100).map(lambda v: num(v)),
                  "Выгодных точек, \\%": (Z.share * 100).map(lambda v: num(v)),
                  "Окрестность 300 м": Z.zone_d.map(short), "Медиана, млн руб.": Z.zone_med.map(lambda v: num(v, 1))})
table("p7_br.tex", t, "Лучший ответ каждой сети на текущее размещение (соперники не отвечают), модель M3",
      "tab:reco:br", "ll" + XC * 3 + "l" + XC, SRC_P7, size=r"\small", groups={0: "Сегмент L", 2: "Сегмент H", 4: "Сегмент M"},
      note="Выигрыш -- прибыль сети за месяц относительно отказа от открытия: маржа 25\\% от выручки, забранной у "
           "магазинов других сетей, за вычетом аренды нового магазина. \"'У своих'' -- доля покупателей нового "
           "магазина, перешедших из магазинов той же сети. Точка -- лучшее место. Окрестность 300 м -- место, вокруг которого медиана выигрыша допустимых мест "
           "в радиусе 300 м наибольшая, в последнем столбце -- эта медиана.")

# ---------- 3. equilibrium maps 2x2: L, H, M west, M east ----------
eq = pd.read_csv(D + "p7_full_eq.csv")
z = np.load(D + "p7_graph.npz")
G = csr_matrix((z["data"], z["indices"], z["indptr"]), shape=(int(z["N"]), int(z["N"])))
bn, bsd, dcur = z["bn"], z["bsd"], z["dcur"]
mb = pd.read_parquet(D + "m0_buildings.parquet")
INTTK = shapely.contains_xy(T[0], mb.x.values, mb.y.values)       # 6 edge buildings have their point outside the ring
shr = pd.read_csv(D + "type_shares_base.csv").set_index("district")
owner_of = st.set_index("id").owner_group
EQ = {}
for c in SEGS:
    e = eq[(eq.seg == c) & (eq.model == "DIAG")].iloc[0]
    nodes = {o: int(e[o]) for o in PLY[PLY.seg == c].owner if pd.notna(e.get(o))}
    ci = SEGS.index(c)
    best = np.full(len(mb), np.inf); who = np.full(len(mb), "", dtype=object)
    for o, nd in nodes.items():
        csnap = float(FS.loc[FS.node == nd, "snap_m"].iloc[0])
        dd = dijkstra(G, directed=False, indices=nd, limit=3000.0)[bn] + bsd + csnap
        m = (dd < dcur[ci]) & (dd < best)
        best[m] = dd[m]; who[m] = o
    EQ[c] = dict(nodes=nodes, took=(who != "") & INTTK, lost=mb[f"store_{c}"].astype(str).map(owner_of).values,
                 w=mb.D.values * mb.district.map(shr[f"p_{c}"]).values, n=int(e.n_found))


def eq_panel(ax, c, L_, title, xlim=None):
    E = EQ[c]; took, lost, w = E["took"], E["lost"], E["w"]
    base_map(ax, T, segs, lw=0.1, gcol="#e3e3e3")
    ax.scatter(mb.x[~took & INTTK], mb.y[~took & INTTK], s=1.2, c="#d9d9d9", linewidths=0, zorder=2)
    for o in sorted(set(lost[took])):
        k = took & (lost == o)
        ax.scatter(mb.x[k], mb.y[k], s=np.clip(w[k] / 15, 4, 40), c=OWN_COL[o], linewidths=0, zorder=3)
    for o, nd in E["nodes"].items():
        p = FS[FS.node == nd].iloc[0]
        if xlim and not (xlim[0] <= p.x <= xlim[1]):
            continue
        ax.scatter(p.x, p.y, marker="*", s=420, c=OWN_COL[o], edgecolors=INK, lw=1, zorder=6)
        ax.annotate(noyo(PLY[(PLY.seg == c) & (PLY.owner == o)].format.iloc[0]), (p.x, p.y), xytext=(9, 7),
                    textcoords="offset points", fontsize=10, zorder=7,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    kx = mb.x.values[took]; ky = mb.y.values[took]
    if xlim:
        sel = (kx >= xlim[0]) & (kx <= xlim[1]); kx, ky = kx[sel], ky[sel]
    cx, cy = (kx.min() + kx.max()) / 2, (ky.min() + ky.max()) / 2
    half = max(kx.max() - kx.min(), ky.max() - ky.min()) / 2 + 700
    ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half)
    ax.set_anchor("N")          # owner #108 (01.12): the map hugs its own title, free space goes below it
    panel(ax, L_, title)


xm = np.median([FS.loc[FS.node == nd, "x"].iloc[0] for nd in EQ["M"]["nodes"].values()])
xs = sorted(FS.loc[FS.node == nd, "x"].iloc[0] for nd in EQ["M"]["nodes"].values())
split = (xs[2] + xs[3]) / 2 if xs[3] - xs[2] > 3000 else (xs[0] + xs[-1]) / 2
fig, axs = plt.subplots(2, 2, figsize=(FW, FW * 1.04), gridspec_kw={"wspace": 0.05, "hspace": 0.16})
eq_panel(axs[0, 0], "L", "1", SEG_NAME["L"])
eq_panel(axs[0, 1], "H", "2", SEG_NAME["H"])
eq_panel(axs[1, 0], "M", "3", SEG_NAME["M"] + ", запад", xlim=(-1e9, split))
eq_panel(axs[1, 1], "M", "4", SEG_NAME["M"] + ", восток", xlim=(split, 1e9))
own_all = sorted({o for c in SEGS for o in set(EQ[c]["lost"][EQ[c]["took"]])})
h = [Line2D([], [], marker="o", ls="", ms=7, mfc=OWN_COL[o], mec=OWN_COL[o], label=noyo(o)) for o in own_all]
fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.06), ncol=6, frameon=False, fontsize=9.5,
           title="цвет домов: сеть, у которой новый магазин (звезда) забирает покупателей",
           title_fontsize=9.5)
save(fig, "p7_eq_maps.png")

# ---------- 4. equilibrium tables for L and H (all models) ----------
ex = pd.read_csv(D + "p7_exit_eq.csv")
MODN = {"DIAG": "M3 (основная)", "C0": "M2", "M0": "M1", "FMT": "множитель на формат", "DIAG_m12": "M3, маржа 12\\%",
        "DIAG_m08": "M3, маржа 8\\%"}
for c, (a, b_) in {"L": ("X5", "Магнит"), "H": ("ВкусВилл", "Магнит")}.items():
    rows = []
    for m in MODN:
        e = eq[(eq.seg == c) & (eq.model == m)].iloc[0]
        x = ex[(ex.seg == c) & (ex.model == m)]
        src = e
        if e.n_found == 0 and len(x) and x.iloc[0].n_found > 0:
            src = x.iloc[0]                                    # equilibrium exists once closing is allowed
        if src.n_found == 0:
            rows.append([MODN[m], 0, "--", "--", "нет чистого равновесия"]); continue
        prof = {p.split(":")[0].split("→")[0].strip(): p for p in str(src.profile).split(";")}
        def where(o):
            p = prof[o]
            p = p.split("→")[-1] if "→" in p else p.split(":", 1)[1]
            p = p.replace("open", "").replace("close", "закрывает").strip()
            return short(p)
        pay = dict(q.strip().rsplit(" ", 1) for q in str(src.payoffs).split(";"))
        rows.append([MODN[m] + (", с закрытием" if src is not e else ""), int(src.n_found), where(a), where(b_),
                     f"${pay[a]}$ / ${pay[b_]}$"])
    t = pd.DataFrame(rows, columns=["Модель", "Число равновесий", noyo(a), noyo(b_), H("Выигрыши,", "млн руб. в месяц")])
    table(f"p7_eq_{c}.tex", t, f"Равновесия игры размещения в сегменте {c} ({noyo(a)} против \"'{noyo(b_)}''), найдены точно",
          f"tab:reco:eq{'' if c == 'L' else 'H'}", XL + "c" + XL + XL + XC, SRC_P7,
          note="Выигрыш -- изменение прибыли сети против статус-кво. Множитель на формат -- свой уровень выручки для "
               "каждого формата, проверочная постановка. В строках \"'с закрытием'' стратегии включают закрытие одного "
               "своего магазина, без этого чистого равновесия нет.")

# ---------- 4b. final paper (R3, 02.12): one equilibrium table, three segments, M3 places, payoffs in M3 / M2 / M1 ----------
FMT_OF = {("L", "X5"): "Пятерочка", ("L", "Магнит"): "Магнит у дома", ("H", "ВкусВилл"): "ВкусВилл",
          ("H", "Магнит"): "Азбука вкуса", ("M", "Магнолия"): "Магнолия", ("M", "X5"): "Перекресток",
          ("M", "Сладкая жизнь"): "Eurospar", ("M", "Лента"): "Супер Лента"}


def eq_rows(c, m):
    out = {}
    for _, e in eq[(eq.seg == c) & (eq.model == m)].iterrows():
        prof = dict(p.strip().split("→") for p in str(e.profile).split(";"))
        pay = dict(q.strip().rsplit(" ", 1) for q in str(e.payoffs).split(";"))
        for o in prof:
            out.setdefault(o, {"where": [], "pay": []})
            out[o]["where"].append(short(prof[o].strip())); out[o]["pay"].append(float(pay[o]))
    return out


def rng(v):
    v = sorted(set(round(x, 2) for x in v))
    f = lambda x: f"${x:+.1f}$"
    return f"${v[0]:+.2f}$" if len(v) == 1 else f"от {f(v[0])} до {f(v[-1])}"     # single value: as in the text


rows, groups = [], {}
for c, head in [("L", SEG_NAME["L"] + ": одно равновесие, найдено точно"),
                ("H", SEG_NAME["H"] + ": одно равновесие, найдено точно"),
                ("M", SEG_NAME["M"] + ": четыре равновесия, поиск наилучших ответов из 400 стартов")]:
    R = {m: eq_rows(c, m) for m in ["DIAG", "C0", "M0"]}
    groups[len(rows)] = head
    for o in R["DIAG"]:
        wh = list(dict.fromkeys(R["DIAG"][o]["where"]))
        nm = noyo(o) if FMT_OF[(c, o)] == noyo(o) else f"{noyo(o)} (\"'{FMT_OF[(c, o)]}'')"
        rows.append([nm, " или ".join(wh)] + [rng(R[m][o]["pay"]) for m in ["DIAG", "C0", "M0"]])
t = pd.DataFrame(rows, columns=["Холдинг (сеть)", "Район открытия", "M3", "M2", "M1"])
table("p7_eq_all.tex", t, "Равновесия игры размещения по сегментам", "tab:eq", XL + XL + XC * 3, SRC_P7, groups=groups,
      note="Выигрыш -- изменение прибыли холдинга, млн руб. в месяц, по сравнению с сегодняшним размещением, если каждый холдинг "
           "сегмента открывает по одному магазину в равновесном месте, валовая маржа 25\\%. Районы указаны для M3, в M2 и M1 "
           "они те же, кроме \"'Азбуки вкуса'', которая открывается в Хамовниках. В сегменте M \"'Перекресток'' и "
           "\"'Eurospar'' в разных равновесиях меняются местами (в M1 равновесий три), поэтому дан диапазон выигрышей. "
           "Равновесия при марже 12 и 8\\% и с закрытием магазинов -- в онлайн-приложении (раздел A5).")
hdr = r" & & \multicolumn{3}{c}{выигрыш, млн руб. в месяц} \\ \cmidrule(lr){3-5}"
txt = open(TAB + "p7_eq_all.tex", encoding="utf-8").read().replace(r"\toprule", r"\toprule" + "\n" + hdr, 1)
open(TAB + "p7_eq_all.tex", "w", encoding="utf-8").write(txt)

# ---------- 5. status-quo threshold y*/y ----------
fig, ax = plt.subplots(figsize=(FW, 3.9))
y = np.arange(len(sq))[::-1]
lab = [f"{r.seg}: {noyo(r.owner)} ({noyo(r.format)})" for _, r in sq.iterrows()]
for col, mk, name, fc, ec in [("ratio_M0", "o", "M1", "none", INK2), ("ratio_C0", "s", "M2", "none", INK2),
                              ("ratio_DIAG", "o", "M3, маржа 25%", INK, INK), ("ratio_DIAG_m12", "s", "M3, маржа 12%", "#6aabf1", "#6aabf1"),
                              ("ratio_DIAG_m08", "D", "M3, маржа 8%", "#1757ac", "#1757ac")]:
    ax.scatter(sq[col], y, marker=mk, s=42, facecolors=fc, edgecolors=ec, lw=1.1, zorder=3, label=name)
ax.axvline(1, color=DIV_NEG, lw=1.2, ls="--")
ax.set_xscale("log"); ax.set_xlim(0.015, 1.6)
ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5, 1]); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 2).rstrip("0").rstrip(".")))
ax.set_yticks(y); ax.set_yticklabels(lab); ax.tick_params(axis="y", length=0)
ax.set_xlabel("$y^*/y$")
clean(ax, "x"); ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.42, -0.15), fontsize=9, handletextpad=0.2,
                          columnspacing=0.8)
save(fig, "p7_threshold.png")

# ---------- 6. equilibrium payoffs by model ----------
MODELS = [("DIAG", "M3"), ("C0", "M2"), ("M0", "M1"), ("FMT", "по формату"), ("DIAG_m12", "M3, 12%"), ("DIAG_m08", "M3, 8%")]
MK = dict(zip([m for m, _ in MODELS], ["o", "s", "^", "D", "v", "P"]))
pts = []
for _, e in eq.iterrows():
    if pd.isna(e.payoffs):
        continue
    for part in str(e.payoffs).split(";"):
        nm, val = part.strip().rsplit(" ", 1)
        pts.append(dict(seg=e.seg, model=e.model, owner=nm, v=float(val)))
pts = pd.DataFrame(pts)
fig, ax = plt.subplots(figsize=(FW, 4.3))
keys = ORDER_LH + ORDER_M
ypos = {k: i for i, k in enumerate(keys[::-1])}
for j, (m, name) in enumerate(MODELS):
    s = pts[pts.model == m]
    yy = np.array([ypos[f"{a}:{b}"] for a, b in zip(s.seg, s.owner)]) + (j - 2.5) * 0.11
    ax.scatter(s.v, yy, marker=MK[m], s=30, color=plt.cm.tab10(j), label=name, alpha=0.9, zorder=3)
ax.axvline(0, color=INK2, lw=0.8)
ax.set_yticks(list(ypos.values())); ax.set_yticklabels([f"{k[0]}: {noyo(k[2:])}" for k in ypos]); ax.tick_params(axis="y", length=0)
ax.set_xlabel("выигрыш сети в равновесии, млн руб. в месяц")
clean(ax, "x"); ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=6, handletextpad=0.2)
save(fig, "p7_eq_payoffs.png")

# ---------- 7. phantom test ----------
ph = pd.read_csv(D + "p7_phantom.csv")
fig, ax = plt.subplots(figsize=(FW, 3.4))
edges = np.linspace(0, 1, 21); bottom = np.zeros(20)
for c in SEGS:
    h_, _ = np.histogram(ph.rank_DIAG[ph.segment == c].dropna(), bins=edges)
    ax.bar(edges[:-1] * 100, h_, width=5, bottom=bottom, align="edge", color=SEG_COL[c], label=c, edgecolor="white", lw=0.4)
    bottom += h_
med = ph.rank_DIAG.median()
ax.axvline(50, color=INK2, lw=1, ls="--"); ax.axvline(med * 100, color=INK, lw=1.4)
ax.set_xlabel("доля допустимых точек, которые лучше реального адреса магазина, %")
ax.set_ylabel("магазинов"); clean(ax); ax.legend(frameon=False, title="сегмент", loc="upper right")
save(fig, "p7_phantom.png")

# ================= appendix =================
fig, ax = plt.subplots(figsize=(FW, FW * 0.92))
base_map(ax, T, segs, lw=0.12, gcol="#dddddd")
ax.scatter(F.x[~F.strict], F.y[~F.strict], s=2, c="#f9a06b", linewidths=0, zorder=3, label=f"только в широком множестве: {num((~F.strict).sum())}")
ax.scatter(F.x[F.strict], F.y[F.strict], s=2, c="#2370cd", linewidths=0, zorder=3, label=f"строгое множество (основное): {num(F.strict.sum())}")
ax.scatter(st.x, st.y, s=7, c=INK, zorder=4, label=f"действующие магазины: {len(st)}")
ax.legend(frameon=True, framealpha=0.9, edgecolor="none", loc="lower left", markerscale=4)
save(fig, "a7_feasible.png", app=True)

fig, axs = plt.subplots(4, 2, figsize=(FW, 8.4), sharex=True)
for ax, key, L_ in zip(axs.flat, ORDER_LH + ORDER_M, "12345678"):
    r = player(key)
    for mu, col in [(MU, "#2370cd"), (MU_ALT[0], "#6aabf1"), (MU_ALT[1], "#9a9a9a")]:
        g = gain(r, mu) / 1e6
        ax.hist(np.clip(g, -12, 40), bins=np.arange(-12, 41, 1), histtype="stepfilled" if mu == MU else "step",
                color=col, lw=1.3, alpha=0.6 if mu == MU else 1, label=f"маржа {int(mu * 100)}%")
    ax.axvline(0, color=DIV_NEG, lw=1); panel(ax, L_, label(r), size=10); clean(ax)
axs[0, 0].legend(frameon=False, fontsize=8.5)
for ax in axs[-1]:
    ax.set_xlabel("выигрыш, млн руб. в месяц")
save(fig, "a7_gain_hist.png", app=True)

fig, axs = plt.subplots(2, 2, figsize=(FW, 5.8))
for row, c in enumerate(["L", "H"]):
    R = pd.read_csv(D + f"p7_full_react_{c}.csv")
    for col, (pl, R1) in enumerate(R.groupby("player", sort=False)):
        ax = axs[row, col]
        vc = R1[R1.rival >= 0].br_DIAG.value_counts().head(6)
        names = [("не открывать" if i < 0 else f"{short(FS.district[i])}") for i in vc.index]
        dup = pd.Series(names).duplicated(keep=False).values          # FIG2: same district, different points -> number them
        cnt = {}
        for j, n in enumerate(list(names)):
            if dup[j]:
                cnt[n] = cnt.get(n, 0) + 1; names[j] = f"{n}, место {cnt[n]}"
        ax.barh(np.arange(len(vc))[::-1], vc.values, color=OWN_COL.get(pl, MUTED))
        ax.set_yticks(np.arange(len(vc))[::-1]); ax.set_yticklabels(names, fontsize=9)
        ax.set_xscale("log"); ax.set_xlim(1, 2e4); clean(ax, "x"); ax.xaxis.set_major_formatter(COMMA)
        panel(ax, "1234"[row * 2 + col], f"{noyo(pl)} ({c})", size=10)
for ax in axs[-1]:
    ax.set_xlabel("ходов соперника")
fig.tight_layout()
save(fig, "a7_reaction.png", app=True)

fig, axs = plt.subplots(4, 2, figsize=(FW, 10))
for ax, key, L_ in zip(axs.flat, ORDER_LH + ORDER_M, "12345678"):
    r = player(key)
    net = gain(r) / 1e6
    pt = (MU * r.rho_DIAG * FS[f"{r.seg}_dQ"] - FS.r_d * r.S) / 1e6
    q = (pt > 0) & (net <= 0)
    ax.scatter(pt[~q], net[~q], s=1.2, c=MUTED, linewidths=0); ax.scatter(pt[q], net[q], s=1.2, c=DIV_NEG, linewidths=0)
    ax.axhline(0, color=INK2, lw=0.6); ax.axvline(0, color=INK2, lw=0.6)
    lim = max(pt.max(), net.max()) * 1.05
    ax.set_xlim(-15, lim); ax.set_ylim(-15, lim); panel(ax, L_, label(r), size=10); clean(ax, "both")
for ax in axs[-1]:
    ax.set_xlabel("прибыль точки, млн руб.")
for ax in axs[:, 0]:
    ax.set_ylabel("выигрыш сети, млн")
fig.tight_layout()
save(fig, "a7_franchise.png", app=True)

fig, ax = plt.subplots(figsize=(FW, 3.8))
y = np.arange(len(sq))[::-1]
ax.barh(y + 0.2, sq.best_store_revenue / 1e6, height=0.38, color="#2370cd", label="новый магазин в лучшей точке (модель)")
ax.barh(y - 0.2, sq.avg_reported_store_revenue / 1e6, height=0.38, color="#9dc8f7", label="средний магазин сети (отчетность)")
ax.set_yticks(y); ax.set_yticklabels(lab); ax.tick_params(axis="y", length=0)
ax.set_xlabel("выручка магазина, млн руб. в месяц"); clean(ax, "x")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=2)
save(fig, "a7_capacity.png", app=True)

exs = pd.read_csv(D + "p7_exit.csv", dtype={"id": str}).merge(st[["id", "x", "y"]], on="id")
fig, axs = plt.subplots(2, 2, figsize=(FW, FW * 1.0), gridspec_kw={"wspace": 0.04, "hspace": 0.12})
for ax, c, L_ in zip(axs.flat, SEGS, "123"):
    base_map(ax, T, segs, lw=0.08)
    s = exs[exs.segment == c]; k = s.exit_DIAG > 0
    ax.scatter(s.x[~k], s.y[~k], s=10, c=MUTED, edgecolors="white", lw=0.3, zorder=3)
    ax.scatter(s.x[k], s.y[k], s=12, c=DIV_NEG, edgecolors="white", lw=0.3, zorder=4)
    panel(ax, L_, f"{SEG_NAME[c]}: {int(k.sum())} из {len(s)}")
ax = axs[1, 1]; ax.axis("off")
ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=7, mfc=DIV_NEG, mec="white", label="закрытие окупается"),
                   Line2D([], [], marker="o", ls="", ms=7, mfc=MUTED, mec="white", label="закрывать невыгодно")],
          loc="center", frameon=False, fontsize=10.5)
save(fig, "a7_exit_map.png", app=True)

fig, ax = plt.subplots(figsize=(FW, 3.0)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 4.2)
boxes = [(0.1, 2.2, "Кэш \"дом -- точки\":\nкакие точки ближе\nтекущего магазина"),
         (3.1, 2.2, "Лучший ответ сети:\nсумма по кэшу\nпо 6153 точкам\nи \"не открывать\""),
         (6.1, 3.0, "L и H: кривые\nреакции на все\nходы соперника"),
         (9.1, 3.0, "Пересечения =\nвсе чистые\nравновесия"),
         (6.1, 0.6, "M: динамика\nлучших ответов,\n400 стартов"),
         (9.1, 0.6, "Точная проверка\nкаждого найденного\nравновесия")]
for x, y0, txt in boxes:
    ax.add_patch(FancyBboxPatch((x, y0), 2.7, 1.15, boxstyle="round,pad=0.08", fc="#eef4fc", ec="#2370cd", lw=1))
    ax.text(x + 1.35, y0 + 0.57, txt, ha="center", va="center", fontsize=9.5)
arr = dict(arrowstyle="-|>", color=INK2, lw=1)
for (a, b_) in [((2.9, 2.77), (3.1, 2.77)), ((5.9, 3.0), (6.1, 3.5)), ((5.9, 2.5), (6.1, 1.2)), ((8.9, 3.57), (9.1, 3.57)),
                ((8.9, 1.17), (9.1, 1.17))]:
    ax.annotate("", b_, a, arrowprops=arr)
save(fig, "a7_scheme.png", app=True)
