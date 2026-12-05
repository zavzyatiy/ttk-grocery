### .venv\Scripts\python.exe model\fig\f06_p7d.py
# P7d figures. Part A: robustness on Cian vacant premises (model/19c_listings_game.py). Part B: dynamics (model/20_dynamics.py)
# -> added after the overnight run (skipped while its outputs are missing).
# In : model/data/p7_listings.csv, p7_dyn_pts_lst_all.csv, p7_lst_br.csv, p7_lst_eq.csv, p7_lst_near.csv, p7_feasible.csv
# Out: paper/figures/p7d_listings_map.png, p7d_listings_gain.png; paper/tables/appendix/a7d_lst_eq.tex, a7d_lst_eqM.tex, a7d_lst_near.tex
import sys
sys.path.insert(0, "model/fig")
from f00_common import *

T = ttk(); segs = graph_segs()
L = pd.read_csv(D + "p7_listings.csv")
L = L[L.in_ttk & ~L.rate_outlier].copy()
L["x"], L["y"] = to_m.transform(L.lng.values, L.lat.values)
br = pd.read_csv(D + "p7_lst_br.csv")
F = pd.concat([pd.read_csv(D + "p7_feasible.csv")[["node", "x", "y"]],       # node coords: feasible points + listing nodes
               pd.read_csv(D + "p7_dyn_pts_lst_all.csv")[["node", "x", "y"]]]).drop_duplicates("node").set_index("node")
ORDER = ["Пятёрочка", "Магнит", "ВкусВилл", "Азбука вкуса", "Магнолия", "Перекрёсток", "Eurospar", "Супер Лента"]

# ---------- A1. map: vacant premises + best point on the strict set vs on listings ----------
A_CUT = [0, 200, 550, 1000, 1e9]
A_LAB = ["до 200 м$^2$", "200-550", "550-1000", "от 1000 м$^2$"]
A_SIZE = [2, 5, 10, 18]
A_COL = ["#cfcfcf", "#a9a9a9", "#7f7f7f", "#4d4d4d"]
b0 = br[(br.tag == "lst_all") & (br.rate == "listed") & (br.model == "DIAG")].set_index("format").loc[ORDER].reset_index()
fig, ax = plt.subplots(figsize=(FW, FW * 0.92))
base_map(ax, T, segs, lw=0.1, gcol="#e3e3e3")
for lo, hi, lab, s, col in zip(A_CUT[:-1], A_CUT[1:], A_LAB, A_SIZE, A_COL):
    k = (L.total_area >= lo) & (L.total_area < hi)
    ax.scatter(L.x[k], L.y[k], s=s, c=col, linewidths=0, zorder=3, label=f"свободное помещение {lab}: {int(k.sum())}")
for _, r in b0.iterrows():
    a = F.loc[int(r.strict_node)]; b = F.loc[int(r.node)]
    col = SEG_COL[r.seg]
    ax.plot([a.x, b.x], [a.y, b.y], color=col, lw=1.2, zorder=4)
    ax.scatter(a.x, a.y, marker="*", s=230, c=col, edgecolors=INK, lw=0.7, zorder=5)
    ax.scatter(b.x, b.y, marker="D", s=55, c="white", edgecolors=col, lw=1.8, zorder=6)
    off = {"Пятёрочка": (8, 6), "Eurospar": (-58, -14), "Супер Лента": (8, -12)}.get(r.format, (6, -10))
    ax.annotate(noyo(r.format), (b.x, b.y), xytext=off, textcoords="offset points", fontsize=7.5, color=col, zorder=7,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="*", ls="", ms=13, mfc=MUTED, mec=INK, label="лучшая точка среди 6153 допустимых"),
     Line2D([], [], marker="D", ls="", ms=7, mfc="white", mec=INK2, mew=1.5, label="лучшая точка среди свободных помещений")]
leg1 = ax.legend(frameon=True, framealpha=0.9, edgecolor="none", loc="lower left", fontsize=8, markerscale=1.2)
ax.add_artist(leg1)
ax.legend(handles=h, frameon=True, framealpha=0.9, edgecolor="none", loc="upper right", fontsize=8)
save(fig, "p7d_listings_map.png")

# ---------- A2. gain: strict set vs listings (all / street level / net of VAT) ----------
V = [("lst_all", "listed", "D", "white", "все помещения нужной площади"),
     ("lst_street", "listed", "s", "white", "только первый этаж и цоколь"),
     ("lst_all", "novat", "x", None, "ставка без НДС")]
fig, ax = plt.subplots(figsize=(FW, 4.4))
y = np.arange(len(ORDER))[::-1]
for yy, f in zip(y, ORDER):
    r = br[(br.format == f) & (br.tag == "lst_all") & (br.rate == "listed") & (br.model == "DIAG")].iloc[0]
    col = SEG_COL[r.seg]
    ax.plot([r.gain_open / 1e6, r.strict_gain / 1e6], [yy, yy], color=col, lw=1, zorder=2)
    ax.scatter(r.strict_gain / 1e6, yy, marker="o", s=55, c=col, zorder=3)
    for tag, rate, mk, fc, lab in V:
        q = br[(br.format == f) & (br.tag == tag) & (br.rate == rate) & (br.model == "DIAG")].iloc[0]
        ax.scatter(q.gain_open / 1e6, yy + {"lst_all": 0, "lst_street": -0.22}[tag] + (0.22 if rate == "novat" else 0), marker=mk,
                   s=40, facecolors=fc if fc else col, edgecolors=col, lw=1.4, zorder=4)
    ax.text(max(r.strict_gain, r.gain_open) / 1e6 + 0.6, yy, f"{int(r.n_profitable)} из {int(r.n_points)}", va="center",
            fontsize=7.5, color=INK2)
ax.set_yticks(y); ax.set_yticklabels([f"{br[br.format == f].seg.iloc[0]}: {noyo(f)}" for f in ORDER])
ax.axvline(0, color=INK2, lw=0.8)
ax.set_xlabel("выигрыш холдинга в лучшем месте, млн руб. в месяц")
from matplotlib.lines import Line2D
hh = [Line2D([], [], marker="o", ls="", ms=7, mfc=INK2, mec=INK2, label="6153 допустимых места")] +      [Line2D([], [], marker=mk, ls="", ms=6.5, mfc=(fc or INK2), mec=INK2, mew=1.4, label=lab) for _, _, mk, fc, lab in V]
clean(ax, "x"); ax.legend(handles=hh, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=4)
save(fig, "p7d_listings_gain.png")

# ---------- A3. appendix tables ----------
eq = pd.read_csv(D + "p7_lst_eq.csv")
TAGN = {"lst_all": "все помещения", "lst_street": "первый этаж"}
MODN = {"DIAG": "база", "C0": "C0", "DIAG_m12": "маржа 12%"}
MODN = {"DIAG": "M3", "C0": "M2", "DIAG_m12": "M3, маржа 12\\%"}
clean_p = lambda s: noyo(str(s).replace("Eurospar / Spar", "Eurospar").replace("район ", "").replace(" район", "").replace("close ", "закрывает "))
clean_p0 = clean_p                     # FIG2: "открывает магазин (район)", parallel to "закрывает X (район)"
clean_p = lambda s: re.sub(r"open ([^;]+)", r"открывает магазин (\1)", clean_p0(s)).replace("; ", r" \newline ")
NL = r" \newline "
def eq_rows(segs):
    rows = []
    for _, e in eq[eq.seg.isin(segs) & (eq.rate == "listed")].iterrows():   # net-of-VAT rate: same equilibria -> note
        rows.append([e.seg, f"{MODN.get(e.model, e.model)}, {TAGN[e.tag]}",
                     int(e.n_found), "нет чистого равновесия" if e.n_found == 0 else clean_p(e.profile),
                     "" if pd.isna(e.payoffs) else noyo(str(e.payoffs)).replace("; ", NL)])
    R = pd.DataFrame(rows, columns=["Сегмент", "Вариант", "Число равновесий", "Размещение", "Выигрыши, млн руб. в месяц"])
    for c in segs:                     # FIG2: a segment with no equilibrium in any variant -> one row (table was too tall)
        k = R["Сегмент"] == c
        if k.sum() > 1 and (R.loc[k, "Число равновесий"] == 0).all():
            one = pd.DataFrame([[c, "все варианты", 0, "нет чистого равновесия ни в одном варианте", ""]], columns=R.columns)
            R = pd.concat([one, R[~k]], ignore_index=True)
    return R
EQ_SRC = "расчеты авторов по данным ЦИАН (объявления на 29.11.2026), 2ГИС и OpenStreetMap."
EQ_NOTE = ("Свободные помещения -- объявления ЦИАН об аренде торговых помещений и помещений свободного назначения внутри "
           "ТТК площадью не меньше площади формата, аренда по ставке объявления с НДС. Ставка без НДС дает те же "
           "равновесия, кроме одного в сегменте M (в нем \"'Лента'' открывает магазин в Таганском районе), выигрыши "
           "выше не больше чем на 0.5 млн руб. в месяц. Выигрыш -- изменение прибыли владельца в месяц "
           "к сегодняшней карте.")
table("a7d_lst_eq.tex", eq_rows(["L", "H"]),
      "Равновесия игры размещения с закрытием магазинов, когда открываться можно только в свободных помещениях: "
      "сегменты L и H", "tab:a:lsteq", "c" + PL(0.2) + "c" + XL + PL(0.2), EQ_SRC, app=True, size=r"\footnotesize",
      note=EQ_NOTE)
table("a7d_lst_eqM.tex", eq_rows(["M"]).drop(columns="Сегмент"),
      "Равновесия игры размещения с закрытием магазинов, когда открываться можно только в свободных помещениях: "
      "сегмент M", "tab:a:lsteqM", PL(0.2) + "c" + XL + PL(0.2), EQ_SRC, app=True, size=r"\footnotesize",
      note=EQ_NOTE + " Приведены все найденные равновесия (300 случайных стартов динамики наилучших ответов).")

nr = pd.read_csv(D + "p7_lst_near.csv")
t = pd.DataFrame({"Формат": nr.format.map(noyo), "Точка": nr.district.map(short),
                  "До помещения, м": nr.dist_m.map(lambda v: "больше 3 км" if pd.isna(v) else num(v)),
                  "Площадь, м$^2$": nr.area.map(lambda v: "--" if pd.isna(v) else num(v)),
                  "Ставка к районной": nr.ratio_listed_rd.map(lambda v: "--" if pd.isna(v) else num(v, 2)),
                  "В 500 м": nr.n_500, "В 1 км": nr.n_1000})
table("a7d_lst_near.tex", t, "Ближайшее свободное помещение нужной площади к рекомендованным точкам", "tab:a:lstnear",
      "ll" + XC * 5, "расчеты авторов по данным ЦИАН (объявления на 29.11.2026).", app=True, size=r"\small",
      note="Точка -- рекомендованное место: лучший ответ или равновесное место сети в одном из вариантов модели. "
           "В 500 м, в 1 км -- число подходящих помещений в этом радиусе. Ставка к районной -- "
           "ставка аренды в объявлении, деленная на ставку района, использованную в модели.")

# ---------- B. dynamics (20_dynamics.py; grid 660 runs, laptop + PC, 30.11) ----------
# In : model/data/p7_dyn_runs.csv, p7_dyn_implied.csv, p7_dyn_maps.csv (seed 0), stores.csv
# Out: paper/figures/p7d_dyn_curve.png, appendix/a7d_dyn_chains.png, appendix/a7d_dyn_map.png;
#      paper/tables/p7d_dyn_mstar.tex, appendix/a7d_dyn_chains.tex
if not os.path.exists(D + "p7_dyn_runs.csv"):
    print("  part B skipped: p7_dyn_runs.csv not found (20_dynamics.py runs overnight)")
    raise SystemExit
R = pd.read_csv(D + "p7_dyn_runs.csv")
IMP = pd.read_csv(D + "p7_dyn_implied.csv")
PLAYERS = {"L": [("X5", "Пятёрочка"), ("Магнит", "Магнит")],
           "M": [("Магнолия", "Магнолия"), ("X5", "Перекрёсток"), ("Сладкая жизнь", "Eurospar"), ("Лента", "Супер Лента")],
           "H": [("ВкусВилл", "ВкусВилл"), ("Магнит", "Азбука вкуса")]}
OWN_COL = {"X5": "#2370cd", "Магнит": "#d6453d", "Магнолия": "#8e5bd0", "Лента": "#e8a317",     # = f04_p7.py
           "Сладкая жизнь": "#00a3a3", "ВкусВилл": "#3aa845"}
REAL = IMP[IMP.who == "total"].groupby("seg").real.first().to_dict()
REAL_O = IMP.groupby(["seg", "who"]).real.first().to_dict()
# REC B15 (owner 03.12): m = IFRS 2025 cash opex (opex - D&A) / TTK rent, 0.64-1.29 (model/24_rec_b3.py) -> 0.6-1.3.
# Old (0.8, 1.5) + light band up to 3 (Moscow wages, no source) -> archive/REC/B15/. No light band now (UP = upper end).
M_IFRS, M_IFRS_UP = (0.6, 1.3), 1.3
SRC_DYN = ("расчеты авторов по данным 2ГИС, OpenStreetMap, ГИС ЖКХ, Росстата, akgrnm.ru, Московской биржи и "
           "отчетности сетей.")


def curve(c, model="DIAG", ann="base", start="real", col="total_mean"):
    d = R[(R.seg == c) & (R.model == model) & (R.ann_key == ann) & (R.start == start)]
    return d.groupby("m_mult")[col].agg(["mean", "min", "max"])


def mstar(c, model="DIAG", ann="base", start="real", who="total"):
    v = IMP[(IMP.seg == c) & (IMP.model == model) & (IMP.ann_key == ann) & (IMP.start == start) & (IMP.who == who)].m_star
    return float(v.iloc[0]) if len(v) else np.nan


from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# B1. stores in the segment vs other fixed costs m (main text)
fig, axs = plt.subplots(1, 3, figsize=(FW, 3.1), sharex=True, gridspec_kw={"wspace": 0.32})
for ax, c in zip(axs, SEGS):
    col = SEG_COL[c]
    ax.axvspan(*M_IFRS, color="#e9e9e9", lw=0, zorder=0)
    ax.axvspan(M_IFRS[1], M_IFRS_UP, color="#f5f5f5", lw=0, zorder=0)
    for model, start, ls, lw, cc in [("C0", "real", "-", 1.0, MUTED), ("DIAG", "empty", "--", 1.4, col),
                                     ("DIAG", "real", "-", 1.9, col)]:
        q = curve(c, model, "base", start)
        ax.fill_between(q.index, q["min"], q["max"], color=cc, alpha=0.2, lw=0)
        ax.plot(q.index, q["mean"], ls=ls, lw=lw, color=cc, zorder=3)
    ax.axhline(REAL[c], color=INK, lw=0.8, ls=":", zorder=2)
    ax.text(6, REAL[c] + 6, f"сейчас {REAL[c]}", ha="right", va="bottom", fontsize=8.5, color=INK)
    ms = mstar(c)
    ax.scatter([ms], [REAL[c]], s=34, c=col, edgecolors=INK, lw=0.8, zorder=5)
    ax.annotate(f"$m^*$ = {num(ms, 2)}", (ms, REAL[c]), xytext=(5, -15), textcoords="offset points", fontsize=8.5,
                color=INK, zorder=6)
    panel(ax, None, SEG_NAME[c], size=9.5)
    ax.set_xticks(range(7)); ax.set_xlim(0, 6); ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(COMMA); clean(ax)
axs[1].set_xlabel("прочие постоянные издержки магазина $m$, в долях аренды")
axs[0].set_ylabel("магазинов в сегменте")
h = [Line2D([], [], color=INK2, lw=1.9, label="M3, старт с сегодняшней карты"),
     Line2D([], [], color=INK2, lw=1.4, ls="--", label="M3, старт с пустой карты"),
     Line2D([], [], color=MUTED, lw=1.0, label="M2, старт с сегодняшней карты"),
     Patch(color="#e9e9e9", label="$m$ по отчетности сетей (МСФО)")]
fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.24))
save(fig, "p7d_dyn_curve.png")

# B2. by chain (appendix): M3, start from today's map, mean over random orders, band = min-max
fig, axs = plt.subplots(1, 3, figsize=(FW, 3.1), sharex=True, gridspec_kw={"wspace": 0.32})
for ax, c in zip(axs, SEGS):
    ax.axvspan(*M_IFRS, color="#e9e9e9", lw=0, zorder=0)
    for o, f in PLAYERS[c]:
        q = curve(c, col=f"{o}|mean")
        ax.fill_between(q.index, q["min"], q["max"], color=OWN_COL[o], alpha=0.2, lw=0)
        ax.plot(q.index, q["mean"], color=OWN_COL[o], lw=1.6, zorder=3)
        ax.axhline(REAL_O[(c, o)], color=OWN_COL[o], lw=0.9, ls=":", zorder=2)
    ax.axvline(mstar(c), color=INK2, lw=0.8, ls="--", zorder=2)
    panel(ax, None, SEG_NAME[c], size=9.5)
    ax.set_xticks(range(7)); ax.set_xlim(0, 6); ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(COMMA); clean(ax)
axs[1].set_xlabel("прочие постоянные издержки магазина $m$, в долях аренды")
axs[0].set_ylabel("магазинов сети")
h = [Line2D([], [], color=OWN_COL[o], lw=1.6, label=o) for o in OWN_COL]   # one colour = one owner (format in the note)
h += [Line2D([], [], color=INK2, lw=0.9, ls=":", label="сейчас (тем же цветом)"),
      Line2D([], [], color=INK2, lw=0.8, ls="--", label="$m^*$ сегмента")]
fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.24))
save(fig, "a7d_dyn_chains.png", app=True)

# B3. map (appendix): where the dynamics moves stores. M3, today's map as start, seed 0, grid m nearest to m*
MP = pd.read_csv(D + "p7_dyn_maps.csv")
ST = stores_ttk()
ST["sid"] = ST.id.astype(float)                    # maps keep ids as float (same rounding on both sides)
fig, axs = plt.subplots(1, 3, figsize=(FW, FW * 0.43), gridspec_kw={"wspace": 0.04})
fig.subplots_adjust(bottom=0.19, top=0.82)
for ax, c in zip(axs, SEGS):
    grid_m = np.array(sorted(MP[(MP.seg == c) & (MP.model == "DIAG") & (MP.ann_key == "base")].m_mult.unique()))
    m_ = float(grid_m[np.argmin(abs(grid_m - mstar(c)))])
    mp = MP[(MP.seg == c) & (MP.model == "DIAG") & (MP.ann_key == "base") & (MP.start == "real") & (MP.seed == 0) &
            (MP.m_mult == m_)]
    base_map(ax, T, segs, lw=0.08, gcol="#e8e8e8")
    owners = [o for o, _ in PLAYERS[c]]
    old = ST[(ST.segment == c) & ST.owner_group.isin(owners)]
    kept = set(mp[mp.kind == 0].store_id)
    for o in owners:
        k = old[(old.owner_group == o) & old.sid.isin(kept)]
        x = old[(old.owner_group == o) & ~old.sid.isin(kept)]
        n = mp[(mp.kind == 1) & (mp.owner == o)]
        nx = F.reindex(n.node.astype(int))
        ax.scatter(x.x, x.y, s=9, marker="x", c=MUTED, lw=0.7, zorder=3)
        ax.scatter(k.x, k.y, s=7, c=OWN_COL[o], lw=0, zorder=4)
        ax.scatter(nx.x, nx.y, s=20, marker="^", c=OWN_COL[o], edgecolors=INK, lw=0.4, zorder=5)
    n_new, n_cl = int((mp.kind == 1).sum()), int(len(old) - old.sid.isin(kept).sum())
    panel(ax, None, SEG_NAME[c] + chr(10) + f"$m$ = {num(m_, 2)}" + chr(10) + f"закрыто {n_cl}, открыто {n_new}", size=8.5)
h = [Line2D([], [], marker="o", ls="", ms=4, mfc=INK2, mec=INK2, label="сохраненный магазин"),
     Line2D([], [], marker="x", ls="", ms=5, mec=MUTED, label="закрытый магазин"),
     Line2D([], [], marker="^", ls="", ms=6, mfc=INK2, mec=INK, label="новый магазин")]
h += [Line2D([], [], marker="o", ls="", ms=5, mfc=OWN_COL[o], mec=OWN_COL[o], label=o) for o in OWN_COL]
fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.19))
save(fig, "a7d_dyn_map.png", app=True)


# B4. table m* (main text)
def cell(v):
    return "--" if pd.isna(v) else num(v, 2)


VARS = [("Основной расчет", "DIAG", "base", "real", "M3, старт с сегодняшней карты"),
        (None, "HIGHK", "base", "real", "M3, верхняя граница $k$"),     # REC2 block T (owner OK, TXT Q36)
        (None, "DIAG", "base", "empty", "M3, старт с пустой карты"),
        (None, "C0", "base", "real", "M2, старт с сегодняшней карты"),
        (None, "C0", "base", "empty", "M2, старт с пустой карты"),
        ("Затраты на открытие и стоимость капитала (M3, старт с сегодняшней карты)", "DIAG", "capex0", "real",
         "без затрат на открытие"),
        (None, "DIAG", "capex1", "real", "затраты на открытие вдвое выше"),
        (None, "DIAG", "wacc-3", "real", "WACC на 3 п.п. ниже"),
        (None, "DIAG", "wacc+3", "real", "WACC на 3 п.п. выше"),
        (None, "DIAG", "nominal", "real", "номинальная WACC 16.9\\%"),
        ("Маржа ниже (M3, старт с сегодняшней карты)", "DIAG_m12", "base", "real", "маржа 12\\%"),
        (None, "DIAG_m08", "base", "real", "маржа 8\\%")]
B2I = pd.read_csv(D + "rec_b2_dyn_implied.csv")
B2H = B2I[B2I.who == "total"].set_index("seg").m_star_high.dropna().to_dict()
rows, groups = [], {}
for i, (g, mdl, ann, st, lab) in enumerate(VARS):
    if g:
        groups[i] = g
    if mdl == "HIGHK":   # upper Moscow k (REC B2 dyn, 24_rec_b2_dyn.py); H formats all have k = 1 -> base m*
        rows.append([lab] + [cell(B2H.get(c, mstar(c))) for c in SEGS]); continue
    rows.append([lab] + [cell(mstar(c, mdl, ann, st)) for c in SEGS])
t = pd.DataFrame(rows, columns=["Вариант"] + [f"{SEG_NAME[c]}, сейчас {REAL[c]}" for c in SEGS])
n0 = {k: IMP[(IMP.model == k) & (IMP.ann_key == "base") & (IMP.start == "real") & (IMP.who == "total")]
      .set_index("seg").n_at_m0.round().astype(int).to_dict() for k in ["DIAG_m12", "DIAG_m08"]}
table("p7d_dyn_mstar.tex", t,
      "Прочие издержки магазина $m^*$, при которых динамика входа и выхода дает сегодняшнее число магазинов",
      "tab:dyn:mstar", XL + XC * 3, SRC_DYN, groups=groups,
      note="$m$ -- прочие постоянные издержки магазина (персонал, коммунальные платежи, логистика) в долях его аренды. "
           "Холдинги по очереди открывают или закрывают по одному магазину, если это повышает прибыль холдинга в текущем раунде. "
           "Открытие обходится в аннуитет затрат на новый магазин (половина затрат по отчетности X5 и Магнита, 202 тыс. руб. "
           "на м$^2$, 10 лет, реальная WACC 6.1\\%). Прогон -- 2000 раундов, первые 1000 отбрасываются, число магазинов "
           "усредняется по следующим 1000. $m^*$ -- значение, при котором это среднее равно сегодняшнему, разброс между "
           "случайными порядками ходов не больше 0.06. Прочерк -- магазинов меньше сегодняшнего даже при $m = 0$ "
           f"(маржа 12\\%: L {n0['DIAG_m12']['L']}, M {n0['DIAG_m12']['M']}, H {n0['DIAG_m12']['H']}, маржа 8\\%: L {n0['DIAG_m08']['L']}, "
           f"M {n0['DIAG_m08']['M']}, H {n0['DIAG_m08']['H']}). По отчетности сетей $m$ около {M_IFRS[0]}-{M_IFRS[1]} "
           "у магазинов у дома и 0.3-1.2 у супермаркетов, у премиальных сетей отчетности нет (раздел \\ref{ss:4.6}).")
           # TXT3 AUDIT 05.12: M at 12 % added (not reached since REC3), ranges by format (rec_b3_log.txt)

# B5. table by chain (appendix): M3, start from today's map
rows = []
for c in SEGS:
    ms = mstar(c)
    for o, f in PLAYERS[c]:
        q = curve(c, col=f"{o}|mean")["mean"]
        at = lambda m: num(float(np.interp(m, q.index.values, q.values)), 0)
        rows.append([c, noyo(f), noyo(o), REAL_O[(c, o)], at(0), at(1), at(ms), cell(mstar(c, who=o))])
t = pd.DataFrame(rows, columns=["Сегмент", "Сеть", "Владелец", "Сейчас", "Модель при $m = 0$", "Модель при $m = 1$",
                                "Модель при $m^*$ сегмента", "$m^*$ сети"])
table("a7d_dyn_chains.tex", t, "Число магазинов сетей в динамике входа и выхода и сегодня", "tab:a:dynchains",
      "lll" + XC * 5, SRC_DYN, app=True, size=r"\small",
      note="Модель M3, старт с сегодняшней карты, среднее по трем случайным порядкам ходов и по 1000 раундам после "
           "разгона. $m^*$ сегмента: L " + num(mstar("L"), 2) + ", M " + num(mstar("M"), 2) + ", H " + num(mstar("H"), 2) +
           ". $m^*$ сети -- издержки, при которых число магазинов сети равно сегодняшнему, прочерк -- не достигается "
           "на сетке $m$ от 0 до 6.")
