### .venv\Scripts\python.exe model\fig\f03_model.py
# Model blocks: parameters table, type shares, living-cost histogram, walking time (2x2: maps + distribution),
# demand by segment, calibration dot plot (M1 / M2 / M3), v-bounds table + curve, spacing table + permutation
# histograms, correction ladder, E1 profiles, sorting scatter, alternatives table.
# Model names as in the paper: M1 = nearest store of own type, all food spending (M0 in the code); M2 = one level
# multiplier (C0); M3 = own multiplier per category (lambda_c, base).
# In : model/data/{params,level_coef,type_shares_base,building_cost_full,m0_stores,m0_buildings,m0_profit,calib_c0_category,
#      v_bounds,v_curve,calib_e1_profile,stores}.csv/parquet, p7_graph.npz
# Out: paper/figures/m_*.png (m_living_cost_hist in the main text since 30.11), paper/figures/appendix/a3_*.png,
#      paper/tables/m_*.tex
import sys
sys.path.insert(0, "model/fig")
from f00_common import *
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr

VAT = 1.10
LAM_VARIANT = "VAT+MOSCOW"           # base level correction (P5b, accepted)
N_PERM = 20000                      # REC B11 (owner 03.12): was 2000; same as model/24_rec_b11.py
SEED = 20261203                    # REC B11: was 7
SRC_MODEL = "расчеты авторов по данным 2ГИС, OpenStreetMap, ГИС ЖКХ, Росстата и ЦИАН."
T = ttk(); segs = graph_segs()
par = pd.read_csv(D + "params.csv")
P = lambda p, v: float(par[(par.param == p) & (par.variant == v)].value.iloc[0])
cat = pd.read_csv(D + "calib_c0_category.csv")
LAM = cat[(cat.variant == LAM_VARIANT) & (cat.scope == "all538")].set_index("segment").lambda_c
lc = pd.read_csv(D + "level_coef.csv")
km = lc[lc.param == "k_moscow"].set_index("format").value

# ---------- 1. parameters table ----------
rows = [
    ["$\\kappa$", "вес работника в спросе, $D = R + \\kappa W$", "0.3", "предпосылка модели"],
    ["--", "скорость пешехода", "75 м/мин (4.5 км/ч)", "метаанализ \\citet{bohannon_2011}"],
    ["$E_0$", "траты на продукты на человека, руб. в месяц", num(P("E_food", "base")), "Росстат, Москва"],
    ["$PI_c$", "индекс цен корзины для L / M / H (со скидками, \"'Пятерочка'' = 100)",
     " / ".join(num(P("PI_type", f"{c}|disc|storew"), 1) for c in SEGS), "сбор цен командой"],
    ["$\\bar P_c$", "траты покупателя сегмента, $E_0 \\cdot PI_c / 100$, руб. в месяц",
     " / ".join(num(P("P_bar_BASE", c)) for c in SEGS), "расчеты авторов"],
    ["--", "НДС в тратах покупателей (продукты)", "10\\%", "Налоговый кодекс РФ"],
    ["$k$", "превышение выручки магазина в Москве над средней по сети",
     f"\"'Пятерочка'' {num(km['Пятёрочка'], 2)}, \"'Перекресток'' {num(km['Перекрёсток'], 2)}", "отчеты X5 за 2017 и 2024 гг., у других сетей -- размещение магазинов (раздел 2.1)"],
    ["$\\lambda_c$", "доля трат, достающаяся сетям сегмента, L / M / H", " / ".join(num(LAM[c], 3) for c in SEGS), "расчеты авторов"],
    ["$\\mu$", "валовая маржа: база / альтернативы", "0.25 / 0.12 и 0.08", "отчетность X5, \"'Магнита'', \"'Ленты''"],
    ["$\\tau$", "ценность времени, руб. за минуту", "8.2", "Росстат, доля 0.5 -- \\citet{usdot_2016}"],
    ["$N$", "походов в магазин в месяц", "16", "исследование Т-Банка"],
    ["$r_d$", "ставка аренды торговых помещений в районе, руб. за м$^2$ в месяц (медиана)", "4492", "akgrnm.ru"],
]
table("m_params.tex", pd.DataFrame(rows, columns=["", "Параметр", "Значение", "Источник"]), "Параметры модели",
      "tab:m:params", "c" + XL + PL(0.2) + PL(0.22), "составлено авторами.", stretch=1.3)

# ---------- 2. type shares by district ----------
sh = pd.read_csv(D + "type_shares_base.csv").sort_values("p_H")
fig, ax = plt.subplots(figsize=(FW, 5.6))
y = np.arange(len(sh)); left = np.zeros(len(sh))
NM = TYPE_NAME
for c in SEGS:
    ax.barh(y, sh[f"p_{c}"], left=left, color=SEG_COL[c], height=0.72, label=NM[c])
    left += sh[f"p_{c}"].values
for yy, d in zip(y, sh.D_ttk):                           # demand of the district inside TTK, grey, right margin
    ax.text(1.015, yy, (num(d / 1000) if d >= 1000 else "< 1"), va="center", fontsize=9, color=INK2)
ax.text(1.015, len(sh) - 0.3, "спрос в ТТК,\nтыс.", fontsize=9, color=INK2, va="bottom")
ax.set_yticks(y); ax.set_yticklabels(sh.district.map(short)); ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 1)))
ax.set_xlabel("доля жителей района"); ax.tick_params(axis="y", length=0)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=3)
save(fig, "m_type_shares.png")

# ---------- 3. living-cost histogram (MAIN text, owner 30.11 round 4: the two cutoffs are a key construction) ----------
# base variant = full districts, one yield (03b_types_full.py); TTK residents only, cutoffs = their terciles
bc = pd.read_parquet(D + "building_cost_full.parquet")
cuts = [float(bc.cut1.iloc[0]), float(bc.cut2.iloc[0])]
bc = bc[bc.in_ttk & (bc.R > 0) & bc.value.notna()]
chk = [float(np.interp(q, np.cumsum(bc.R.values[np.argsort(bc.value.values)]) / bc.R.sum(),
                       np.sort(bc.value.values))) for q in (1 / 3, 2 / 3)]
print(f"  living cost: {len(bc)} bld, R {bc.R.sum():.0f}; cuts {cuts[0]:.0f}/{cuts[1]:.0f} (check {chk[0]:.0f}/{chk[1]:.0f})")
edges = np.arange(800, 7000, 100)
fig, ax = plt.subplots(figsize=(FW, 3.6))
parts = [(bc.value >= lo) & (bc.value < hi) for lo, hi in [(0, cuts[0]), (cuts[0], cuts[1]), (cuts[1], 1e9)]]
ax.hist([bc.value[m] for m in parts], bins=edges, weights=[bc.R[m] / 1000 for m in parts], stacked=True,
        color=[SEG_COL[c] for c in SEGS], label=[NM[c] for c in SEGS])      # stacked: a bin across a cutoff is split
top = ax.get_ylim()[1]
for x, ha, dx in [(cuts[0], "right", -40), (cuts[1], "left", 40)]:   # left label ends at its line, right one starts
    ax.axvline(x, color=INK, lw=0.9, ls="--")
    ax.text(x + dx, top * 1.02, num(x), ha=ha, va="bottom", fontsize=9.5)
ax.set_ylim(0, top * 1.1)
ax.set_xlabel("стоимость жилья: аренда или вмененная аренда, руб. за м$^2$ в месяц")
ax.set_ylabel("жителей, тыс."); clean(ax)
ax.legend(frameon=False); ax.xaxis.set_major_formatter(COMMA)
save(fig, "m_living_cost_hist.png")

# ---------- 4. walking time: 3 maps + distribution (2x2) and demand by segment ----------
st = pd.read_csv(D + "m0_stores.csv", dtype={"id": str})
st["x"], st["y"] = to_m.transform(st.lon.values, st.lat.values)
b = pd.read_parquet(D + "m0_buildings.parquet")
bounds = [0, 3, 6, 9, 12, 15, 20, 40]
cmap = LinearSegmentedColormap.from_list("b", BLUE_RAMP, N=len(BLUE_RAMP)); norm = BoundaryNorm(bounds, cmap.N)


def wq(v, w, q):
    o = np.argsort(v); c = np.cumsum(w[o]); return v[o][np.searchsorted(c, q * c[-1])]


fig, axs = plt.subplots(2, 2, figsize=(FW, FW * 1.02), gridspec_kw={"wspace": 0.04, "hspace": 0.12})
for ax, c, L_ in zip(axs.flat, SEGS, "123"):
    base_map(ax, T, segs, lw=0.08)
    o = np.argsort(b[f"t_{c}"].values)
    sc = ax.scatter(b.x.values[o], b.y.values[o], c=b[f"t_{c}"].values[o], s=np.clip(b.D.values[o] / 60, 0.8, 14),
                    cmap=cmap, norm=norm, linewidths=0, zorder=3)
    stores_on(ax, st[st.segment == c], 9)
    panel(ax, L_, SEG_NAME[c])
legend_panel(fig, axs[1, 1], sc, bounds, "время пешком до ближайшего\nмагазина этого сегмента, мин")
save(fig, "m_p3_map_time.png")

# distribution of walking time: separate figure, share of demand within t minutes (cumulative)
fig, ax = plt.subplots(figsize=(FW, 3.4))
tt = np.linspace(0, 30, 301)
for c in SEGS:
    t, w = b[f"t_{c}"].values, b[f"Q_{c}"].values
    o = np.argsort(t); cw = np.cumsum(w[o]) / w.sum()
    ax.plot(tt, np.interp(tt, t[o], cw) * 100, color=SEG_COL[c], lw=2, label=SEG_NAME[c])
ax.set_xlabel("время пешком до ближайшего магазина своего сегмента, мин")
ax.set_ylabel("доля спроса сегмента, %"); ax.set_xlim(0, 30); ax.set_ylim(0, 101); clean(ax, "both")
ax.legend(frameon=False, loc="lower right")
save(fig, "m_time_dist.png")
for c in SEGS:                                  # numbers for the figure note (owner 30.11: say plainly what 100% is)
    t, w = b[f"t_{c}"].values, b[f"Q_{c}"].values
    print(f"  time {c}: demand {w.sum():.0f}; within 5 min {w[t <= 5].sum() / w.sum() * 100:.1f}%, 10 min "
          f"{w[t <= 10].sum() / w.sum() * 100:.1f}%; median {wq(t, w, .5):.1f}, p90 {wq(t, w, .9):.1f}")

rows = []
for c in SEGS:
    t, w = b[f"t_{c}"].values, b[f"Q_{c}"].values
    s = st[st.segment == c]
    rows.append([c, len(s), num(w.sum()), num(s.Q.mean()), num(wq(t, w, 0.5), 1), num(wq(t, w, 0.9), 1)])
table("m_m0_segments.tex", pd.DataFrame(rows, columns=["Сегмент", "Магазинов", "Покупателей сегмента",
                                                      "Покупателей на магазин", "Время пути, медиана, мин",
                                                      "Время пути, 90\\% спроса, мин"]),
      "Спрос и доступность по сегментам", "tab:m:m0", "l" + XC * 5, SRC_MODEL,
      note="Покупатели -- единицы спроса $D_i p_{c,d(i)}$, отнесенные к ближайшему магазину сегмента. Медиана "
           "времени пути -- время, за которое до ближайшего магазина своего сегмента доходит половина покупателей "
           "сегмента внутри ТТК, 90\\% -- то же для девяти десятых покупателей.")

# ---------- 5. calibration: ratio model / report per format, M1 / M2 / M3 ----------
pf = pd.read_csv(D + "m0_profit.csv", dtype={"id": str})
pf["placeholder"] = pf["flags"].fillna("").str.contains("rev_same|rev_placeholder") | \
    pf.rev_src.fillna("").str.contains("приравнен|подставлена|та же средняя")
pf["rev_m0"] = pf.P_bar * pf.Q / VAT
pf["rev_tgt"] = pf.rev_month * pf.format.map(km).fillna(1.0)
K = pf.groupby(["segment", "format"]).agg(n=("id", "size"), m0=("rev_m0", "mean"), rep=("rev_tgt", "mean"),
                                        ph=("placeholder", "any")).reset_index()
fit = ~K.ph
lam0 = float(np.exp(np.log(K.rep[fit] / K.m0[fit]).mean()))
K["o"] = K.segment.map({"L": 0, "M": 1, "H": 2})
K = K.sort_values(["o", "rep"], ascending=[False, True]).reset_index(drop=True)
K = K[~K.ph].reset_index(drop=True)      # formats without own reporting (Азбука daily, Eurospar Express) not shown
fit = ~K.ph
preds = {"M1": K.m0, "M2": K.m0 * lam0, "M3": K.m0 * K.segment.map(LAM)}
fig, ax = plt.subplots(figsize=(FW, 4.8))
y = np.arange(len(K))
for c in SEGS:
    k = (K.segment == c).values
    ax.axhspan(y[k].min() - 0.5, y[k].max() + 0.5, color=SEG_COL[c], alpha=0.07, lw=0)
    ax.text(0.17, y[k].mean(), c, fontsize=13, color=SEG_COL[c], ha="center", va="center", fontweight="bold")
for name, mk, fc in [("M1", "o", "white"), ("M2", "s", "#9a9a9a"), ("M3", "D", INK)]:
    r = preds[name] / K.rep
    ax.scatter(r, y, marker=mk, s=46, facecolors=fc, edgecolors=INK, lw=1, zorder=3, label=name)
    g = np.log(r[fit]); print(f"  calibration {name}: RMSE log {np.sqrt((g ** 2).mean()):.3f}")
for yy in y:
    ax.plot([min(preds[n][yy] / K.rep[yy] for n in preds), max(preds[n][yy] / K.rep[yy] for n in preds)], [yy, yy],
            color=MUTED, lw=1, zorder=2)
ax.axvline(1, color=DIV_NEG, lw=1.2)
ax.set_xscale("log"); ax.set_xlim(0.15, 14)
ax.set_xticks([0.25, 0.5, 1, 2, 4, 8]); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 2).rstrip("0").rstrip(".")))
from matplotlib.ticker import NullFormatter, NullLocator
ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_yticks(y); ax.set_yticklabels([noyo(f) for f in K.format])
ax.set_xlabel("выручка на магазин в модели / по отчетности (с поправкой на Москву), раз")
clean(ax, "x"); ax.tick_params(axis="y", length=0)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
save(fig, "m_calibration.png")

# ---------- 6. v-bounds table + curve ----------
v = pd.read_csv(D + "v_bounds.csv"); v = v[v.base]
t = pd.DataFrame({"Покупатель": v.t, H("Другой", "сегмент"): v.c,
                  "50\\%": v.dv_trip_q50.map(num), "90\\%": v.dv_trip_q90.map(num), "95\\%": v.dv_trip_q95.map(num),
                  "100\\%": v.dv_trip_q100.map(num), H("95\\%,", "в месяц"): v.dv_month_q95.map(num)})
table("m_v_bounds.tex", t, "Минимальная разница ценностей своего и другого формата $\\Delta v_{t,c}$, при которой правило "
      "выбора рационально, руб.", "tab:m:v", "cc" + "r" * 5, SRC_MODEL, wide=False,
      note="Столбцы 50-100\\% -- доля спроса сегмента $t$, для которой правило должно выполняться. Значения -- в руб. за поход. "
           "Ценность времени 8.2 руб. в минуту, 16 походов в месяц, путь туда и обратно.")
txt = open(TAB + "m_v_bounds.tex", encoding="utf-8").read().replace(
    r"\toprule", r"\toprule" + "\n" + r" & & \multicolumn{4}{c}{руб. за поход, доля спроса} & \\ \cmidrule(lr){3-6}", 1)
open(TAB + "m_v_bounds.tex", "w", encoding="utf-8").write(txt)
vc = pd.read_csv(D + "v_curve.csv")
fig, ax = plt.subplots(figsize=(FW, 3.9))
cols = {("L", "M"): "#257de0", ("L", "H"): "#6aabf1", ("M", "L"): "#f47230", ("M", "H"): "#f9a06b",
        ("H", "L"): "#00b894", ("H", "M"): "#7fd8c0"}
for (tt, cc), col in cols.items():
    s = vc[(vc.t == tt) & (vc.c == cc)].sort_values("coverage")
    ax.plot(s.coverage * 100, s.dv_trip, color=col, lw=1.8, label=f"{tt} против {cc}")
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xlabel("доля спроса сегмента, для которой правило рационально, %")
ax.set_ylabel("$\\Delta v$, руб. за поход")
clean(ax); ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18)); ax.yaxis.set_major_formatter(COMMA)
save(fig, "a3_v_curve.png", app=True)

# ---------- 7. spacing: store-to-store graph distances, permutation nulls ----------
z = np.load(D + "p7_graph.npz")
G = csr_matrix((z["data"], z["indices"], z["indptr"]), shape=(int(z["N"]), int(z["N"])))
_, _, _, snap = graph()
st["node"], st["snap"] = snap(st.x.values, st.y.values)
un, inv = np.unique(st.node.values, return_inverse=True)
DM = np.vstack([dijkstra(G, directed=False, indices=un[i:i + 40])[:, un] for i in range(0, len(un), 40)])
DS = DM[inv][:, inv] + st.snap.values[:, None] + st.snap.values[None, :]
np.fill_diagonal(DS, np.inf)
DS[(st.node.values[:, None] == st.node.values[None, :]) & ~np.eye(len(st), dtype=bool)] = 0.0
lab = st.segment.values


def nn_med(labels, a, b_):
    return np.median(DS[np.ix_(labels == a, labels == b_)].min(1))


rng = np.random.default_rng(SEED)
null = {c: [] for c in SEGS}
for _ in range(N_PERM):
    p = rng.permutation(lab)
    for c in SEGS:
        null[c].append(nn_med(p, c, c))
obs = {c: nn_med(lab, c, c) for c in SEGS}
fig, axs = plt.subplots(1, 3, figsize=(FW, 2.8), sharey=True)
rows = []
for ax, c, L_ in zip(axs, SEGS, "123"):
    n = np.array(null[c]); pval = (n >= obs[c]).mean()
    ax.hist(n, bins=35, color=MUTED); ax.axvline(obs[c], color=SEG_COL[c], lw=2)
    panel(ax, L_, SEG_NAME[c]); ax.set_xlabel("медиана, м"); clean(ax)
    rows.append([SEG_NAME[c], num(obs[c]), num(np.median(n)), num(np.quantile(n, .05)) + "-" + num(np.quantile(n, .95)),
                 num(obs[c] / np.median(n), 2), num(pval, 3)])
axs[0].set_ylabel("перестановок")
save(fig, "a3_spacing_perm.png", app=True)
table("m_spacing.tex", pd.DataFrame(rows, columns=["Сегмент", H("Наблюдаемая", "медиана, м"), H("Случайное", "размещение, м"),
                                                  H("5-95\\%", "случайного"), "Отношение", "$p$-значение"]),
      "Расстояние до ближайшего магазина своего сегмента: наблюдаемое и при случайном размещении", "tab:m:spacing",
      "l" + XC * 5, SRC_MODEL,
      note=f"Случайное размещение -- {num(N_PERM)} перестановок меток сегмента по тем же 538 адресам, расстояния по "
           "пешеходному графу. $p$ -- доля перестановок, в которых медиана не меньше наблюдаемой.")

# ---------- 8. correction ladder (appendix / slides) ----------
steps = [("M0", "без поправок"), ("VAT", "+ НДС"), ("VAT+MOSCOW", "+ московский коэффициент (база)"),
         ("VAT+MOSCOW+KAPPA01", "+ вес работника 0.1")]
c2 = cat[cat.scope == "all538"]
fig, ax = plt.subplots(figsize=(FW, 3.6))
xs = np.arange(4); wdt = 0.2
for j, (vname, lab_) in enumerate(steps):
    vals = c2[c2.variant == vname].set_index("segment").overstatement.reindex(["L", "M", "H", "ALL"])
    ax.bar(xs + (j - 1.5) * wdt, vals, width=wdt * 0.92, color=["#cfcfcf", "#a5a5a5", "#2370cd", "#9dc8f7"][j], label=lab_)
    for x, val in zip(xs + (j - 1.5) * wdt, vals):
        ax.text(x, val + 0.06, num(val, 1), ha="center", fontsize=8.5)
ax.axhline(1, color=INK2, lw=0.8, ls="--")
ax.set_xticks(xs); ax.set_xticklabels(["L", "M", "H", "все сети"])
ax.set_ylabel("модель M1 / отчетность, раз"); clean(ax)
ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
save(fig, "a3_level_ladder.png", app=True)

LAD = [("M0", "нет"), ("VAT", "НДС"), ("MOSCOW", "Москва"), ("KAPPA01", "$\\kappa = 0.1$"),
       ("VAT+MOSCOW", "НДС + Москва (основной вариант)"), ("VAT+KAPPA01", "НДС + $\\kappa = 0.1$"),
       ("MOSCOW+KAPPA01", "Москва + $\\kappa = 0.1$"), ("VAT+MOSCOW+KAPPA01", "НДС + Москва + $\\kappa = 0.1$"),
       ("VAT+MOSCOW_low", "НДС + Москва, нижняя граница $k$"), ("VAT+MOSCOW_high", "НДС + Москва, верхняя граница $k$")]
rows = []
for vname, lab_ in LAD:
    vals = c2[c2.variant == vname].set_index("segment").overstatement.reindex(["L", "M", "H", "ALL"])
    rows.append([lab_] + [num(x, 2) for x in vals])
table("a3_ladder.tex", pd.DataFrame(rows, columns=["Поправки", "L", "M", "H", "Все сети"]),
      "Во сколько раз модель M1 завышает выручку сетей при разных поправках уровня", "tab:a:ladder", PL(0.42) + XC * 4,
      "расчеты авторов по данным отчетности сетей за 2025 г., годового отчета X5 Retail Group за 2017 г. и Росстата.",
      app=True, groups={0: "Отдельные поправки", 4: "Сочетания поправок", 8: "Устойчивость основного варианта"},
      note="В ячейках -- суммарная выручка сетей сегмента в модели M1, деленная на суммарную отчетную выручку тех же "
           "магазинов. Поправки. \"'НДС'' -- траты покупателей включают НДС 10\\% на продукты, а выручка в отчетности "
           "указана без НДС, поэтому траты в модели делятся на 1.1. \"'Москва'' -- отчетная выручка на магазин средняя "
           "по стране, она умножается на коэффициент $k$, во сколько раз магазин сети в Москве продает больше "
           # OLD (REP3 05.12, k before REC3): Перекресток 1.53, Дикси 1.34, Супер Лента 1.27, k = 1 for ВкусВилл,
           # Азбука, Магнолия, Eurospar; bounds = unit elasticity / 2017 turnover (Пятерочка 1.41-2.38)
           "среднего магазина сети: \"'Пятерочка'' и \"'Магнит у дома'' 1.67, \"'Перекресток'' и \"'Перекресток Select'' "
           "1.42, Eurospar и \"'Eurospar Express'' 1.38, \"'Супер Лента'' 1.50, \"'Дикси'' 1.335, \"'ВкусВилл'' 1.19, "
           "\"'Азбука вкуса'' 1.09, у \"'Магнолии'' и \"'Азбуки daily'' $k = 1$ (их средняя по сети уже московская). "
           "Для \"'Пятерочки'' $k$ оценен по выручке X5 по федеральным округам за 2017 г. (таблица \\ref{tab:a:x5}), для "
           "\"'Перекрестка'' -- по отчету X5 за 2024 г., для остальных сетей -- по размещению их магазинов. Границы $k$ -- "
           "диапазоны таблицы \\ref{tab:a:km} (для \"'Пятерочки'' 1.33-1.90). \"'$\\kappa = 0.1$'' -- вес работника в спросе "
           "0.1 вместо 0.3. Границы $k$ показаны только для основного варианта, потому что служат проверкой его "
           "устойчивости.")

# ---------- 9. E1 profiles (appendix) ----------
e = pd.read_csv(D + "calib_e1_profile.csv"); e = e[e.variant == "OUT"]
fig, axs = plt.subplots(3, 4, figsize=(FW, 5.6), sharex=True, sharey=True)
for i, tt in enumerate(SEGS):
    for j, cc in enumerate(["0", "L", "M", "H"]):
        ax = axs[i, j]; s = e[(e.t == tt) & (e.c.astype(str) == cc)].sort_values("s")
        if len(s):
            ax.plot(s.s, s.rmse_log, color=SEG_COL[tt], lw=1.6)
            k = s.rmse_log.idxmin(); ax.scatter(s.s[k], s.rmse_log[k], color=INK, s=12, zorder=3)
        ax.set_title(f"$s_{{{tt},{cc}}}$", fontsize=10, loc="left")
        clean(ax, "both")
for ax in axs[-1]:
    ax.set_xlabel("значение доли")
for ax in axs[:, 0]:
    ax.set_ylabel("ошибка")
save(fig, "a3_e1_profile.png", app=True)

# ---------- 10. sorting scatter (appendix) ----------
so = pd.read_csv(D + "stores.csv")
so = so[so.in_ttk & so.segment.notna()].merge(sh[["district", "p_L", "p_M", "p_H"]], on="district")
dd = so.groupby("district").agg(n=("id", "size"), **{f"share_{c}": ("segment", lambda s, c=c: (s == c).mean()) for c in SEGS},
                                **{f"p_{c}": (f"p_{c}", "first") for c in SEGS})
dd = dd[dd.n >= 5]
fig, axs = plt.subplots(1, 3, figsize=(FW, 2.9), sharey=True)
for ax, c, L_ in zip(axs, SEGS, "123"):
    rho, p = spearmanr(dd[f"p_{c}"], dd[f"share_{c}"])
    ax.scatter(dd[f"p_{c}"], dd[f"share_{c}"], s=dd.n * 0.9, color=SEG_COL[c], alpha=0.8, edgecolors="white")
    panel(ax, L_, f"{SEG_NAME[c]}, $\\rho$ = {num(rho, 2)}", size=9.5)
    ax.set_xlabel(f"доля жителей типа {c}"); clean(ax, "both")
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(FuncFormatter(lambda v, _: num(v, 1)))
axs[0].set_ylabel("доля магазинов сегмента")
save(fig, "a3_sorting.png", app=True)

# ---------- 11. alternatives table (short: the text carries the argument) ----------
alt = [["M1", "все траты покупателей достаются ближайшему магазину своего сегмента", "верхняя граница выручки"],
       ["M2", "M1 с одной общей долей трат, достающейся сетям", "эталон для сравнения"],
       ["M3", "M1 со своей долей трат на каждый сегмент", "\\textbf{основная}"],
       ["M3 с подобранными долями", "доли $\\lambda_c$ подобраны по минимуму ошибки, а не по завышению сегментов",
        "ошибка 0.62, почти как у основной M3 (0.63)"],   # REC4 05.12: 0.618 vs 0.627 (rec_b8_log)
       ["Матрица выбора сегмента", "покупатель типа $t$ ходит в магазины сегмента $c$ с вероятностью $s_{t,c}$", "не идентифицируется"],
       ["Логит-выбор из ближайших магазинов", "выбор зависит от ценности сегмента и пути", "не оценивается"],
       ["Модель Хаффа", "доля магазина растет с площадью и падает с расстоянием", "площадь только по формату, расстояние не идентифицируется"],
       ["Магазины за кольцом", "конкуренты у кромки ТТК", "эффект 1-3\\% спроса"],
       ["Пороги входа, структурные модели входа", "много рынков или даты открытия", "неприменимы"]]
table("m_alternatives.tex", pd.DataFrame(alt, columns=["Модель", "Суть", "Итог"]),
      "Рассмотренные модели спроса", "tab:m:alt", PL(0.25) + XL + PL(0.17), "составлено авторами.", stretch=1.3)
