### .venv\Scripts\python.exe model\fig\f02_stage2.py
# Stage 2 (concentration, forms of competition): CR/HHI table + shares, price index (one base), price table,
# strategic groups map, services matrix, forms-of-competition tables, local monopoly / overlap on the walking graph.
# In : model/data/stores.csv, m0_buildings.parquet, type_shares_base.csv, p7_graph.npz (graph of 16_candidates.py),
#      New Documents/Micro-2_Project_Competitor analysis.xlsx (Price Indices, Competitor Overview, Service Matrix)
# Out: paper/tables/s2_*.tex, paper/figures/s2_*.png, paper/tables/appendix/a2_services.tex, model/fig/_cache/s2_local.csv
import sys
sys.path.insert(0, "model/fig")
from f00_common import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

XLSX = "New Documents/Micro-2_Project_Competitor analysis.xlsx"
GAP_BINS = [0, 2, 5, 10, 1e9]                     # minutes: how much farther the nearest rival owner is
GAP_LAB = ["до 2 мин", "2-5 мин", "5-10 мин", "больше 10 мин"]
OVERLAP_MIN = 10
SRC_PRICE = "расчеты авторов по ценам на сайтах и в приложениях сетей (сбор команды, ноябрь 2026 г.)"
st = stores_ttk()
st["seg"] = st.segment.fillna("--")


def conc(w):
    s = np.sort(w / w.sum())[::-1]                   # shares in [0, 1]; HHI on shares (owner 30.11): from 1/n to 1
    return dict(n=len(s), CR1=s[0] * 100, CR3=s[:3].sum() * 100, HHI=(s ** 2).sum())


# ---------- 1. concentration ----------
rows = []
for name, sub in [("Весь рынок", st), ("Сегмент L", st[st.seg == "L"]), ("Сегмент M", st[st.seg == "M"]), ("Сегмент H", st[st.seg == "H"])]:
    a = conc(sub.groupby("owner_group").rev_corr.sum().values)      # owner 02.12: with Moscow coefficient
    b = conc(sub.groupby("owner_group").size().values.astype(float))
    rows.append([name, a["n"], num(1 / a["n"], 3), num(a["CR1"], 1), num(a["CR3"], 1), num(a["HHI"], 3),
                 num(b["CR1"], 1), num(b["CR3"], 1), num(b["HHI"], 3)])
t = pd.DataFrame(rows, columns=["Рынок", H("Групп", "владельцев"), H("HHI при", "равных долях"),
                                H("CR1,", "\\%"), H("CR3,", "\\%"), "HHI", H("CR1,", "\\%"), H("CR3,", "\\%"), "HHI"])
hdr = r" & & & \multicolumn{3}{c}{по выручке} & \multicolumn{3}{c}{по числу магазинов} \\ \cmidrule(lr){4-6}\cmidrule(lr){7-9}"
table("s2_concentration.tex", t, "Концентрация рынка внутри ТТК по группам владельцев", "tab:s2:conc", "l" + XC * 8,
      "расчеты авторов по данным 2ГИС и отчетности сетей за 2025 г.", wide=True,
      note="CR1 и CR3 -- доля одной и трех крупнейших групп. HHI -- индекс Херфиндаля-Хиршмана, сумма квадратов долей "
           "(доли от 0 до 1). Он лежит между $1/n$, когда у всех $n$ групп равные доли (столбец 3, так же при "
           "симметричной олигополии Курно из $n$ фирм), и 1 при монополии. Величина $1/HHI$ -- число равных групп с той же "
           "концентрацией. Пороги ФАС в этих единицах: 0.1 (умеренная концентрация) и 0.2 (высокая). "
           "Выручка магазина -- средняя по формату в отчетности сети, умноженная на московский коэффициент формата "
           "(НДС одинаков для всех сетей и на доли не влияет). Группы владельцев: X5, \"'Магнит'' (с \"'Дикси'' и "
           "\"'Азбукой вкуса''), \"'ВкусВилл'', \"'Магнолия'', \"'Лента'', \"'Сладкая жизнь'' (Eurospar).")
txt = open(TAB + "s2_concentration.tex", encoding="utf-8").read().replace(r"\toprule", r"\toprule" + "\n" + hdr, 1)
open(TAB + "s2_concentration.tex", "w", encoding="utf-8").write(txt)

# ---------- 1b. reports -> revenue per store -> Moscow k (R3, 02.12; owner #47, rule F3: observed apart from derived) ----------
fin = pd.read_csv("data/financials/rev_per_store_params.csv")
fin["chain"] = fin.chain.replace({"Eurospar / Spar": "Eurospar"})
fin = fin[fin.chain != "Фасоль"].set_index("chain")
kk = pd.read_csv(D + "level_coef.csv").query("param == 'k_moscow'").set_index("format")
GR = "отчет группы"            # X5, Магнит, Лента: format revenue from the group's 2025 results (Lenta RAS is hidden)
REP = {"Пятёрочка": GR, "Перекрёсток": GR, "Магнит": GR, "Дикси": GR, "Супер Лента": GR,
       "Азбука вкуса": "РСБУ", "ВкусВилл": "РСБУ", "Магнолия": "РСБУ", "Eurospar": "РСБУ"}
# REC3.1: a range is shown whenever low != high (Магнолия k 1 with KM range 1-1.02)
# TXT3 CRIT2 05.12 (owner: one rounding rule, shown numbers multiply to shown results): k with 3 digits only when
# 2 digits would hide a value (Дикси 1.335), store averages exact (346.5), revenue per store and in Moscow with 1 digit
kfmt = lambda k_: ((num(k_.value, 2) if round(k_.value, 2) == round(k_.value, 3) else num(k_.value, 3)) if k_.value != 1 else "1.00",
                   f"{num(k_.low, 2)}-{num(k_.high, 2)}" if k_.low != k_.high else "--")
# REC3 / owner 04.12 ("в т.ч." variant): each chain row = its main format; the small format follows as an indented row
# "в т.ч. ..." (no own report). Eurospar and the small formats are priced by sales density (KM K4, km_small_formats.csv),
# so their revenue per store is NOT reported revenue / stores.
ORDER_R = ["Пятёрочка", "Магнит", "Дикси", "Перекрёсток", "Супер Лента", "Магнолия", "Eurospar", "Азбука вкуса", "ВкусВилл"]
DENS = set(pd.read_csv(D + "km_small_formats.csv").format.str.replace(" (ES option A)", "", regex=False))
rows = []
for f in ORDER_R:
    r = fin.loc[f]
    nav = (r.stores_2024 + r.stores_2025) / 2
    for x in [f] + SUBS.get(f, []):
        rps = st[st.format == x].rev_year_mln.median(); k_ = kk.loc[x]
        if x == f and x not in DENS:
            chk = r.format_rev_bn * 1000 / nav * (0.47 if f == "ВкусВилл" else 1)
            assert abs(chk - rps) < 0.6, (f, chk, rps)              # same number as stores.csv (P2a)
        mark = "$^{a}$" if x in DENS else ("$^{b}$" if x == "ВкусВилл" else "")
        nd = 1
        if x == f:
            nm = noyo(f).replace("Магнит", "Магнит у дома") if f == "Магнит" else noyo(f)
            rows.append([nm, REP[f], num(r.format_rev_bn, 1), (num(nav, 1) if nav % 1 else num(nav)) + ("$^{c}$" if f == "Магнолия" else ""),
                         num(rps, nd) + mark, *kfmt(k_), num(rps * k_.value, nd)])
        else:
            rows.append([r"\quad в т.ч. " + noyo(x), "--", "--", "--", num(rps, nd) + mark, *kfmt(k_), num(rps * k_.value, nd)])
t = pd.DataFrame(rows, columns=["Сеть, формат", "Источник", H("Выручка формата,", "млрд руб."),
                                H("Магазинов в России,", "в среднем за год"), H("На магазин,", "млн руб. в год"),
                                "$k$", H("Диапазон", "$k$"), H("В Москве,", "млн руб. в год")])
hdr = (r" & \multicolumn{3}{c}{отчетность за 2025 г.} & \multicolumn{4}{c}{расчет: выручка магазина} \\ "
       r"\cmidrule(lr){2-4}\cmidrule(lr){5-8}")
table("s2_reports.tex", t, "Выручка сетей по отчетности и выручка магазина", "tab:reports", XL + XL + XC * 6,
      "итоги 2025 г. групп X5, \"'Магнит'' и \"'Лента'', бухгалтерская отчетность (ГИР БО ФНС), расчеты авторов",
      note="Выручка без НДС. Отчет группы -- итоги года X5, \"'Магнита'' или \"'Ленты'' с выручкой и числом магазинов "
           "формата. Выручка на магазин -- выручка формата, деленная на среднее число его магазинов на начало и конец "
           "года. $k$ -- московский коэффициент, выручка в Москве -- выручка на магазин, умноженная на $k$. "
           "Строки \"'в т.ч.'' -- малые форматы сети, отдельной отчетности у них нет. $^{a}$ Малые форматы и \"'Eurospar'' "
           "-- плотность продаж сети с 1 м$^2$ торговой площади без НДС (у \"'Eurospar'' -- только офлайн), умноженная на "
           "торговую площадь формата. "
           "$^{b}$ Только продажи в магазинах, 47\\% выручки сети. "
           "$^{c}$ Оценка числа магазинов.")
txt = open(TAB + "s2_reports.tex", encoding="utf-8").read().replace(r"\toprule", r"\toprule" + "\n" + hdr, 1)
open(TAB + "s2_reports.tex", "w", encoding="utf-8").write(txt)
print("  ttk revenue bn/yr: reported", round(st.rev_year_mln.sum() / 1000, 1), "corrected", round(st.rev_corr.sum() / 1000, 1))

sh = pd.DataFrame({"rev": st.groupby("owner_group").rev_corr.sum(), "n": st.groupby("owner_group").size()})
sh = (sh / sh.sum() * 100).sort_values("rev")
fig, ax = plt.subplots(figsize=(FW, 3.9))
y = np.arange(len(sh))
ax.barh(y + 0.2, sh.rev, height=0.38, color="#2370cd", label="по выручке")
ax.barh(y - 0.2, sh.n, height=0.38, color="#9dc8f7", label="по числу магазинов")
for yy, a, b in zip(y, sh.rev, sh.n):
    ax.text(a + 0.4, yy + 0.2, num(a, 1), va="center", fontsize=9)
    ax.text(b + 0.4, yy - 0.2, num(b, 1), va="center", fontsize=9)
ax.set_yticks(y); ax.set_yticklabels([noyo(i).replace(" (франчайзи)", "") for i in sh.index])
ax.set_xlabel("доля рынка внутри ТТК, %"); clean(ax, "x"); ax.tick_params(axis="y", length=0)
ax.legend(frameon=False, loc="lower right")
save(fig, "s2_shares.png")

# ---------- 2. prices: one base = Пятерочка WITH discounts = 100 (owner TXT 03.12: same base as 3.3) ----------
pr = pd.read_excel(XLSX, sheet_name="Price Indices", header=0).iloc[:, [0, 1, 2, 5, 6]]
pr.columns = ["chain", "b_disc", "b_nodisc", "promo", "depth"]
pr["chain"] = pr.chain.str.strip()            # sheet has trailing spaces ("Пятерочка ")
SEGMAP = {"Пятерочка": "L", "Магнит": "L", "Дикси": "L", "Магнолия": "M", "Spar/Eurospar": "M", "Перекресток": "M",
          "Супер-лента": "M", "Вкусвилл": "H", "Азбука вкуса": "H", "Азбука daily": "H"}
pr = pr[pr.chain.isin(SEGMAP)].assign(seg=lambda d: d.chain.map(SEGMAP))
base = float(pr.loc[pr.chain == "Пятерочка", "b_disc"].iloc[0])
pr["i_disc"], pr["i_nodisc"] = pr.b_disc / base * 100, pr.b_nodisc / base * 100
pr["name"] = pr.chain.replace({"Spar/Eurospar": "Eurospar", "Супер-лента": "Супер Лента", "Вкусвилл": "ВкусВилл"})
q = pr[pr.chain != "Азбука daily"].sort_values("i_disc").reset_index(drop=True)
JOINT = {"Азбука вкуса": "Азбука вкуса,\nАзбука daily", "Eurospar": "Eurospar,\nEurospar Express",
         "Перекресток": "Перекресток,\nПерекресток Select"}             # formats sold at the same prices
fig, ax = plt.subplots(figsize=(FW, 5.4))
y = np.arange(len(q)) * 1.0
H_ = 0.38
for i, r in q.iterrows():
    for dy, v, alpha in [(H_ / 2, r.i_disc, 1.0), (-H_ / 2, r.i_nodisc, 0.4)]:
        ax.barh(y[i] + dy, v, height=H_, color=SEG_COL[r.seg], alpha=alpha)
        ax.text(v + 1.2, y[i] + dy, num(v, 1), va="center", fontsize=9, zorder=4,   # white box: the 100 line
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))       # never crosses a number
ax.axvline(100, color=INK2, lw=0.8, ls="--", zorder=1)
ax.set_yticks(y); ax.set_yticklabels([JOINT.get(n, n) for n in q.name])
ax.set_xlim(80, 190); ax.set_xlabel("стоимость корзины, Пятерочка со скидками = 100")
clean(ax, "x"); ax.tick_params(axis="y", length=0)
ax.legend(handles=[Patch(color=SEG_COL[c], label=SEG_NAME[c]) for c in SEGS],    # owner 30.11: legend = segments
          frameon=False, loc="lower right", fontsize=9.5)                         # only; dark/light bars -> note
save(fig, "s2_price_index.png")
pt = pr.sort_values(["seg", "i_disc"], key=lambda c: c.map({"L": 0, "M": 1, "H": 2}) if c.name == "seg" else c)
t = pd.DataFrame({"Сеть": pt.name, "Сегмент": pt.seg, H("Индекс,", "со скидками"): pt.i_disc.map(lambda v: num(v, 1)),
                  H("Индекс,", "без скидок"): pt.i_nodisc.map(lambda v: num(v, 1)),
                  H("Доля товаров", "со скидкой, \\%"): (pt.promo * 100).map(lambda v: num(v)),
                  H("Средняя", "скидка, \\%"): (pt.depth * 100).map(lambda v: num(v, 1))})
table("s2_price.tex", t, "Стоимость корзины из восьми товаров, доля товаров со скидкой и глубина скидки", "tab:s2:price",
      "lc" + XC * 4, SRC_PRICE,
      note="Индексы -- стоимость корзины относительно корзины \"'Пятерочки'' по ценам со скидками (= 100). Корзина: молоко, "
           "яйца, сахар, макароны, гречка, картофель, бананы, куриное филе. \"'Азбука daily'' продает по ценам "
           "\"'Азбуки вкуса''.")

# ---------- 3. strategic groups map: price x assortment, bubble = stores in TTK ----------
SKU = {"Пятерочка": 4.5, "Магнит": 5.5, "Дикси": 5.5, "Магнолия": 5.0, "Spar/Eurospar": 10.0, "Перекресток": 13.0,
       "Супер-лента": 8.0, "Вкусвилл": 4.5, "Азбука вкуса": 18.0, "Азбука daily": 4.0}
NST = {"Пятерочка": "Пятёрочка", "Магнит": "Магнит", "Дикси": "Дикси", "Магнолия": "Магнолия", "Spar/Eurospar": "Eurospar / Spar",
       "Перекресток": "Перекрёсток", "Супер-лента": "Супер Лента", "Вкусвилл": "ВкусВилл", "Азбука вкуса": "Азбука вкуса",
       "Азбука daily": "Азбука daily"}
cnt = st.groupby("chain").size()
fig, ax = plt.subplots(figsize=(FW, 4.6))
TXT = {"Магнит": (93, 8.6), "Магнолия": (114, 6.6), "Дикси": (112, 3.2), "Пятерочка": (101, 1.2)}   # label positions (data)
for _, r in pr.iterrows():
    n = int(cnt.get(NST[r.chain], 0))
    ax.scatter(r.i_disc, SKU[r.chain], s=n * 6 + 30, color=SEG_COL[r.seg], alpha=0.75, edgecolors="white", lw=1, zorder=3)
    if r.chain in TXT:
        ax.annotate(f"{r['name']} ({n})", (r.i_disc, SKU[r.chain]), xytext=TXT[r.chain], textcoords="data", fontsize=9.5,
                    va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    else:
        ax.annotate(f"{r['name']} ({n})", (r.i_disc, SKU[r.chain]), xytext=(12, 0), textcoords="offset points",
                    fontsize=9.5, va="center")
ax.set_xlabel("стоимость корзины со скидками, Пятерочка со скидками = 100")
ax.set_ylabel("ассортимент, тыс. товарных позиций")
ax.set_xlim(90, 190); ax.set_ylim(0, 20); ax.set_yticks([0, 4, 8, 12, 16, 20]); clean(ax, "both")
ax.legend(handles=[Patch(color=SEG_COL[c], alpha=0.75, label=SEG_NAME[c]) for c in SEGS], frameon=False, loc="upper left")
save(fig, "s2_strategic_groups.png")

# ---------- 4. services matrix (appendix) ----------
sm = pd.read_excel(XLSX, sheet_name="Service Matrix", header=0).iloc[:, :8]
sm.columns = ["Сеть", "Доставка", "Программа лояльности", "Быстрая оплата", "Выпечка", "Кофе, кафе", "Кулинария",
              "Гастро-услуги"]
sm = sm[sm["Сеть"] != "Мираторг"]
mark = lambda v: r"\cmark" if str(v).strip() == "✓" else ("--" if str(v).strip() in ["-", "nan"] else r"$\circ$")
for c in sm.columns[1:]:
    sm[c] = sm[c].map(mark)
sm["Сеть"] = sm["Сеть"].replace({"Spar/Eurospar": "Eurospar", "Супер-лента": "Супер Лента", "Вкусвилл": "ВкусВилл"})
table("a2_services.tex", sm, "Сервисы сетей", "tab:a:services", "l" + XC * 7, SRC_PRICE.replace("ценам", "данным"),
      app=True, size=r"\footnotesize",
      note=r"\cmark{} -- сервис есть во всех магазинах сети, $\circ$ -- не во всех, -- нет.")

# ---------- 5. forms of competition (content of the P8 draft, formatted) ----------
f1 = pd.DataFrame([
    ["Ценовая", "базовые цены, промоакции, карты лояльности",
     "три ценовых уровня; внутри L индексы 99-101; промо чаще у супермаркетов", "между сегментами, а не между соседними магазинами"],
    ["Ассортиментная", "широта ассортимента, собственные марки, специализация",
     "внутри одной ценовой группы есть и компактный, и широкий ассортимент", "различает форматы и следует из формата"],
    ["Сервисная", "доставка, лояльность, кулинария, кафе",
     "базовые сервисы есть у всех сетей, различается специализация", "слабо различает сети одного сегмента"],
    ["Территориальная", "выбор места, плотность сети",
     "медиана пути до своего сегмента 5-6 мин; у трети спроса магазин другой сети хотя бы на 5 мин дальше",
     "главная форма конкуренции внутри сегмента"]],
    columns=["Форма", "Инструменты", "Что наблюдаем", "Вывод"])
f1["Что наблюдаем"] = f1["Что наблюдаем"].str.replace(";", ",")
table("s2_forms.tex", f1, "Формы конкуренции: инструменты и наблюдения", "tab:s2:forms",
      PL(0.2) + XL + XL + XL, "составлено авторами.", stretch=1.35)
f2 = pd.DataFrame([
    ["Магазины у дома (L): Пятерочка, Магнит, Дикси", "цена и близость к дому", "близкие цены, стандартный базовый ассортимент"],
    ["Супермаркеты (M): Перекресток, Eurospar, Супер Лента, Магнолия", "цена, ассортимент и сервис",
     "широкий ассортимент, кулинария и пекарни, активные промоакции"],
    ["Премиальные сети (H): ВкусВилл, Азбука вкуса", "ассортимент, сервис и расположение",
     "более дорогая корзина, собственные марки и деликатесы"],
    ["Малые городские форматы: Азбука daily", "близость и скорость покупки", "компактный формат, покупка по пути"]],
    columns=["Группа", H("Основные факторы", "конкуренции"), "Обоснование"])
table("s2_groups.tex", f2, "Чем конкурируют сети разных групп", "tab:s2:segments", XL + XL + XL,
      "составлено авторами.", stretch=1.35)

# ---------- 6. local monopoly / overlap on the graph ----------
z = np.load(D + "p7_graph.npz")
G = csr_matrix((z["data"], z["indices"], z["indptr"]), shape=(int(z["N"]), int(z["N"])))
bn, bsd = z["bn"], z["bsd"]
_, NX, NY, snap = graph()
mb = pd.read_parquet(D + "m0_buildings.parquet")
bx, by = mb.x.values, mb.y.values
shr = pd.read_csv(D + "type_shares_base.csv").set_index("district")
st["node"], st["snap"] = snap(st.x.values, st.y.values)
rows, out, W = [], {"bld_id": mb.bld_id.values, "x": bx, "y": by}, {}
for c in SEGS:
    w = mb.D.values * mb.district.map(shr[f"p_{c}"]).values
    s = st[st.segment == c]
    owners = sorted(s.owner_group.unique())
    dist = np.full((len(owners), len(mb)), np.inf)
    for i, o in enumerate(owners):
        sn = s[s.owner_group == o].groupby("node").snap.min()        # exact multi-source with store snap offsets
        Ga = csr_matrix((np.r_[G.data, sn.values], np.r_[G.indices, sn.index.values],
                         np.r_[G.indptr, G.indptr[-1] + len(sn)]), shape=(G.shape[0] + 1, G.shape[0] + 1))
        dist[i] = dijkstra(Ga, directed=False, indices=G.shape[0])[bn] + bsd
    order = np.sort(dist, axis=0)
    gap = (order[1] - order[0]) / SPEED
    print(f"  {c}: nearest vs m0_buildings dist_{c}: median |diff| {np.median(np.abs(order[0] - mb[f'dist_{c}'].values)):.1f} m")
    out[f"gap_{c}"] = gap; W[c] = w
    rows.append([SEG_NAME[c], len(owners), num((w * (gap > 5)).sum() / w.sum() * 100, 1), num((w * (gap > 10)).sum() / w.sum() * 100, 1),
                 num((w * ((dist / SPEED) <= OVERLAP_MIN).sum(0).__ge__(2)).sum() / w.sum() * 100, 1), num(np.average(gap, weights=w), 1)])
t = pd.DataFrame(rows, columns=["Сегмент", "Групп владельцев", "Соперник дальше на 5+ мин, \\% спроса",
                                "Соперник дальше на 10+ мин, \\% спроса", "Две и более сети в 10 мин, \\% спроса",
                                "Средний отрыв, мин"])
table("s2_local_monopoly.tex", t, "Локальные монополии и перекрытие зон обслуживания по сегментам", "tab:s2:local",
      "l" + XC * 5, "расчеты авторов по данным 2ГИС, OpenStreetMap, Росстата и ГИС ЖКХ.",
      note="Для каждого здания по пешеходному графу найден ближайший магазин сегмента и ближайший магазин другой группы "
           "владельцев того же сегмента. Отрыв -- разница во времени пути до них. Доли считаются от всего спроса "
           "сегмента внутри ТТК (100\\%): здание входит в долю со своим спросом на этот сегмент, а не как одна "
           "единица.")
pd.DataFrame(out).to_csv(CACHE + "s2_local.csv", index=False)

T = ttk(); segs = graph_segs()
bounds = [0, 1, 2, 3, 5, 7, 10, 20]
cmap = LinearSegmentedColormap.from_list("b", BLUE_RAMP, N=len(BLUE_RAMP))
norm = BoundaryNorm(bounds, cmap.N)
fig, axs = plt.subplots(2, 2, figsize=(FW, FW * 1.02), gridspec_kw={"wspace": 0.04, "hspace": 0.12})
for ax, c, L_ in zip(axs.flat, SEGS, "123"):
    base_map(ax, T, segs, lw=0.08)
    g = out[f"gap_{c}"]; o = np.argsort(g)
    sc = ax.scatter(bx[o], by[o], c=g[o], s=np.clip(mb.D.values[o] / 60, 0.8, 14), cmap=cmap, norm=norm, linewidths=0, zorder=3)
    stores_on(ax, st[st.segment == c], 9)
    panel(ax, L_, SEG_NAME[c])
legend_panel(fig, axs[1, 1], sc, bounds, "дополнительное время до ближайшего\nмагазина другой сети сегмента, мин")
save(fig, "s2_local_monopoly.png")

# distribution of the gap: separate figure, large
share = np.array([[W[c][(out[f"gap_{c}"] >= lo) & (out[f"gap_{c}"] < hi)].sum() / W[c].sum() * 100
                   for lo, hi in zip(GAP_BINS[:-1], GAP_BINS[1:])] for c in SEGS])
fig, ax = plt.subplots(figsize=(FW, 2.9))
left = np.zeros(3); yy = np.arange(3)[::-1]
for j, lab in enumerate(GAP_LAB):
    ax.barh(yy, share[:, j], left=left, color=cmap(norm([0.5, 3, 6, 12][j])), height=0.62, label=lab, edgecolor="white")
    for k in range(3):
        ax.text(left[k] + share[k, j] / 2, yy[k], num(share[k, j]), ha="center", va="center", fontsize=10.5,
                color="white" if j >= 2 else INK)
    left += share[:, j]
ax.set_yticks(yy); ax.set_yticklabels([SEG_NAME[c] for c in SEGS]); ax.set_xlim(0, 100)
ax.set_xlabel("доля спроса сегмента, %")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.42, -0.25), ncol=4, title="дополнительное время до магазина другой сети",
          title_fontsize=10)
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
save(fig, "s2_local_gap.png")
