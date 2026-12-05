### .venv\Scripts\python.exe model\fig\f01_stage1.py
# Stage 1 (players, territory, data): stores map, players table, demand map, demand by district, data completeness.
# In : model/data/stores.csv, buildings_ttk.parquet, demand_by_district.csv, params.csv, data/districts.gpkg,
#      data/final/district_summary.csv (completeness by district), data/final/stores_vs_osm.csv
# Out: paper/figures/s1_stores_map.png, s1_demand_map.png; paper/tables/s1_players.tex;
#      paper/tables/appendix/a1_demand_district.tex; paper/figures/appendix/a1_coverage.png, a1_stores_vs_osm.png
import sys
sys.path.insert(0, "model/fig")
from f00_common import *
from matplotlib.colors import LogNorm, LinearSegmentedColormap

T = ttk()
segs = graph_segs()
st = stores_ttk()
dist = districts()
dist_in = dist.assign(geometry=dist.geometry.intersection(T[0]))
dist_in = dist_in[~dist_in.geometry.is_empty & (dist_in.area > 2e5)]
SRC_STORES = "расчеты авторов по данным 2ГИС (выгрузка ноябрь 2026 г.) и OpenStreetMap"

# ---------- 1. stores map ----------
fig, ax = plt.subplots(figsize=(FW, FW * 0.92))
base_map(ax, T, segs, lw=0.12, gcol="#dddddd")
for g in dist_in.geometry:
    for poly in getattr(g, "geoms", [g]):
        if poly.geom_type == "Polygon":
            ax.plot(*poly.exterior.xy, color="#9a9a9a", lw=0.5, ls=(0, (3, 2)), zorder=2)
for _, r in dist_in.iterrows():
    p = r.geometry.representative_point()
    dx, dy = {"Красносельский": (650, -250), "Мещанский": (-350, 0)}.get(short(r["name"]), (0, 0))   # labels overlapped
    ax.text(p.x + dx, p.y + dy, short(r["name"]), fontsize=7.5, color="#7a7a7a", ha="center", va="center", zorder=2)
for c in SEGS:
    s = st[st.segment == c]
    ax.scatter(s.x, s.y, s=16, c=SEG_COL[c], linewidths=0.4, edgecolors="white", zorder=4, label=f"{SEG_NAME[c]}: {len(s)}")
ax.legend(frameon=True, framealpha=0.9, edgecolor="none", loc="lower left", fontsize=9.5, markerscale=1.4)
save(fig, "s1_stores_map.png")

# ---------- 2. players table ----------
pi = pd.read_csv(D + "params.csv")
pi = pi[pi.param == "PI_chain"].assign(chain=lambda d: d.variant.str.split("|").str[0], v=lambda d: d.variant.str.split("|").str[1])
pi = pi.pivot(index="chain", columns="v", values="value")
g = st.groupby(["owner_group", "chain", "format"], dropna=False).agg(
    seg=("segment", "first"), n=("id", "size"), area=("area_m2", "median"), rev=("rev_year_mln", "median"),
    proxy=("rev_src", lambda f: f.fillna("").str.contains("приравнен|та же|подставлена|плотность").any())).reset_index()
# owner 04.12 (REC3, "в т.ч." variant): sub-formats differ 3-5x from the parent (revenue, area) -> NOT averaged. The
# parent row counts the whole chain (incl. its small format), area / revenue are the main format's; the small format
# follows as an indented row "в т.ч. ..." with its own numbers.
g["seg"] = g.seg.fillna("--")
g["pi"] = g.chain.map(pi["disc"])
g["o"] = g.seg.map({"L": 0, "M": 1, "H": 2, "--": 3})
g["grp"] = g.format.replace(PARENT)
g["sub"] = g.format.isin(list(PARENT))
g["n_grp"] = g.groupby("grp").n.transform("sum")
g = g.sort_values(["o", "n_grp", "grp", "sub"], ascending=[True, False, True, True])
INDENT = r"\quad в т.ч. "
def nm_(f, sub):
    return (INDENT if sub else "") + noyo(f).replace("Магнит", "Магнит у дома") if f == "Магнит" else (INDENT if sub else "") + noyo(f)
g["n_show"] = np.where(g["sub"], g.n, g.n_grp)
tab = pd.DataFrame({"Формат": [(INDENT if s else "") + (c if c == f else f) for c, f, s in zip(g.chain, g.format, g["sub"])],
                    "Группа": np.where(g["sub"], "", g.owner_group.str.replace(" (франчайзи)", "")),
                    "Сегмент": np.where(g["sub"], "", g.seg), "Магазинов": g.n_show, "Площадь, м$^2$": g.area.map(num),
                    "Выручка на магазин, млн руб. в год": [num(v) + ("$^{a}$" if p else "") for v, p in zip(g.rev, g.proxy)]})
tab.loc[len(tab)] = [r"\textit{Итого}", "", "", int(g[~g["sub"]].n_grp.sum()), "", ""]
table("s1_players.tex", tab, "Продуктовые сети внутри ТТК", "tab:s1:players", "llc" + XC * 3,
      "расчеты авторов по данным 2ГИС, OpenStreetMap и отчетности сетей за 2025 г. (РСБУ, МСФО, пресс-релизы)",
      note="Число магазинов сети -- вместе с ее малым форматом (строка \"'в т.ч.''), площадь и выручка в строке сети -- "
           "основного формата. Площадь -- общая площадь магазина формата. Выручка на магазин -- выручка формата по "
           "стране, деленная на число его магазинов. $^{a}$ Отдельной отчетности по формату нет: выручка -- плотность "
           "продаж сети с 1 м$^2$ торговой площади, умноженная на торговую площадь формата (см. раздел \\ref{sec:s1:data}).")

# final paper (R3, 02.12): players without revenue (revenue -> s2_reports.tex), headers say statistic and scope (F2)
g2 = g[g.seg != "--"]
tab2 = pd.DataFrame({"Сеть, формат": [nm_(f, s) for f, s in zip(g2.format, g2["sub"])],
                     "Холдинг": np.where(g2["sub"], "", g2.owner_group), "Сегмент": np.where(g2["sub"], "", g2.seg),
                     "Магазинов внутри ТТК": g2.n_show.values,
                     "Типовая общая площадь магазина, м$^2$": g2.area.map(num).values})
tab2.loc[len(tab2)] = [r"\textit{Итого}", "", "", int(g2[~g2["sub"]].n_grp.sum()), ""]
table("s1_players_short.tex", tab2, "Продуктовые сети внутри ТТК", "tab:players", XL + XL + "c" + XC * 2,
      "2ГИС, сайты и отчетность сетей, расчеты авторов",
      note="Число магазинов сети -- вместе с ее малым форматом (строка \"'в т.ч.''), площадь в строке сети -- основного "
           "формата. Типовая площадь -- общая площадь магазина формата по данным сети. "
           "Если сеть раскрывает только торговую площадь, она умножена на 1.38 -- отношение общей площади к "
           "торговой у \"'Магнита у дома'' (482 и 348~м$^2$ по отчетности \"'Магнита''), которое мы переносим на "
           "другие сети.")

# ---------- 3. demand map: residents R and workers 0.3 W ----------
b = pd.read_parquet(D + "buildings_ttk.parquet")
cmap = LinearSegmentedColormap.from_list("b", BLUE_RAMP)
fig, axs = plt.subplots(1, 2, figsize=(FW, FW * 0.56), gridspec_kw={"wspace": 0.02})
norm = LogNorm(10, 5000)
for ax, (col, w, name, L_) in zip(axs, [("R", 1.0, "жители", "1"), ("W", 0.3, "взвешенный спрос работников", "2")]):
    base_map(ax, T, segs, lw=0.1, gcol="#e3e3e3")
    v = b[col].values * w
    k = v > 0
    o = np.argsort(v[k])
    sc = ax.scatter(b.x.values[k][o], b.y.values[k][o], c=v[k][o], s=np.clip(v[k][o] / 90, 0.5, 18), cmap=cmap,
                    norm=norm, linewidths=0, zorder=3)
    panel(ax, L_, name)
cb = fig.colorbar(sc, ax=axs, orientation="horizontal", fraction=0.05, pad=0.03, aspect=50, ticks=[10, 30, 100, 300, 1000, 3000])
cb.ax.set_xticklabels([num(t) for t in [10, 30, 100, 300, 1000, 3000]])
cb.set_label("единиц спроса в здании: житель = 1, работник = 0.3 (логарифмическая шкала)")
cb.outline.set_visible(False)
save(fig, "s1_demand_map.png")

# ---------- 4. appendix: demand by district ----------
dd = pd.read_csv(D + "demand_by_district.csv").sort_values("D", ascending=False)
t = pd.DataFrame({"Район": dd.district.map(short), "Зданий": dd.n_bld.map(num), H("Жители", "$R$"): dd.R.map(num),
                  H("Работники", "$W$"): dd.W.map(num), H("Спрос", "$D$"): dd.D.map(num), H("Доля", "$D$, \\%"): (dd.share_D * 100).map(lambda v: num(v, 1))})
t.loc[len(t)] = [r"\textit{Итого}", num(dd.n_bld.sum()), num(dd.R.sum()), num(dd.W.sum()), num(dd.D.sum()), "100.0"]
table("a1_demand_district.tex", t, "Спрос по районам внутри ТТК", "tab:a:district", "l" + XC * 5,
      "расчеты авторов по данным Росстата (численность населения по муниципальным образованиям на 01.01.2025), "
      "ГИС ЖКХ и OpenStreetMap", app=True,
      note="Учтены только части районов внутри ТТК. Спрос $D = R + 0.3W$.")

# ---------- 5. appendix: data completeness (same shares as the old 12_figures.py, clean labels) ----------
import importlib.util
spec = importlib.util.spec_from_file_location("old_figs", "12_figures.py"); old = importlib.util.module_from_spec(spec)
sys.path.insert(0, "."); spec.loader.exec_module(old)
bo, po, so_, do_, to_ = old.load()
r = bo[bo["is_res"] == 1]
h = pd.read_parquet("data/houses_matched.parquet")
hz = h[h["oktmo"].isin(set(bo["oktmo"].dropna().astype(str))) & (h["house_type"] == "Многоквартирный")]
gq = pd.read_parquet("data/gisgkh_unmatched_geocoded.parquet")
NL = chr(10)
rows = [("Многоквартирные дома ГИС ЖКХ," + NL + "найденные в OpenStreetMap по адресу", hz["osm_key"].notna().mean()),
        ("то же вместе с геокодированием" + NL + "остальных домов через 2ГИС",
         (hz["osm_key"].notna().sum() + (gq["lon"].notna() & (gq["house_type"] == "Многоквартирный")).sum()) / len(hz)),
        ("Квартиры с точным числом" + NL + "из ГИС ЖКХ", r.loc[r["flats_src"] == "gisgkh", "flats_est"].sum() / r["flats_est"].sum()),
        ("Жилые здания OpenStreetMap" + NL + "с известной этажностью", r["floors"].notna().mean()),
        ("Офисные здания с этажностью" + NL + "из OpenStreetMap", 1 - bo.loc[bo.is_office == 1, "office_floors_imputed"].mean()),
        ("Нежилые здания," + NL + "найденные в 2ГИС", bo.loc[bo.dgis_queried == 1, "dgis_id"].notna().mean()),
        ("Магазины, привязанные" + NL + "к зданию (до 30 м)", so_["osm_key"].notna().mean())]
fig, ax = plt.subplots(figsize=(FW, 4.6))
y = np.arange(len(rows))[::-1]
ax.barh(y, [v for _, v in rows], height=0.6, color="#2370cd")
for yi, (_, v) in zip(y, rows):
    ax.text(v + 0.01, yi, num(v * 100, 1) + "%", va="center", fontsize=9.5)
ax.set_yticks(y); ax.set_yticklabels([l for l, _ in rows]); ax.set_xlim(0, 1.12)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v * 100))}%")); ax.set_xlabel("доля, %")
clean(ax, "x"); ax.tick_params(axis="y", length=0)
save(fig, "a1_coverage.png", app=True)

so = pd.read_csv("data/final/stores_vs_osm.csv").sort_values("наша выгрузка")
fig, ax = plt.subplots(figsize=(FW, 4.4))
y = np.arange(len(so))
ax.barh(y + 0.2, so["наша выгрузка"], height=0.38, color="#2370cd", label="2ГИС")
ax.barh(y - 0.2, so["OSM внутри ТТК"], height=0.38, color="#f9a06b", label="OpenStreetMap")
ax.set_yticks(y); ax.set_yticklabels([noyo(v) for v in so["сеть"]]); ax.set_xlabel("магазинов внутри ТТК")
clean(ax, "x"); ax.tick_params(axis="y", length=0); ax.legend(frameon=False, loc="lower right")
save(fig, "a1_stores_vs_osm.png", app=True)
print("  OSM without a 2GIS pair:", int(so["OSM без нашей пары"].sum()))
