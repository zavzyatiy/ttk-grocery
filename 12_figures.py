"""Визуальная аналитика итоговых данных -> data/final/figures/*.png.
Палитра: проверенная эталонная (dataviz): последовательная синяя для величин, категориальные слоты по порядку."""
import json

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from shapely.geometry import Polygon, shape

from config import DATA, HERE

FIG = DATA / "final" / "figures"
DIAG = FIG / "diagnostics"          # качество данных, а не результаты
DIAG.mkdir(parents=True, exist_ok=True)
UTM = 32637
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ_ORANGE = ["#fde3d6", "#f9c0a5", "#f39b74", "#eb6834", "#c9501f", "#9e3c15", "#6f2a0e"]
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": GRID, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False})


def load():
    b = gpd.read_file(DATA / "final" / "buildings_final.gpkg", layer="buildings")
    p = gpd.read_file(DATA / "final" / "buildings_final.gpkg", layer="residential_points")
    s = gpd.read_file(DATA / "final" / "stores_final.gpkg", layer="stores")
    for df in (b, p, s):
        for c in df.columns:
            if c != "geometry" and df[c].dtype == object:
                try:
                    df[c] = pd.to_numeric(df[c])
                except (ValueError, TypeError):
                    pass
    d = gpd.read_file(DATA / "districts.gpkg")
    ttk = shape(json.load(open(HERE / "ttk.geojson", encoding="utf-8"))["features"][0]["geometry"])
    return b, p, s, d, gpd.GeoSeries([ttk], crs=4326)


def hexgrid(bounds, r=400):
    """Шестиугольники с радиусом r м (площадь ~0,42 км² при r=400)."""
    x0, y0, x1, y1 = bounds
    w, h = np.sqrt(3) * r, 1.5 * r
    cells, row, y = [], 0, y0
    while y < y1 + h:
        x = x0 + (w / 2 if row % 2 else 0)
        while x < x1 + w:
            cells.append(Polygon([(x + r * np.cos(a), y + r * np.sin(a))
                                  for a in np.radians(np.arange(30, 390, 60))]))
            x += w
        y += h
        row += 1
    return gpd.GeoDataFrame(geometry=cells, crs=UTM)


def to_hex(points, cols, grid):
    j = gpd.sjoin(points, grid, predicate="within", how="inner")
    agg = j.groupby("index_right")[cols].sum()
    g = grid.copy()
    for c in cols:
        g[c] = agg[c].reindex(g.index).fillna(0)
    return g


def save(fig, name, folder=None):
    out = (folder or FIG) / name
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("->", out)


def fig_coverage(b, s):
    r = b[b["is_res"] == 1]
    flats_gkh = r.loc[r["flats_src"] == "gisgkh", "flats_est"].sum()
    h = pd.read_parquet(DATA / "houses_matched.parquet")
    zone_okt = set(b["oktmo"].dropna().astype(str))
    hz = h[h["oktmo"].isin(zone_okt) & (h["house_type"] == "Многоквартирный")]
    g = pd.read_parquet(DATA / "gisgkh_unmatched_geocoded.parquet")
    rows = [
        ("Многоквартирные дома ГИС ЖКХ → здание OSM (по адресу)", hz["osm_key"].notna().mean()),
        ("… плюс геокодинг 2ГИС для остальных",
         (hz["osm_key"].notna().sum()
          + (g["lon"].notna() & (g["house_type"] == "Многоквартирный")).sum()) / len(hz)),
        ("Квартиры: точное число из реестра ГИС ЖКХ", flats_gkh / r["flats_est"].sum()),
        ("Жилые здания OSM с этажностью", r["floors"].notna().mean()),
        ("Офисы: этажность из OSM (не подставлена)", 1 - b.loc[b.is_office == 1, "office_floors_imputed"].mean()),
        ("Нежилые здания-кандидаты: найдены в 2ГИС", b.loc[b.dgis_queried == 1, "dgis_id"].notna().mean()),
        ("Продуктовые магазины привязаны к зданию (≤30 м)", s["osm_key"].notna().mean()),
    ]
    lab, val = zip(*rows)
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    y = np.arange(len(lab))[::-1]
    ax.barh(y, val, height=0.56, color=BLUE)
    for yi, v in zip(y, val):
        ax.text(v + 0.01, yi, f"{v:.1%}", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, lab)
    ax.set_xlim(0, 1.1)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Покрытие данных: какая доля найдена и сопоставлена")
    save(fig, "d1_coverage.png", DIAG)


def map_panel(ax, g, col, cmap, d, ttk, s, title, unit):
    vmax = np.nanpercentile(g.loc[g[col] > 0, col], 98)
    g[g[col] > 0].plot(ax=ax, column=col, cmap=cmap, vmin=0, vmax=vmax, linewidth=0, legend=True,
                       legend_kwds={"shrink": 0.55, "label": unit})
    d.boundary.plot(ax=ax, color="#b9b8b2", linewidth=0.4)
    ttk.boundary.plot(ax=ax, color=INK, linewidth=1.4)
    s.plot(ax=ax, color=ORANGE if cmap.name == "blue" else BLUE, markersize=5, edgecolor=SURFACE, linewidth=0.4)
    ax.set_axis_off()
    ax.set_title(title)


def fig_maps(b, p, s, d, ttk):
    bm, pm, sm, dm, tm = b.to_crs(UTM), p.to_crs(UTM), s.to_crs(UTM), d.to_crs(UTM), ttk.to_crs(UTM)
    cols = ["pop_est", "pop_est_mobile", "workers_est", "demand_main_work", "dgis_orgs"]
    pts = gpd.GeoDataFrame(bm[cols].fillna(0), geometry=bm.representative_point(), crs=UTM)
    pp = gpd.GeoDataFrame(pm[[c for c in cols if c in pm]].fillna(0), geometry=pm.geometry, crs=UTM)
    allp = pd.concat([pts, pp], ignore_index=True).fillna(0)
    grid = hexgrid(dm.total_bounds)
    grid = grid[grid.intersects(dm.union_all())]
    g = to_hex(allp, cols, grid)
    area_km2 = g.area.iloc[0] / 1e6
    for c in cols:
        g[c + "_km2"] = g[c] / area_km2
    blue = LinearSegmentedColormap.from_list("blue", SEQ_BLUE)
    orange = LinearSegmentedColormap.from_list("orange", SEQ_ORANGE)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    fig.subplots_adjust(bottom=0.07, top=0.93, wspace=0.05)
    map_panel(axes[0], g, "pop_est_km2", blue, dm, tm, sm, "Жители (основной вариант), чел./км²", "чел./км²")
    map_panel(axes[1], g, "workers_est_km2", orange, dm, tm, sm, "Офисные работники (основная оценка), чел./км²",
              "чел./км²")
    fig.text(0.01, 0.02, "Шестиугольники ≈0,42 км². Чёрная линия — ТТК, серые — границы районов, точки — "
             "продуктовые магазины. Шкала обрезана на 98-м перцентиле.", color=INK2, fontsize=9)
    save(fig, "01_density_residents_workers.png")

    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    fig.subplots_adjust(bottom=0.07, top=0.93)
    g["share_work"] = np.where(g["demand_main_work"] > 0,
                               0.3 * g["workers_est"] / g["demand_main_work"], np.nan)
    div = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])
    g[g["demand_main_work"] > 50].plot(ax=ax, column="share_work", cmap=div, vmin=0, vmax=1, linewidth=0,
                                       legend=True, legend_kwds={"shrink": 0.55, "label": "доля работников в спросе"})
    dm.boundary.plot(ax=ax, color="#b9b8b2", linewidth=0.4)
    tm.boundary.plot(ax=ax, color=INK, linewidth=1.4)
    sm.plot(ax=ax, color=INK, markersize=1.2, alpha=0.55, linewidth=0)
    ax.set_axis_off()
    ax.set_title("Кто формирует спрос: жители (синий) или работники (красный)")
    fig.text(0.01, 0.02, "Спрос = жители + 0,3 × работники; показана доля 0,3 × работники. "
             "Ячейки с совокупным спросом < 50 скрыты.", color=INK2, fontsize=9)
    save(fig, "02_demand_composition.png")
    return g


def fig_shared_demand(s, d, ttk):
    """Распределённый спрос магазинов ТТК: каждый дом делит спрос между магазинами в 1 км (вес 1/d²),
    поэтому магазин в окружении конкурентов (в т.ч. за кольцом) получает меньше."""
    sm, dm, tm = s.to_crs(UTM), d.to_crs(UTM), ttk.to_crs(UTM)
    inside = sm["in_ttk"].astype(str).str.lower().isin(["true", "1"])
    blue = LinearSegmentedColormap.from_list("blue", SEQ_BLUE[1:])
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))
    fig.subplots_adjust(bottom=0.08, top=0.92, wspace=0.08)
    x0, y0, x1, y1 = tm.buffer(1500).total_bounds
    for ax, col, title in ((axes[0], "demand_main_shared", "Жители"),
                           (axes[1], "demand_main_work_shared", "Жители + 0,3 × работники")):
        dm.boundary.plot(ax=ax, color="#d4d3cd", linewidth=0.5)
        tm.boundary.plot(ax=ax, color=INK, linewidth=1.4)
        sm[~inside].plot(ax=ax, color="#b9b8b2", markersize=7, linewidth=0)
        v = sm.loc[inside, col] / 1e3
        sm[inside].assign(v=v).sort_values("v").plot(
            ax=ax, column="v", cmap=blue, vmin=0, vmax=np.nanpercentile(v, 97), markersize=26,
            edgecolor=SURFACE, linewidth=0.5, legend=True,
            legend_kwds={"shrink": 0.6, "label": "тыс. на магазин"})
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_axis_off()
        ax.set_title(f"Спрос на магазин с учётом конкурентов: {title.lower()}")
    fig.text(0.01, 0.02, "Цвет — сколько спроса достаётся магазину: каждый дом делит свой спрос между всеми магазинами "
             "в радиусе 1 км (ближний получает больше, вес 1/расстояние²).\nСерые точки — магазины за ТТК: они "
             "не анализируются, но забирают спрос как конкуренты.", color=INK2, fontsize=9)
    save(fig, "03_shared_demand.png")


def fig_prices(s, d, ttk):
    """Цены Циана на сетке: продажа (только вторичка, медиана руб./м²) и долгосрочная аренда (руб./м² в месяц)."""
    o = pd.read_parquet(DATA / "cian_offers_clean.parquet")
    o = gpd.GeoDataFrame(o, geometry=gpd.points_from_xy(o["lng"], o["lat"]), crs=4326).to_crs(UTM)
    dm, tm, sm = d.to_crs(UTM), ttk.to_crs(UTM), s.to_crs(UTM)
    grid = hexgrid(dm.total_bounds)
    grid = grid[grid.intersects(dm.union_all())]
    j = gpd.sjoin(o[["deal", "price_m2", "is_new", "geometry"]], grid, predicate="within", how="inner")
    sec = j[(j["deal"] == "sale") & ~j["is_new"].fillna(False).astype(bool)]
    rent = j[j["deal"] == "rent"]
    g = grid.copy()
    for name, part, scale in (("sale", sec, 1e3), ("rent", rent, 1)):
        agg = part.groupby("index_right")["price_m2"].agg(["median", "size"])
        g[name] = (agg["median"] / scale).where(agg["size"] >= 5).reindex(g.index)   # >=5 объявлений в ячейке
    blue = LinearSegmentedColormap.from_list("blue", SEQ_BLUE)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    fig.subplots_adjust(bottom=0.08, top=0.93, wspace=0.05)
    for ax, col, title, unit in ((axes[0], "sale", "Продажа (вторичка), тыс. руб./м²", "тыс. руб./м²"),
                                 (axes[1], "rent", "Долгосрочная аренда, руб./м² в месяц", "руб./м² в месяц")):
        v = g[col]
        g[v.notna()].plot(ax=ax, column=col, cmap=blue, vmin=np.nanpercentile(v, 2), vmax=np.nanpercentile(v, 98),
                          linewidth=0, legend=True, legend_kwds={"shrink": 0.55, "label": unit})
        dm.boundary.plot(ax=ax, color="#b9b8b2", linewidth=0.4)
        tm.boundary.plot(ax=ax, color=INK, linewidth=1.4)
        ax.set_axis_off()
        ax.set_title(title)
    n_sec, n_rent = f"{len(sec):,}".replace(",", " "), f"{len(rent):,}".replace(",", " ")
    fig.text(0.01, 0.02, f"Медиана объявлений Циана (ноябрь 2026) в ячейке ≈0,42 км², показаны ячейки с ≥5 объявлениями. "
             f"Продажа: {n_sec} объявлений вторички, аренда: {n_rent}.", color=INK2, fontsize=9)
    save(fig, "04_prices.png")


def fig_chain_price(st):
    """Позиционирование сетей: цена жилья (вторичка) в 500 м вокруг магазинов каждой сети внутри ТТК."""
    s = st.copy()
    s["Сеть"] = s["Сеть"].astype(str)
    s["p"] = pd.to_numeric(s["cian_sale2_m2_med_500m"], errors="coerce") / 1e3
    s = s[s["p"].notna()]
    order = s.groupby("Сеть")["p"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(9, 5.2))
    rng = np.random.default_rng(0)
    for i, ch in enumerate(order):
        v = s.loc[s["Сеть"] == ch, "p"]
        ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=10, color=BLUE, alpha=0.55, linewidth=0)
        ax.plot([v.median()] * 2, [i - 0.3, i + 0.3], color=INK, lw=2)
        ax.text(v.median(), i + 0.36, f"{v.median():.0f}", ha="center", color=INK, fontsize=8)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("медианная цена вторички в 500 м от магазина, тыс. руб./м²; чёрная черта — медиана по сети")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Где стоят сети: цена жилья вокруг магазинов внутри ТТК")
    save(fig, "05_chain_price.png")


def fig_demand_slices(b, s):
    t = b["in_ttk"] == 1
    slices = [("Жители, основной", "demand_main"), ("Жители, моб. поправка", "demand_mobile"),
              ("Жители + работники", "demand_main_work"), ("Моб. поправка + работники", "demand_mobile_work")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    vals = [b.loc[t, c].sum() / 1e6 for _, c in slices]
    x = np.arange(len(slices))
    ax.bar(x, vals, width=0.55, color=BLUE)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", color=INK, fontsize=9)
    ax.set_xticks(x, [lbl.replace(", ", ",\n").replace(" + ", "\n+ ") for lbl, _ in slices], fontsize=8.5)
    ax.set_ylabel("млн «эквивалентных жителей»")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Четыре разреза спроса внутри ТТК")
    ax = axes[1]
    a, c = s["demand_main_500m"] / 1e3, s["demand_main_work_500m"] / 1e3
    ax.scatter(a, c, s=12, color=BLUE, alpha=0.75, edgecolor=SURFACE, linewidth=0.4)
    m = max(a.max(), c.max())
    ax.plot([0, m], [0, m], color=INK2, lw=1, ls="--")
    ax.text(m * 0.62, m * 0.55, "без вклада работников", color=INK2, fontsize=8.5, rotation=33)
    ax.set_xlabel("жители в 500 м, тыс.")
    ax.set_ylabel("жители + 0,3 × работники в 500 м, тыс.")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    rho = a.rank().corr(c.rank())
    ax.set_title(f"Спрос вокруг магазина: с работниками и без (ранговая корр. {rho:.2f})")
    save(fig, "d2_demand_slices.png", DIAG)


def fig_chains(s):
    s = s.copy()
    s["Сеть"] = s["Сеть"].astype(str)
    order = s.groupby("Сеть")["demand_main_work_500m"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(9, 5.2))
    rng = np.random.default_rng(0)
    for i, ch in enumerate(order):
        v = s.loc[s["Сеть"] == ch, "demand_main_work_500m"] / 1e3
        ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=10, color=BLUE, alpha=0.55, linewidth=0)
        ax.plot([v.median()] * 2, [i - 0.3, i + 0.3], color=INK, lw=2)
        ax.text(v.max() + 0.6, i, f"n={len(v)}", va="center", color=INK2, fontsize=8)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("спрос в 500 м, тыс. (жители + 0,3 × работники); чёрная черта — медиана")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Спрос вокруг магазинов внутри ТТК по сетям")
    save(fig, "d3_chain_catchments.png", DIAG)


def fig_k():
    k = pd.read_csv(DATA / "final" / "district_summary.csv").sort_values("k")
    touch = k["touches_ttk"].astype(str).str.lower().isin(["true", "1"])
    fig, ax = plt.subplots(figsize=(8.5, 10))
    y = np.arange(len(k))
    ax.barh(y, k["k"], height=0.7, color=np.where(touch, BLUE, "#9ec5f4"))
    ax.set_yticks(y, k["district"].str.replace("район ", "").str.replace(" район", ""), fontsize=7.5)
    ax.axvline(k["k"].median(), color=INK2, lw=1, ls="--")
    ax.text(k["k"].median() + 0.03, -1.2, f"медиана {k['k'].median():.2f}", color=INK2, fontsize=8)
    ax.set_xlabel("жителей на квартиру = численность Росстата / квартиры района")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="район пересекает ТТК"), Patch(color="#9ec5f4", label="зона +5 км")],
              loc="lower right", frameon=False)
    ax.set_title("Калибровка по районам: жителей на квартиру")
    save(fig, "d4_district_k.png", DIAG)


def fig_stores_vs_osm():
    r = pd.read_csv(DATA / "final" / "stores_vs_osm.csv").sort_values("наша выгрузка")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    y = np.arange(len(r))
    ax.barh(y + 0.19, r["наша выгрузка"], height=0.36, color=BLUE, label="наша выгрузка (2ГИС)")
    ax.barh(y - 0.19, r["OSM внутри ТТК"], height=0.36, color=ORANGE, label="OSM внутри ТТК")
    for yi, n in zip(y, r["OSM без нашей пары"]):
        if n:
            ax.text(max(r["наша выгрузка"].max(), 0) * 0.0 + r["наша выгрузка"].iloc[list(y).index(yi)] + 2,
                    yi + 0.19, f"OSM без пары: {n}", va="center", color=INK2, fontsize=8)
    ax.set_yticks(y, r["сеть"])
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Полнота магазинов: наша выгрузка против OSM")
    fig.text(0.01, -0.02, "Из 21 точки OSM без пары в 2ГИС нашлись 4: 2 реальных пропуска, 2 — «Магнит Аптека». "
             "Остальные, вероятно, закрыты.", color=INK2, fontsize=9)
    save(fig, "d5_stores_vs_osm.png", DIAG)


def main():
    b, p, s, d, ttk = load()
    st = s[s["in_ttk"].astype(str).str.lower().isin(["true", "1"])]      # объекты анализа — магазины в ТТК
    fig_coverage(b, st)
    fig_maps(b, p, s, d, ttk)
    fig_shared_demand(s, d, ttk)
    fig_prices(s, d, ttk)
    fig_demand_slices(b, st)
    fig_chains(st)
    fig_chain_price(st)
    fig_k()
    fig_stores_vs_osm()


if __name__ == "__main__":
    main()
