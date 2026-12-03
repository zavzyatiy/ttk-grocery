"""Итоговая консолидация: здания + жители + офисы + магазины в одном наборе.
Вход: data/buildings.gpkg (06), data/houses_matched.parquet (05), data/gisgkh_unmatched_geocoded.parquet (09),
      data/dgis_buildings.jsonl (04), Росстат 1.01.2025 по МО, retail_moscow_ttk_final.xlsx (через data/stores.gpkg).
Шаги:
 1) 2ГИС к зданиям: назначение, флаг квартир, число организаций.
 2) Дома ГИС ЖКХ, найденные геокодингом: в своё здание OSM (если точка внутри полигона) или отдельной точкой.
 3) Жилое здание = есть дом ГИС ЖКХ | жилой тег OSM | жилое назначение 2ГИС. Апартаменты — флаг (2ГИС).
 4) Квартиры: из ГИС ЖКХ, иначе площадь этажей x квартир/м² (медиана МКД района, см. 06).
 5) Жители: дазиметрически, итог района Росстата 1.01.2025 пропорционально квартирам; варианты:
    pop_est (основной), pop_est_strict (без жилых только по тегу/назначению и без апартаментов),
    pop_est_mobile (поправка Бабкина 2020: районы у ТТК x 1,69/1,71, спальные x 9,51/10,52).
 6) Офисы: назначение 2ГИС из OFFICE (или тег OSM office, если 2ГИС не спрашивали) -> площадь этажей /
    M2_PER_WORKER = оценка работников (допущение, см. README); плюс число организаций 2ГИС.
 7) Магазины: охват 500 м и 1 км — жители (3 варианта), работники, организации, конкуренты.
Выход: data/final/ (buildings_final.gpkg: слои buildings и residential_points; stores_final.gpkg/.csv;
       district_summary.csv)."""
import importlib.util
import json

import geopandas as gpd
import numpy as np
import pandas as pd

from config import DATA

UTM = 32637
FINAL = DATA / "final"
OFFICE = {"Административное здание", "Бизнес-центр", "Государственное учреждение", "Научное учреждение",
          "Многофункциональный комплекс"}
RES_PURPOSE = {"Жилой дом", "Малоэтажный жилой дом", "Общежитие", "Таунхаус", "Коттедж", "Частный дом",
               "Апартаменты"}
OSM_RES = {"apartments", "residential", "house", "dormitory", "detached", "terrace", "semidetached_house"}
M2_PER_WORKER_UPPER = 14.0    # верхняя граница: м² площади этажей (брутто) на работника при 100% заполнении
NET_TO_GROSS = 0.8            # доля полезной площади в площади этажей
OCCUPANCY = 0.9               # заполненность (минус вакантные площади)
PRESENCE = 0.8                # доля работников на месте в будний день (удалёнка, отпуска, больничные)
M2_NET_PER_WORKPLACE = 12.0   # м² полезной площади на рабочее место
# основная оценка: gfa * 0.8 * 0.9 * 0.8 / 12 = gfa / 20.8
GFA_PER_WORKER = M2_NET_PER_WORKPLACE / (NET_TO_GROSS * OCCUPANCY * PRESENCE)
LAMBDA_WORK = 0.3             # вес работника в спросе относительно жителя (доля продуктовых покупок у работы)
RADII = (500, 1000)
SHARE_RADIUS = 1000           # м: дом делит спрос между магазинами в этом радиусе
CIAN_MIN_OFFERS = 3           # объявлений Циана в доме, чтобы брать из них площадь квартир
D_MIN = 50                    # м: нижняя граница расстояния в весе 1/d^2 (дом-магазин в одном здании)

_spec = importlib.util.spec_from_file_location("pop07", DATA.parent / "07_population.py")
pop07 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pop07)                  # rosstat_moscow(), MOBILE_CENTER, MOBILE_SLEEPING


def load():
    b = gpd.read_file(DATA / "buildings.gpkg", layer="buildings")
    for c in ["gkh_flats", "gkh_n_houses", "gkh_total_area", "gkh_living_area", "flats_per_m2", "floors",
              "footprint_m2", "gfa_m2"]:
        b[c] = pd.to_numeric(b[c], errors="coerce")
    b["in_ttk"] = b["in_ttk"].astype(str).str.lower().isin(["true", "1"])
    b["district_touches_ttk"] = b["district_touches_ttk"].astype(str).str.lower().isin(["true", "1"])

    dg = pd.read_json(DATA / "dgis_buildings.jsonl", lines=True).drop_duplicates("osm_key", keep="last")
    dg = dg.rename(columns={"gis_id": "dgis_id", "gis_name": "dgis_name", "purpose": "dgis_purpose",
                            "has_flats": "dgis_has_flats", "branches": "dgis_orgs"})
    dg["dgis_id"] = dg["dgis_id"].astype("string")
    b = b.merge(dg[["osm_key", "dgis_id", "dgis_name", "dgis_purpose", "dgis_has_flats", "dgis_orgs"]],
                on="osm_key", how="left")
    b["dgis_queried"] = b["osm_key"].isin(dg["osm_key"])

    # Циан (14_cian_integrate.py), если уже собран: этажность заполняет пропуски OSM, цены, интенсивность аренды
    b["floors_src"] = np.where(b["floors"].notna(), "osm", "")
    cb = DATA / "cian_buildings.parquet"
    if cb.exists():
        c = pd.read_parquet(cb).drop(columns=["district"], errors="ignore")
        b = b.merge(c, on="osm_key", how="left")
        fill = b["floors"].isna() & b["cian_floors"].notna()
        b.loc[fill, "floors"] = b.loc[fill, "cian_floors"]
        b.loc[fill, "floors_src"] = "cian"
        b["gfa_m2"] = (b["footprint_m2"] * b["floors"]).round()
        print(f"Циан: объявлений привязано к {int(b.cian_n_offers.notna().sum())} зданиям; этажность из Циана "
              f"подставлена у {int(fill.sum())}")
    return b


def add_geocoded(b):
    g = pd.read_parquet(DATA / "gisgkh_unmatched_geocoded.parquet")
    g["n_Жилое"] = pd.to_numeric(g["n_Жилое"], errors="coerce").replace(0, np.nan)
    inb = g[g["osm_key"].notna()].groupby("osm_key").agg(add_flats=("n_Жилое", "sum"),
                                                         add_houses=("house_guid", "size"),
                                                         add_guid=("house_guid", "first"))
    b = b.merge(inb, left_on="osm_key", right_index=True, how="left")
    b["gkh_flats"] = b["gkh_flats"].fillna(0) + b["add_flats"].fillna(0)
    b.loc[b["gkh_flats"] == 0, "gkh_flats"] = np.nan
    b["gkh_n_houses"] = b["gkh_n_houses"].fillna(0) + b["add_houses"].fillna(0)
    b["gkh_house_guid"] = b["gkh_house_guid"].fillna(b["add_guid"])
    b = b.drop(columns=["add_flats", "add_houses", "add_guid"])

    pts = g[g["osm_key"].isna() & g["lon"].notna()].copy()
    pts = gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts["lon"], pts["lat"]), crs=4326)
    return b, pts


def classify_and_flats(b):
    by_gkh = b["gkh_house_guid"].notna()
    by_osm = b["building"].isin(OSM_RES)
    by_dgis = b["dgis_purpose"].isin(RES_PURPOSE)
    b["is_res"] = by_gkh | by_osm | by_dgis
    b["res_source"] = np.select([b["gkh_flats"].notna(), by_gkh, by_osm, by_dgis],
                                ["gisgkh_flats", "gisgkh_no_flats", "osm_tag", "dgis_purpose"], default="")
    b["is_apartments"] = b["dgis_purpose"].eq("Апартаменты")
    floors_med = b[b["is_res"]].groupby("district")["floors"].median()
    floors_fill = b["floors"].fillna(b["district"].map(floors_med))
    b["flats_est"] = np.where(b["gkh_flats"].notna(), b["gkh_flats"],
                              np.where(b["is_res"], (b["footprint_m2"] * floors_fill * b["flats_per_m2"]).round(),
                                       np.nan))
    b["flats_src"] = np.select([b["gkh_flats"].notna(), b["is_res"] & b["floors"].notna(), b["is_res"]],
                               ["gisgkh", "area_osm_floors", "area_district_floors"], default="")
    # Циан: в жилых домах без квартир из ГИС ЖКХ, где >= MIN_OFFERS объявлений, число квартир по реальной площади
    # квартир дома: eta_район x площадь_этажей / медианная площадь объявлений (eta откалибрована в 14_cian_integrate)
    if "cian_flat_area_med" in b:
        ok = (b["is_res"] & b["gkh_flats"].isna() & (b["cian_n_offers"] >= CIAN_MIN_OFFERS)
              & b["cian_eta"].notna() & b["cian_flat_area_med"].gt(0))
        est = (b["cian_eta"] * b["footprint_m2"] * floors_fill / b["cian_flat_area_med"]).round()
        b.loc[ok, "flats_est"] = est[ok]
        b.loc[ok, "flats_src"] = "area_cian_flat_size"
        print(f"Циан: квартиры по площади квартир из объявлений пересчитаны у {int(ok.sum())} домов без ГИС ЖКХ")
    return b


def population(b, pts):
    rs = pop07.rosstat_moscow().set_index("oktmo")
    h = pd.read_parquet(DATA / "houses_matched.parquet")
    okt = h.dropna(subset=["district_by_oktmo"]).drop_duplicates("oktmo").set_index("district_by_oktmo")["oktmo"]
    b["oktmo"] = b["district"].map(okt)
    pts["district"] = pts["district_by_oktmo"]
    pts["oktmo"] = pts["oktmo"].astype(str)
    pts["flats_est"] = pts["n_Жилое"]
    strict_b = b["is_res"] & ~b["res_source"].isin(["osm_tag", "dgis_purpose"]) & ~b["is_apartments"]

    flats = b[b["is_res"]].groupby("oktmo")["flats_est"].sum().add(pts.groupby("oktmo")["flats_est"].sum(),
                                                                    fill_value=0)
    flats_s = b[strict_b].groupby("oktmo")["flats_est"].sum().add(pts.groupby("oktmo")["flats_est"].sum(),
                                                                   fill_value=0)
    cal = rs.join(pd.DataFrame({"flats": flats, "flats_strict": flats_s}), how="inner")
    cal["district"] = pd.Series(okt.index, index=okt.values).reindex(cal.index)
    cal["k"] = cal["pop_2025"] / cal["flats"]
    cal["k_strict"] = cal["pop_2025"] / cal["flats_strict"]

    for df, strict in ((b, strict_b), (pts, pd.Series(True, index=pts.index))):
        res = df["is_res"] if "is_res" in df else pd.Series(True, index=df.index)
        df["k"] = df["oktmo"].map(cal["k"])
        df["pop_est"] = np.where(res, df["flats_est"] * df["k"], 0).round(1)
        df["pop_est_strict"] = np.where(strict, df["flats_est"] * df["oktmo"].map(cal["k_strict"]), 0).round(1)
    touch = set(b.loc[b["district_touches_ttk"], "district"])
    for df in (b, pts):
        f = np.where(df["district"].isin(touch), pop07.MOBILE_CENTER, pop07.MOBILE_SLEEPING)
        df["pop_est_mobile"] = (df["pop_est"] * f).round(1)
    cal["pop_buildings"] = b.groupby("oktmo")["pop_est"].sum().add(pts.groupby("oktmo")["pop_est"].sum(),
                                                                   fill_value=0)
    return b, pts, cal


def offices(b):
    is_off = (b["dgis_purpose"].isin(OFFICE) | (~b["dgis_queried"] & b["building"].eq("office"))) & ~b["is_res"]
    floors_med = b[is_off].groupby("district")["floors"].median()
    floors_fill = b["floors"].fillna(b["district"].map(floors_med))
    gfa_raw = b["footprint_m2"] * floors_fill
    # высотки: этажность башни в OSM стоит на всём полигоне со стилобатом -> если размечены части здания,
    # берём меньшее из (пятно x этажи) и (сумма частей x их этажи); см. 02b_osm_parts.py
    parts = pd.read_parquet(DATA / "osm_parts_gfa.parquet").set_index("osm_key")
    pg = b["osm_key"].map(parts["parts_gfa_m2"].where(parts["parts_cover"] >= 0.5))
    gfa = np.where(pg.notna(), np.fmin(gfa_raw, pg), gfa_raw)
    b["is_office"] = is_off
    b["office_floors_imputed"] = is_off & b["floors"].isna()
    b["office_gfa_m2"] = np.where(is_off, np.round(gfa), 0)
    b["office_gfa_by_parts"] = is_off & pg.notna() & (pg < gfa_raw)
    b["workers_est"] = (b["office_gfa_m2"] / GFA_PER_WORKER).round()          # основная оценка
    b["workers_upper"] = (b["office_gfa_m2"] / M2_PER_WORKER_UPPER).round()   # верхняя граница
    b["office_src"] = np.select([is_off & b["dgis_purpose"].isin(OFFICE), is_off], ["dgis_purpose", "osm_tag"], "")
    return b


def demand(df):
    """Четыре разреза спроса: жители (основной / мобильная поправка) x (без работников / + LAMBDA x работники)."""
    w = df["workers_est"].fillna(0) if "workers_est" in df else 0
    df["demand_main"] = df["pop_est"]
    df["demand_mobile"] = df["pop_est_mobile"]
    df["demand_main_work"] = (df["pop_est"] + LAMBDA_WORK * w).round(1)
    df["demand_mobile_work"] = (df["pop_est_mobile"] + LAMBDA_WORK * w).round(1)
    return df


def stores(b, pts):
    """Все продуктовые магазины зоны (13_collect_zone_stores.py) — и как объекты анализа (флаг in_ttk), и как
    конкуренты. Охват «всё в радиусе» (как раньше) + распределённый спрос: каждый дом делит спрос между
    магазинами в радиусе SHARE_RADIUS с весом 1/max(d, D_MIN)^2."""
    s = gpd.read_file(DATA / "stores_zone.gpkg", layer="stores")
    s = s[s["is_grocery"].astype(str).str.lower().isin(["true", "1"])].reset_index(drop=True)
    s["in_ttk"] = s["in_ttk"].astype(str).str.lower().isin(["true", "1"])
    s["Группа"] = s["Сеть"].replace({"Азбука вкуса": "Азбука вкуса / daily", "Азбука daily": "Азбука вкуса / daily"})
    near = gpd.sjoin_nearest(s[["geometry"]].to_crs(UTM), b[["osm_key", "geometry"]].to_crs(UTM), how="left",
                             max_distance=30)
    s["osm_key"] = near[~near.index.duplicated()]["osm_key"]
    cols = ["pop_est", "pop_est_strict", "pop_est_mobile", "workers_est", "workers_upper", "dgis_orgs",
            "demand_main", "demand_mobile", "demand_main_work", "demand_mobile_work"]
    pb = gpd.GeoDataFrame(b[cols].copy(), geometry=b.to_crs(UTM).representative_point(), crs=UTM)
    pp = gpd.GeoDataFrame(pts[[c for c in cols if c in pts]].copy(), geometry=pts.to_crs(UTM).geometry, crs=UTM)
    allp = pd.concat([pb, pp], ignore_index=True).fillna(0)
    sm = s.to_crs(UTM)
    shared = ["demand_main", "demand_mobile", "demand_main_work", "demand_mobile_work"]
    buf = gpd.GeoDataFrame(geometry=sm.buffer(SHARE_RADIUS), crs=UTM, index=sm.index)
    j = gpd.sjoin(allp[shared + ["geometry"]], buf, predicate="within", how="inner")
    sx, sy = sm.geometry.x.to_numpy(), sm.geometry.y.to_numpy()
    d = np.hypot(j.geometry.x.to_numpy() - sx[j["index_right"]], j.geometry.y.to_numpy() - sy[j["index_right"]])
    j["w"] = 1.0 / np.maximum(d, D_MIN) ** 2
    j["share"] = j["w"] / j.groupby(level=0)["w"].transform("sum")
    for c in shared:
        s[f"{c}_shared"] = (j[c] * j["share"]).groupby(j["index_right"]).sum().reindex(s.index).fillna(0).round()
    for r in RADII:
        buf = gpd.GeoDataFrame(geometry=sm.buffer(r), crs=UTM, index=sm.index)
        j = gpd.sjoin(allp, buf, predicate="within", how="inner")
        agg = j.groupby("index_right")[cols].sum()
        for c in agg.columns:
            s[f"{c}_{r}m"] = agg[c].reindex(s.index).fillna(0).round()
        js = gpd.sjoin(sm[["Группа", "geometry"]], buf, predicate="within", how="inner")
        js = js[js.index != js["index_right"]]                         # не считать сам магазин
        s[f"competitors_{r}m"] = js.groupby("index_right").size().reindex(s.index).fillna(0).astype(int)
        same = js[js["Группа"] == s.loc[js["index_right"], "Группа"].values]
        s[f"same_group_{r}m"] = same.groupby("index_right").size().reindex(s.index).fillna(0).astype(int)
        outside = js[~s.loc[js.index, "in_ttk"].values]                 # конкуренты за кольцом
        s[f"competitors_outside_{r}m"] = outside.groupby("index_right").size().reindex(s.index).fillna(0).astype(int)
    ttk_line = gpd.read_file(DATA.parent / "ttk.geojson").to_crs(UTM).geometry.iloc[0].exterior
    s["dist_ttk_edge_m"] = sm.distance(ttk_line).round()
    cs = DATA / "cian_store_metrics.parquet"                   # цены и объявления Циана вокруг магазина
    if cs.exists():
        s["ID"] = s["ID"].astype(str)
        s = s.merge(pd.read_parquet(cs).drop_duplicates("ID"), on="ID", how="left")
    return s


def main():
    FINAL.mkdir(exist_ok=True)
    b = load()
    b, pts = add_geocoded(b)
    b = classify_and_flats(b)
    b, pts, cal = population(b, pts)
    b = offices(b)
    b, pts = demand(b), demand(pts)
    s = stores(b, pts)

    for df in (b, pts, s):
        for col in df.columns:
            if df[col].dtype == object and col != "geometry":
                df[col] = df[col].astype("string")
    b.to_file(FINAL / "buildings_final.gpkg", layer="buildings")
    pts.to_file(FINAL / "buildings_final.gpkg", layer="residential_points")
    s.to_file(FINAL / "stores_final.gpkg", layer="stores")
    s.drop(columns="geometry").to_csv(FINAL / "stores_final.csv", index=False, encoding="utf-8-sig")

    dist = b.groupby("district").agg(in_zone_buildings=("osm_key", "size"),
                                     res_buildings=("is_res", "sum"), flats=("flats_est", "sum"),
                                     pop_est=("pop_est", "sum"), pop_est_mobile=("pop_est_mobile", "sum"),
                                     office_buildings=("is_office", "sum"), office_gfa_m2=("office_gfa_m2", "sum"),
                                     workers_est=("workers_est", "sum"), dgis_orgs=("dgis_orgs", "sum"),
                                     touches_ttk=("district_touches_ttk", "first"))
    dist = dist.join(cal.set_index("district")[["pop_2025", "k", "k_strict"]])
    dist.to_csv(FINAL / "district_summary.csv", encoding="utf-8-sig")

    r = b[b["is_res"]]
    print(f"жилых зданий {len(r)} + точек {len(pts)}; источник жилого статуса: {r.res_source.value_counts().to_dict()}")
    print(f"апартаментов (2ГИС): {int(b.is_apartments.sum())}")
    tot = cal["pop_2025"].sum()
    print(f"население зоны {tot:,.0f}; распределено {b.pop_est.sum() + pts.pop_est.sum():,.0f}")
    t = b["in_ttk"]
    print(f"внутри ТТК: жителей {b.loc[t, 'pop_est'].sum():,.0f} (strict {b.loc[t, 'pop_est_strict'].sum():,.0f}, "
          f"mobile {b.loc[t, 'pop_est_mobile'].sum():,.0f}) + точки "
          f"{pts[pts.within(gpd.read_file(DATA.parent / 'ttk.geojson').geometry.iloc[0])].pop_est.sum():,.0f}")
    print(f"офисов {int(b.is_office.sum())} (внутри ТТК {int((b.is_office & t).sum())}); площадь по частям "
          f"уменьшена у {int(b.office_gfa_by_parts.sum())}, этажность подставлена у {int(b.office_floors_imputed.sum())}")
    print(f"работники: основная оценка (gfa/{GFA_PER_WORKER:.1f}) зона {b.workers_est.sum():,.0f}, "
          f"внутри ТТК {b.loc[t, 'workers_est'].sum():,.0f}; верхняя граница (gfa/14) внутри ТТК "
          f"{b.loc[t, 'workers_upper'].sum():,.0f}; организаций 2ГИС внутри ТТК {b.loc[t, 'dgis_orgs'].sum():,.0f}")
    st = s[s["in_ttk"]]
    print(f"магазинов в зоне {len(s)}, из них внутри ТТК {len(st)}")
    for c in ["demand_main", "demand_mobile", "demand_main_work", "demand_mobile_work"]:
        print(f"  {c}: внутри ТТК {b.loc[t, c].sum():,.0f}; магазины в ТТК: медиана в 500 м "
              f"{st[c + '_500m'].median():,.0f}, распределённый {st[c + '_shared'].median():,.0f}")
    print(f"магазины в ТТК: медиана жителей в 500 м {st.pop_est_500m.median():,.0f}, работников в 500 м "
          f"{st.workers_est_500m.median():,.0f}, конкурентов в 500 м {st.competitors_500m.median():.0f}, "
          f"в 1 км {st.competitors_1000m.median():.0f}")
    edge = st[st["dist_ttk_edge_m"] < 500] if "dist_ttk_edge_m" in st else st.iloc[:0]
    if len(edge):
        print(f"магазины ТТК у кольца (<500 м до границы): {len(edge)}; конкурентов в 1 км из-за кольца "
              f"в среднем {edge.competitors_outside_1000m.mean():.1f}")


if __name__ == "__main__":
    main()
