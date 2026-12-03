"""Данные Циана (data/cian/offers.jsonl от 08_cian_scrape.py) -> показатели по зданиям и вокруг магазинов.
Запускать ПОСЛЕ сбора Циана и ПЕРЕД 10_consolidate.py (тот подхватит результаты, если файлы есть).

Что даёт Циан:
 1) Этажность дома (floors) — заполняет пропуски OSM и проверяет её (доля совпадений печатается).
 2) Площадь квартир в доме — уточняет число квартир там, где их нет в ГИС ЖКХ: калибровка на домах, где квартиры
    известны: eta = квартиры_ГИС x медианная_площадь_объявлений / площадь_этажей (медиана по району), затем
    квартиры = eta x площадь_этажей / медианная_площадь_объявлений в доме (если объявлений >= MIN_OFFERS).
 3) Цена: продажа (руб./м²), долгосрочная аренда (руб./м² в месяц), посуточная (руб./сутки) — показатель дохода.
 4) Интенсивность аренды: объявлений аренды / посуточной на квартиру — признак, что жильё не основное.
Выход: data/cian_buildings.parquet (по osm_key), data/cian_store_metrics.parquet (по ID магазина),
       data/cian_offers_clean.parquet (очищенные объявления с osm_key)."""
import importlib.util
import re

import geopandas as gpd
import numpy as np
import pandas as pd

from config import DATA

_spec = importlib.util.spec_from_file_location("m05", DATA.parent / "05_match_houses.py")
m05 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m05)                  # norm_street, canon_house, osm_keys — та же нормализация адресов

UTM = 32637
ADDR_RADIUS = 200              # м: здание OSM с тем же адресом должно быть рядом с точкой объявления
DEALS_USED = ("sale", "rent")
MIN_OFFERS = 3                 # объявлений в доме, чтобы доверять медианной площади
RADII = (500, 1000)


def offers():
    o = pd.read_json(DATA / "cian" / "offers.jsonl", lines=True)
    o = o.drop_duplicates("id")
    o = o[o["deal"].isin(DEALS_USED)]                    # посуточную не берём (решение 2026-11-19: её почти нет)
    o = o[o["lat"].notna() & o["lng"].notna() & (o["currency"].fillna("rur").str.lower() == "rur")]
    o["total_area"] = pd.to_numeric(o["total_area"], errors="coerce")
    o = o[o["total_area"].between(8, 1000)]
    o["price_m2"] = o["price"] / o["total_area"]          # продажа: руб./м²; аренда: руб./м² в месяц
    keep = []
    for deal, g in o.groupby("deal"):                      # срезаем ошибки ввода: 1% хвосты внутри типа сделки
        lo, hi = g["price_m2"].quantile([0.01, 0.99])
        keep.append(g[g["price_m2"].between(lo, hi)])
    o = pd.concat(keep)
    return gpd.GeoDataFrame(o, geometry=gpd.points_from_xy(o["lng"], o["lat"]), crs=4326).to_crs(UTM)


CIAN_ADDR = re.compile(r"(?P<street>[^,]+),\s*(?:д\.\s*)?(?P<num>\d+[а-яa-z]?(?:/\d+[а-яa-z]?)?)\s*"
                       r"(?:(?:к|корп\.?)\s*(?P<korp>[\wа-я]+))?\s*(?:(?:с|стр\.?)\s*(?P<stroy>[\wа-я]+))?\s*$", re.I)


def cian_key(addr):
    """'Россия, Москва, улица Новый Арбат, 15' / 'Москва, Филипповский пер., д. 8 стр. 1' -> ключ как в 05."""
    a = str(addr)
    a = re.sub(r"^\s*Россия[,\s]+", "", a)
    a = re.sub(r"(город\s+Москва|Москва\s+город|г\.?\s*Москва|Москва)[,\s]*", "", a)
    a = re.sub(r"(р-н\s+\S+(\s+\S+)?\s{2,}|\d+-й квартал\s+)", "", a)          # 'р-н Арбат  ', '587-й квартал'
    a = re.sub(r",?\s*дом\s+", ", ", a)                                        # 'дом 4' -> ', 4'
    a = re.sub(r",\s*строение\s+", " с", a)
    a = re.sub(r",\s*корпус\s+", " к", a)
    a = re.sub(r"\s{2,}", " ", a).strip(" ,")
    if "," not in a:                                                           # 'Романов пер 5' -> 'Романов пер, 5'
        a = re.sub(r"\s+(\d+[а-яa-z]?(?:/\d+)?(?:\s*[кс]\S+)*)$", r", \1", a)
    m = CIAN_ADDR.search(a)
    if not m:
        return None
    st, hn = m05.norm_street(m["street"]), m05.canon_house(m["num"], m["korp"], m["stroy"])
    return f"{st}|{hn}" if st and hn else None


def to_buildings(o):
    """Привязка объявления к зданию: сначала по адресу (здание OSM с тем же адресом в ADDR_RADIUS м),
    иначе по точке (внутри полигона или ближайшее в 30 м). Точка объявления на Циане часто стоит на соседнем
    корпусе или во дворе (проверка на Арбате: «Новый Арбат, 15» — башня, точка — в соседнем «15 с1»)."""
    raw = gpd.read_file(DATA / "osm_buildings.gpkg", layer="buildings")
    b = raw[["osm_key", "district", "footprint_m2", "osm_levels", "geometry"]].to_crs(UTM)
    j = gpd.sjoin(o, b[["osm_key", "geometry"]], predicate="within", how="left")
    j = j[~j.index.duplicated()]
    miss = j["osm_key"].isna()                             # точка чуть мимо полигона -> ближайшее здание в 30 м
    if miss.any():
        nn = gpd.sjoin_nearest(o[miss], b[["osm_key", "geometry"]], how="left", max_distance=30)
        nn = nn[~nn.index.duplicated()]
        j.loc[miss, "osm_key"] = nn["osm_key"]
    o["osm_key_point"] = j["osm_key"]

    keyed = m05.osm_keys(raw.drop(columns="geometry").copy())[["osm_key", "key"]].dropna()
    cent = b.set_index("osm_key").geometry.centroid
    o["addr_key"] = o["address"].map(cian_key)
    by_addr = []
    for idx, k, p in zip(o.index, o["addr_key"], o.geometry):
        cands = keyed.loc[keyed["key"] == k, "osm_key"] if k else []
        best = None
        if len(cands):
            d = cent.reindex(cands).distance(p)
            if d.min() <= ADDR_RADIUS:
                best = d.idxmin()
        by_addr.append(best)
    o["osm_key_addr"] = by_addr
    o["osm_key"] = o["osm_key_addr"].fillna(o["osm_key_point"])
    o["bind"] = np.select([o["osm_key_addr"].notna(), o["osm_key_point"].notna()], ["address", "point"], "none")
    diff = o["osm_key_addr"].notna() & o["osm_key_point"].notna() & (o["osm_key_addr"] != o["osm_key_point"])
    print(f"привязка: по адресу {(o.bind == 'address').mean():.1%}, по точке {(o.bind == 'point').mean():.1%}; "
          f"адрес поправил точку у {int(diff.sum())} объявлений")
    return o, b


def building_metrics(o, b):
    g = o[o["osm_key"].notna()].groupby("osm_key")
    m = pd.DataFrame({
        "cian_n_sale": g.apply(lambda x: (x.deal == "sale").sum()),
        "cian_n_rent": g.apply(lambda x: (x.deal == "rent").sum()),
        "cian_sale_m2_med": g.apply(lambda x: x.loc[x.deal == "sale", "price_m2"].median()),
        "cian_sale2_m2_med": g.apply(lambda x: x.loc[(x.deal == "sale") & ~x.is_new.fillna(False).astype(bool),
                                                      "price_m2"].median()),          # только вторичка
        "cian_rent_m2_med": g.apply(lambda x: x.loc[x.deal == "rent", "price_m2"].median()),
        "cian_flat_area_med": g["total_area"].median(),
        "cian_n_offers": g.size(),
        "cian_floors": g["floors"].agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else np.nan),
        "cian_build_year": g["build_year"].agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else np.nan),
        "cian_share_apartments": g["is_apartments"].mean(),
    })
    m = m.join(b.set_index("osm_key")[["district", "footprint_m2", "osm_levels"]])
    both = m[m["osm_levels"].notna() & m["cian_floors"].notna()]
    agree = (both["osm_levels"] - both["cian_floors"]).abs() <= 1
    print(f"зданий с объявлениями: {len(m)}; этажность OSM и Циана совпадает (±1) у {agree.mean():.1%} из {len(both)}; "
          f"Циан заполняет пропуск OSM у {int((m.osm_levels.isna() & m.cian_floors.notna()).sum())}")
    return m.drop(columns=["footprint_m2", "osm_levels"]).reset_index()


def flats_calibration(m):
    """eta_район = квартиры_ГИС x медианная площадь объявлений / площадь этажей (дома с квартирами из ГИС ЖКХ)."""
    bf = gpd.read_file(DATA / "buildings.gpkg", layer="buildings", ignore_geometry=True)
    for c in ["gkh_flats", "footprint_m2", "floors"]:
        bf[c] = pd.to_numeric(bf[c], errors="coerce")
    x = bf.merge(m[["osm_key", "cian_flat_area_med", "cian_n_offers", "cian_floors"]], on="osm_key")
    x["gfa"] = x["footprint_m2"] * x["floors"].fillna(x["cian_floors"])
    cal = x[x["gkh_flats"].notna() & (x["cian_n_offers"] >= MIN_OFFERS) & (x["gfa"] > 300)].copy()
    cal["eta"] = cal["gkh_flats"] * cal["cian_flat_area_med"] / cal["gfa"]
    cal = cal[cal["eta"].between(0.2, 1.2)]
    eta = cal.groupby("district")["eta"].median()
    print(f"калибровка «доля квартир в площади этажей» по {len(cal)} домам: медиана {cal.eta.median():.2f}")
    return eta.rename("cian_eta").reset_index()


def store_metrics(o):
    s = gpd.read_file(DATA / "stores_zone.gpkg", layer="stores").to_crs(UTM)
    out = pd.DataFrame({"ID": s["ID"].astype(str)})
    for r in RADII:
        buf = gpd.GeoDataFrame(geometry=s.buffer(r), crs=UTM, index=s.index)
        j = gpd.sjoin(o[["deal", "price_m2", "price", "is_new", "geometry"]], buf, predicate="within", how="inner")
        g = j.groupby("index_right")
        out[f"cian_sale_m2_med_{r}m"] = g.apply(lambda x: x.loc[x.deal == "sale", "price_m2"].median()).reindex(s.index)
        out[f"cian_sale2_m2_med_{r}m"] = g.apply(                   # вторичка: устойчивее к перекосу в новостройки
            lambda x: x.loc[(x.deal == "sale") & ~x.is_new.fillna(False).astype(bool), "price_m2"].median()).reindex(s.index)
        out[f"cian_rent_m2_med_{r}m"] = g.apply(lambda x: x.loc[x.deal == "rent", "price_m2"].median()).reindex(s.index)
        for dl in ("sale", "rent"):
            out[f"cian_n_{dl}_{r}m"] = g.apply(lambda x, dl=dl: (x.deal == dl).sum()).reindex(s.index).fillna(0)
    return out


def main():
    o = offers()
    print("объявлений после очистки:", o["deal"].value_counts().to_dict())
    o, b = to_buildings(o)
    print(f"привязано к зданию OSM: {o.osm_key.notna().mean():.1%}")
    m = building_metrics(o, b)
    m = m.merge(flats_calibration(m), on="district", how="left")
    m.to_parquet(DATA / "cian_buildings.parquet", index=False)
    store_metrics(o).to_parquet(DATA / "cian_store_metrics.parquet", index=False)
    o.drop(columns="geometry").to_parquet(DATA / "cian_offers_clean.parquet", index=False)
    print("-> data/cian_buildings.parquet, data/cian_store_metrics.parquet, data/cian_offers_clean.parquet")


if __name__ == "__main__":
    main()
