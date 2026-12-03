"""Единая таблица зданий зоны исследования: строка = полигон OSM.
Источники: data/osm_buildings.gpkg (геометрия, этажность), data/houses_matched.parquet (ГИС ЖКХ: квартиры,
площади, тип дома), retail_moscow_ttk_final.xlsx (магазины).
Квартиры для жилых зданий без пары в ГИС ЖКХ: площадь этажей x (квартир на м² этажей), коэффициент — медиана
по сопоставленным МКД того же района (а не норматив).
Выход: data/buildings.gpkg (слой buildings), data/stores.gpkg (слой stores), data/gisgkh_unmatched.parquet."""
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from config import DATA, HERE

UTM = 32637
RES_TAGS = {"apartments", "residential", "house", "dormitory", "detached", "terrace", "semidetached_house"}
STORE_FORMATS = {"супермаркет", "минимаркет", "продуктовый магазин"}      # без офисов, кафе, алкомаркетов


def buildings():
    b = gpd.read_file(DATA / "osm_buildings.gpkg", layer="buildings")
    ttk = shapely.geometry.shape(json.load(open(HERE / "ttk.geojson", encoding="utf-8"))["features"][0]["geometry"])
    ttk_m = gpd.GeoSeries([ttk], crs=4326).to_crs(UTM).iloc[0]
    b_m = b.to_crs(UTM)
    b["in_ttk"] = shapely.contains_xy(ttk, b["lon"], b["lat"])
    b["dist_ttk_m"] = b_m.centroid.distance(ttk_m).round()                  # 0 внутри ТТК

    h = pd.read_parquet(DATA / "houses_matched.parquet")
    hm = h[h["osm_key"].notna()]
    agg = hm.groupby("osm_key").agg(
        gkh_n_houses=("house_guid", "size"), gkh_house_guid=("house_guid", "first"),
        gkh_house_type=("house_type", lambda s: "/".join(sorted(set(s)))),
        gkh_flats=("n_Жилое", "sum"), gkh_nonres=("n_Нежилое", "sum"),
        gkh_total_area=("total_area", "sum"), gkh_living_area=("living_area", "sum"),
        gkh_address=("address", "first"))
    agg.loc[agg["gkh_flats"] == 0, "gkh_flats"] = np.nan                     # 0 = помещения не внесены
    b = b.merge(agg, left_on="osm_key", right_index=True, how="left")

    b["floors"] = b["osm_levels"]
    b["gfa_m2"] = (b["footprint_m2"] * b["floors"]).round()
    b["is_res"] = b["gkh_house_guid"].notna() | b["building"].isin(RES_TAGS)
    b["res_source"] = np.select([b["gkh_flats"].notna(), b["gkh_house_guid"].notna(), b["building"].isin(RES_TAGS)],
                                ["gisgkh_flats", "gisgkh_no_flats", "osm_tag"], default="")

    # квартир на м² этажей: по МКД с квартирами из ГИС ЖКХ и этажностью из OSM, медиана по району
    calib = b[(b["res_source"] == "gisgkh_flats") & (b["gfa_m2"] > 300) & (b["gkh_n_houses"] == 1)]
    ratio = calib["gkh_flats"] / calib["gfa_m2"]
    calib = calib.assign(r=ratio)[(ratio > 0.001) & (ratio < 0.05)]         # отбрасываем явные несостыковки
    r_district = calib.groupby("district")["r"].median()
    r_all = calib["r"].median()
    b["flats_per_m2"] = b["district"].map(r_district).fillna(r_all)

    floors_med = b[b["is_res"]].groupby("district")["floors"].median()        # для жилых без этажности
    floors_fill = b["floors"].fillna(b["district"].map(floors_med))
    b["flats_est"] = np.where(b["gkh_flats"].notna(), b["gkh_flats"],
                              np.where(b["is_res"], (b["footprint_m2"] * floors_fill * b["flats_per_m2"]).round(),
                                       np.nan))
    b["flats_src"] = np.select([b["gkh_flats"].notna(), b["is_res"] & b["floors"].notna(), b["is_res"]],
                               ["gisgkh", "area_osm_floors", "area_district_floors"], default="")
    print(f"квартир на 1000 м² этажей: медиана по зоне {r_all * 1000:.1f}, "
          f"по районам {r_district.min() * 1000:.1f}-{r_district.max() * 1000:.1f} (n МКД для калибровки {len(calib)})")
    return b


def stores(b):
    s = pd.read_excel(HERE / "retail_moscow_ttk_final.xlsx", sheet_name="Адреса магазинов")
    s["format"] = s["Название"].str.split(",", n=1).str[1].str.strip()
    s["is_grocery"] = s["format"].isin(STORE_FORMATS)
    s = gpd.GeoDataFrame(s, geometry=gpd.points_from_xy(s["Долгота"], s["Широта"]), crs=4326)
    j = gpd.sjoin_nearest(s.to_crs(UTM), b[["osm_key", "geometry"]].to_crs(UTM), how="left",
                          max_distance=30, distance_col="dist_to_building_m")
    j = j[~j.index.duplicated()].to_crs(4326).drop(columns=["index_right"])
    j["same_chain_address_dup"] = j.duplicated(["Группа", "Адрес"], keep=False) & j["is_grocery"]
    return j


def main():
    b = buildings()
    for col in b.columns:
        if b[col].dtype == object and col != "geometry":
            b[col] = b[col].astype("string")
    b.to_file(DATA / "buildings.gpkg", layer="buildings")
    s = stores(b)
    s.to_file(DATA / "stores.gpkg", layer="stores")

    h = pd.read_parquet(DATA / "houses_matched.parquet")
    zone = set(b["district"].dropna())
    un = h[h["osm_key"].isna() & h["district_by_oktmo"].isin(zone)]
    un.to_parquet(DATA / "gisgkh_unmatched.parquet", index=False)

    r = b[b["is_res"]]
    print(f"зданий {len(b)}, жилых {len(r)}; источник квартир:\n{r['flats_src'].value_counts().to_string()}")
    print(f"квартир всего {r['flats_est'].sum():,.0f}, из них из ГИС ЖКХ {r['gkh_flats'].sum():,.0f}")
    print(f"внутри ТТК: жилых {int(r['in_ttk'].sum())}, квартир {r.loc[r.in_ttk, 'flats_est'].sum():,.0f}")
    print(f"несопоставленных домов ГИС ЖКХ в зоне: {len(un)} (квартир {un['n_Жилое'].sum():,.0f})")
    print(f"магазинов {len(s)}, продуктовых {int(s.is_grocery.sum())}, привязано к зданию "
          f"{s.loc[s.is_grocery, 'osm_key'].notna().mean():.1%}, пары «сеть+адрес» {int(s.same_chain_address_dup.sum())}")
    print("исключены форматы:", s.loc[~s.is_grocery, "format"].value_counts().to_dict())


if __name__ == "__main__":
    main()
