"""Все здания OSM в области исследования (data/study_area.gpkg): полигон, тип, этажность, квартиры (если есть),
адрес. Плюс площадь пятна, центроид и район.
Выход: data/osm_buildings.gpkg (слой buildings)."""
import re
import sys

import geopandas as gpd
import pandas as pd
import pyogrio

from config import DATA

UTM = 32637
# Дамп Москвы с openstreetmap.fr (обновляется ежедневно):
# https://download.openstreetmap.fr/extracts/russia/central_federal_district/moscow-latest.osm.pbf
# Overpass для 467 км² работал час+ (публичный сервер перегружен), дамп читается за минуты.
PBF = sys.argv[1] if len(sys.argv) > 1 else DATA / "raw" / "osm" / "moscow-2026-11-17.osm.pbf"

area = gpd.read_file(DATA / "study_area.gpkg").geometry.iloc[0]
districts = gpd.read_file(DATA / "districts.gpkg")

HSTORE = re.compile(r'"((?:[^"\\]|\\.)*)"=>"((?:[^"\\]|\\.)*)"')


def download():
    """Слой multipolygons драйвера GDAL OSM: замкнутые линии и мультиполигоны. Основные теги - колонками,
    остальные - строкой hstore в other_tags, её разворачиваем в колонки."""
    df = pyogrio.read_dataframe(PBF, layer="multipolygons", bbox=area.bounds,
                                where="building IS NOT NULL")
    tags = df["other_tags"].fillna("").map(lambda t: dict(HSTORE.findall(t)))
    extra = pd.DataFrame(list(tags), index=df.index)
    df = pd.concat([df.drop(columns=["other_tags"]), extra.loc[:, ~extra.columns.isin(df.columns)]], axis=1)
    df["element"] = df["osm_way_id"].notna().map({True: "way", False: "relation"})
    df["id"] = df["osm_way_id"].fillna(df["osm_id"])
    df = gpd.GeoDataFrame(df, geometry="geometry", crs=4326)
    return df[df.intersects(area)]


b = download()
b = b[b.geom_type.isin(["Polygon", "MultiPolygon"])].reset_index(drop=True)
KEEP = ["element", "id", "building", "building:levels", "building:levels:underground", "building:flats",
        "height", "building:use", "residential", "name", "start_date", "amenity", "shop", "office"]
KEEP += sorted(c for c in b.columns if c.startswith("addr:"))
b = b[[c for c in KEEP if c in b.columns] + ["geometry"]].copy()
b["osm_key"] = b["element"].str[0] + b["id"].astype(str)          # w123 / r456

b_m = b.to_crs(UTM)
b["footprint_m2"] = b_m.area.round(1)
c = b_m.centroid.to_crs(4326)
b["lon"], b["lat"] = c.x.round(7), c.y.round(7)
for col in ["building:levels", "building:levels:underground", "building:flats"]:
    if col in b:
        b[col.replace("building:", "osm_").replace(":", "_")] = pd.to_numeric(b[col], errors="coerce")

pts = gpd.GeoDataFrame(b[["osm_key"]], geometry=gpd.points_from_xy(b.lon, b.lat), crs=4326)
j = gpd.sjoin(pts, districts[["name", "touches_ttk", "geometry"]], predicate="within", how="left")
j = j[~j.index.duplicated()]
b["district"] = j["name"]
b["district_touches_ttk"] = j["touches_ttk"]
b = b[b["district"].notna()].copy()

for col in b.columns:                                  # gpkg не любит списки/смешанные типы в object-колонках
    if b[col].dtype == object and col != "geometry":
        b[col] = b[col].astype("string")
b.to_file(DATA / "osm_buildings.gpkg", layer="buildings")

print("зданий:", len(b))
print("с этажностью:", round(b["osm_levels"].notna().mean(), 3), "| с квартирами:",
      round(b["osm_flats"].notna().mean(), 3), "| с номером дома:", round(b["addr:housenumber"].notna().mean(), 3))
print(b["building"].value_counts().head(12).to_string())
