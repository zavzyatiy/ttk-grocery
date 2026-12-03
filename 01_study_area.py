"""Область исследования = районы Москвы (OSM admin_level=8), взятые ЦЕЛИКОМ (внешняя огибающая из районов).
MODE = "buffer" (принятый вариант): районы, пересекающие ТТК с буфером BUFFER_KM (60 районов).
MODE = "touch_ttk": только районы, которые заходят в сам ТТК (>MIN_SHARE площади), 18 районов.
Калибровка по официальной численности идёт по целым районам.
Выход: data/districts.gpkg (районы зоны с флагами), data/study_area.gpkg (объединение)."""
import json

import geopandas as gpd
import osmnx as ox
from shapely.geometry import shape

from config import DATA, HERE

MODE = "buffer"                               # "buffer" (принято, 60 районов) | "touch_ttk" (18 районов)
BUFFER_KM = 5
MIN_SHARE = 0.05                              # район в зоне, если в ней >5% его площади (границы районов
                                              # местами идут ровно по ТТК, отсюда ложные доли ~1%)
UTM = 32637                                   # UTM 37N, метры

ox.settings.use_cache = True
ox.settings.cache_folder = str(DATA / "osm_cache")
ox.settings.requests_timeout = 300

ttk = shape(json.load(open(HERE / "ttk.geojson", encoding="utf-8"))["features"][0]["geometry"])
ttk_m = gpd.GeoSeries([ttk], crs=4326).to_crs(UTM)
zone = ttk_m.buffer(BUFFER_KM * 1000).to_crs(4326).iloc[0]

d = ox.features_from_polygon(zone.buffer(0.05), tags={"boundary": "administrative", "admin_level": "8"})
d = d[d.geom_type.isin(["Polygon", "MultiPolygon"]) & (d["admin_level"] == "8")].reset_index()   # osmnx: теги через ИЛИ
d = d[[c for c in ["id", "name", "ref:OKATO", "ref:OKTMO", "official_status", "geometry"] if c in d.columns]]
d_m = d.to_crs(UTM)
d["area_km2"] = d_m.area / 1e6
d["share_in_ttk"] = d_m.intersection(ttk_m.iloc[0]).area / d_m.area
d["touches_ttk"] = d_m.intersection(ttk_m.iloc[0]).area > MIN_SHARE * d_m.area
d["in_buffer_zone"] = d_m.intersection(ttk_m.buffer(BUFFER_KM * 1000).iloc[0]).area > MIN_SHARE * d_m.area
d["in_study"] = d["touches_ttk"] if MODE == "touch_ttk" else d["in_buffer_zone"]
print("касаются ТТК меньше чем на MIN_SHARE (не взяты):",
      d.loc[(d.share_in_ttk > 0.005) & ~d.touches_ttk, ["name", "share_in_ttk"]].round(3).to_dict("records"))
d = d[d.in_study].copy()

d.to_file(DATA / "districts.gpkg", layer="districts")
area = gpd.GeoDataFrame(geometry=[d.union_all()], crs=4326)
area.to_file(DATA / "study_area.gpkg", layer="study_area")

d["share_in_zone"] = d_m.loc[d.index].intersection(ttk_m.buffer(BUFFER_KM * 1000).iloc[0]).area / d_m.loc[d.index].area
print(d.sort_values("share_in_ttk", ascending=False)[["name", "area_km2", "share_in_ttk", "share_in_zone", "touches_ttk"]].round(2).to_string(index=False))
print(f"\nрежим {MODE}: районов {len(d)}, площадь {d.area_km2.sum():.0f} км² "
      f"(сам ТТК {ttk_m.area.iloc[0] / 1e6:.0f} км²)")
