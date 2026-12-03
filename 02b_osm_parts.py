"""Части зданий OSM (building:part) с собственной этажностью -> уточнённая площадь этажей здания.
Зачем: в OSM этажность башни часто стоит на всём полигоне вместе со стилобатом, и footprint x levels раздувает
площадь высоток в разы (Moscow Towers: 715 тыс. м² против ~250 тыс.). Если части размечены, площадь здания =
сумма (площадь части x этажи части).
Выход: data/osm_parts_gfa.parquet: osm_key, n_parts, parts_area_m2, parts_gfa_m2, parts_cover (доля пятна)."""
import re
import sys

import geopandas as gpd
import pandas as pd
import pyogrio

from config import DATA

UTM = 32637
PBF = sys.argv[1] if len(sys.argv) > 1 else DATA / "raw" / "osm" / "moscow-2026-11-17.osm.pbf"
HSTORE = re.compile(r'"((?:[^"\\]|\\.)*)"=>"((?:[^"\\]|\\.)*)"')

area = gpd.read_file(DATA / "study_area.gpkg").geometry.iloc[0]
p = pyogrio.read_dataframe(PBF, layer="multipolygons", bbox=area.bounds,
                           where="other_tags LIKE '%\"building:part\"%'",
                           on_invalid="ignore")                  # битые кольца (2 точки) -> пустая геометрия
p = p[p.geometry.notna() & ~p.geometry.is_empty]
tags = p["other_tags"].fillna("").map(lambda t: dict(HSTORE.findall(t)))
p["levels"] = pd.to_numeric(tags.map(lambda d: d.get("building:levels")), errors="coerce")
p["min_level"] = pd.to_numeric(tags.map(lambda d: d.get("building:min_level")), errors="coerce").fillna(0)
p = gpd.GeoDataFrame(p[p["levels"].notna()], geometry="geometry", crs=4326).to_crs(UTM)
p["part_area"] = p.area
p["part_gfa"] = p["part_area"] * (p["levels"] - p["min_level"]).clip(lower=1)   # части на опорах/над землёй

b = gpd.read_file(DATA / "osm_buildings.gpkg", layer="buildings")[["osm_key", "footprint_m2", "geometry"]]
b = b.to_crs(UTM)
pts = gpd.GeoDataFrame(p[["part_area", "part_gfa"]], geometry=p.representative_point(), crs=UTM)
j = gpd.sjoin(pts, b[["osm_key", "geometry"]], predicate="within", how="inner")
agg = j.groupby("osm_key").agg(n_parts=("part_gfa", "size"), parts_area_m2=("part_area", "sum"),
                               parts_gfa_m2=("part_gfa", "sum")).reset_index()
agg = agg.merge(b[["osm_key", "footprint_m2"]], on="osm_key")
agg["parts_cover"] = (agg["parts_area_m2"] / agg["footprint_m2"]).round(2)
agg.drop(columns="footprint_m2").round(1).to_parquet(DATA / "osm_parts_gfa.parquet", index=False)
print(f"частей с этажностью: {len(p)}; зданий с частями: {len(agg)}; "
      f"покрытие частями >=50% пятна: {(agg.parts_cover >= 0.5).sum()}")
