"""Проверка полноты выгрузки магазинов: сравнение с магазинами сетей в OSM внутри ТТК (теги brand/name).
Выход: data/final/stores_vs_osm.csv (по сетям) и data/final/stores_osm_missing.gpkg (точки OSM, у которых нет
нашей точки той же сети ближе MATCH_M метров — кандидаты на допарсинг)."""
import json
import re

import geopandas as gpd
import pandas as pd
import pyogrio
import shapely
from shapely.geometry import shape

from config import DATA, HERE

PBF = DATA / "raw" / "osm" / "moscow-2026-11-17.osm.pbf"
UTM = 32637
MATCH_M = 150
HSTORE = re.compile(r'"((?:[^"\\]|\\.)*)"=>"((?:[^"\\]|\\.)*)"')
FOOD = {"supermarket", "convenience", "grocery", "greengrocer", "deli", "food"}
CHAINS = {"ВкусВилл": r"вкусвилл|vkusvill", "Пятёрочка": r"пят[её]рочка|pyaterochka",
          "Магнолия": r"магноли", "Дикси": r"дикси|dixy", "Перекрёсток": r"перекр[её]ст|perekrestok",
          "Азбука вкуса": r"азбука вкуса", "Азбука daily": r"азбука.*daily|^daily",
          "Магнит": r"магнит|magnit", "Eurospar / Spar": r"spar|спар", "Фасоль": r"фасоль",
          "Супер Лента": r"лента|lenta"}
EXCLUDE = r"офис|автошкола|кафе|алкомаркет|танцевально"


def osm_shops(ttk):
    frames = []
    for layer in ("points", "multipolygons"):
        d = pyogrio.read_dataframe(PBF, layer=layer, bbox=ttk.bounds, where="other_tags LIKE '%\"shop\"=>%'",
                                   on_invalid="ignore")
        d = d[d.geometry.notna() & ~d.geometry.is_empty]
        t = d["other_tags"].fillna("").map(lambda s: dict(HSTORE.findall(s)))
        d["shop"], d["brand"] = t.map(lambda x: x.get("shop")), t.map(lambda x: x.get("brand"))
        d["geometry"] = d.geometry.representative_point()
        frames.append(d[["name", "shop", "brand", "geometry"]])
    o = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=4326)
    o = o[o["shop"].isin(FOOD) & shapely.contains_xy(ttk, o.geometry.x, o.geometry.y)].copy()
    o["txt"] = (o["brand"].fillna("") + " | " + o["name"].fillna("")).str.lower()
    return o


def chain_of(txt):
    for ch, pat in CHAINS.items():
        if re.search(pat, txt) and not (ch == "Азбука вкуса" and "daily" in txt):
            return ch
    return None


def main():
    ttk = shape(json.load(open(HERE / "ttk.geojson", encoding="utf-8"))["features"][0]["geometry"])
    o = osm_shops(ttk)
    o["chain"] = o["txt"].map(chain_of)
    o = o[o["chain"].notna()].to_crs(UTM)
    s = pd.read_excel(HERE / "retail_moscow_ttk_final.xlsx", sheet_name="Адреса магазинов")
    s = s[~s["Название"].str.contains(EXCLUDE, case=False)]
    s = gpd.GeoDataFrame(s, geometry=gpd.points_from_xy(s["Долгота"], s["Широта"]), crs=4326).to_crs(UTM)

    o["dist_to_ours_m"] = [s[s["Сеть"] == ch].distance(p).min() if (s["Сеть"] == ch).any() else float("inf")
                           for ch, p in zip(o["chain"], o.geometry)]
    o["missing"] = o["dist_to_ours_m"] > MATCH_M
    rep = pd.DataFrame({"наша выгрузка": s.groupby("Сеть").size(), "OSM внутри ТТК": o.groupby("chain").size(),
                        "OSM без нашей пары": o[o.missing].groupby("chain").size()}).fillna(0).astype(int)
    rep.index.name = "сеть"
    rep.to_csv(DATA / "final" / "stores_vs_osm.csv", encoding="utf-8-sig")
    o[o.missing].to_crs(4326).drop(columns="txt").to_file(DATA / "final" / "stores_osm_missing.gpkg")
    print(rep.sort_values("OSM без нашей пары", ascending=False).to_string())
    print(f"\nвсего точек OSM без нашей пары (> {MATCH_M} м): {int(o.missing.sum())}")
    print(o[o.missing][["chain", "name", "shop"]].head(25).to_string())


if __name__ == "__main__":
    main()
