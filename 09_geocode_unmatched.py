"""Дома ГИС ЖКХ без пары в OSM (data/gisgkh_unmatched.parquet): прямой геокодинг адреса через 2ГИС
(items/geocode?q=..., type=building), затем точка -> здание OSM (точка внутри полигона).
Кэш: data/dgis_geocode_unmatched.jsonl (повторно не спрашиваем). Стоп на первом 401/403/429.
Выход: data/gisgkh_unmatched_geocoded.parquet (дом + lon/lat + osm_key, если точка попала в здание OSM).
Запуск: python 09_geocode_unmatched.py [--max N]"""
import json
import re
import sys
import time

import geopandas as gpd
import pandas as pd

from config import DATA, dgis_get, direct_session

MAX_REQ = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 1000
CACHE = DATA / "dgis_geocode_unmatched.jsonl"
URL = "https://catalog.api.2gis.com/3.0/items/geocode"


def clean(addr):
    """'125412, Москва г, ш. Коровинское, д. 29, корп. 1' -> 'Москва, ш. Коровинское, д. 29, корп. 1'"""
    return re.sub(r"^\d{6},\s*", "", addr).replace("Москва г,", "Москва,")


def main():
    un = pd.read_parquet(DATA / "gisgkh_unmatched.parquet")
    done = {}
    if CACHE.exists():
        for line in open(CACHE, encoding="utf-8"):
            r = json.loads(line)
            done[r["house_guid"]] = r
    s, n = direct_session(), 0
    with open(CACHE, "a", encoding="utf-8") as out:
        for row in un.itertuples():
            if row.house_guid in done or n >= MAX_REQ:
                continue
            status, js = dgis_get(URL, {"q": clean(row.address), "type": "building",
                                        "fields": "items.point,items.purpose_name,items.address"}, session=s)
            n += 1
            code = (js.get("meta") or {}).get("code")
            if status in (401, 403, 429) or code in (401, 403, 429):
                print("СТОП: ответ", status, code, (js.get("meta") or {}).get("error"))
                break
            it = ((js.get("result") or {}).get("items") or [{}])[0]
            p = it.get("point") or {}
            rec = {"house_guid": row.house_guid, "code": code, "q": clean(row.address),
                   "gis_name": it.get("full_name") or it.get("name"), "purpose": it.get("purpose_name"),
                   "lon": p.get("lon"), "lat": p.get("lat")}
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done[row.house_guid] = rec
            time.sleep(0.35)
    print("запросов:", n)

    g = pd.DataFrame(done.values())
    m = un.merge(g[["house_guid", "lon", "lat", "gis_name", "purpose"]], on="house_guid", how="left",
                 suffixes=("_none", ""))
    m = m.drop(columns=[c for c in m.columns if c.endswith("_none")] + ["osm_key", "district", "match"],
               errors="ignore")                                    # пустые поля от неудачного сопоставления
    pts = gpd.GeoDataFrame(m, geometry=gpd.points_from_xy(m["lon"], m["lat"]), crs=4326)
    b = gpd.read_file(DATA / "osm_buildings.gpkg", layer="buildings")[["osm_key", "geometry"]]
    j = gpd.sjoin(pts[pts["lon"].notna()], b, predicate="within", how="left")
    j = j[~j.index.duplicated()]
    m["osm_key"] = j["osm_key"].reindex(m.index)
    m.to_parquet(DATA / "gisgkh_unmatched_geocoded.parquet", index=False)
    print(f"домов {len(m)}: с координатами {m.lon.notna().mean():.1%}, попали в здание OSM {m.osm_key.notna().mean():.1%}")


if __name__ == "__main__":
    main()
