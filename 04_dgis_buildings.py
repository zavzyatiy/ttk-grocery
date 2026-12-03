"""2ГИС по зданиям-кандидатам в офисы/нежилые: назначение здания (purpose_name: «Бизнес-центр»,
«Административное здание», «Жилой дом» ...), флаг квартир и число организаций в здании (links.branches).
Один запрос = одно здание (items/geocode по точке внутри полигона OSM).
Кэш: data/dgis_buildings.jsonl (дозапись; уже спрошенные здания повторно не запрашиваются).
Ключ бережём: лимит запросов за запуск (--max N, по умолчанию 150), стоп на первом 403/429/ошибке ключа.
Запуск: python 04_dgis_buildings.py [--max N]"""
import json
import sys
import time

import geopandas as gpd


from config import DATA, HERE, dgis_get, direct_session

MAX_REQ = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 150
PAUSE = 0.35                                    # секунды между запросами
CACHE = DATA / "dgis_buildings.jsonl"
URL = "https://catalog.api.2gis.com/3.0/items/geocode"
FIELDS = "items.purpose_name,items.has_apartments_info,items.links,items.address"
UTM = 32637

# Кандидаты: всё, что может быть офисом/нежилым. Жилые (apartments, house ...) решает ГИС ЖКХ.
NONRES = {"office", "commercial", "yes", "retail", "government", "public", "civic", "mixed_use",
          "industrial", "warehouse", "hotel", "bank"}
MIN_FOOTPRINT = 150                             # м²: киоски, гаражи и будки не спрашиваем
OUTSIDE_MIN_FOOTPRINT = 1000                    # м²: порог для зданий вне ТТК


def candidates():
    b = gpd.read_file(DATA / "osm_buildings.gpkg", layer="buildings")
    b = b[b["building"].isin(NONRES) & (b["footprint_m2"] >= MIN_FOOTPRINT)].copy()
    ttk = gpd.read_file(HERE / "ttk.geojson").to_crs(UTM).geometry.iloc[0]
    b_m = b.to_crs(UTM)
    rp = b_m.representative_point()                     # точка гарантированно внутри полигона (центроид — нет)
    b["dist_ttk_m"] = rp.distance(ttk).round()          # 0 внутри ТТК
    rp = rp.to_crs(4326)
    b["qlon"], b["qlat"] = rp.x.round(6), rp.y.round(6)
    # объём согласован 2026-11-17: внутри ТТК все, снаружи только крупные (там дневное население — в крупных
    # зданиях, мелкое нежилое — гаражи и подсобки)
    b = b[(b["dist_ttk_m"] == 0) | (b["footprint_m2"] >= OUTSIDE_MIN_FOOTPRINT)]
    return b.sort_values(["dist_ttk_m", "footprint_m2"], ascending=[True, False])   # сначала ТТК и крупные


def parse(osm_key, js):
    items = (js.get("result") or {}).get("items") or []
    it = items[0] if items else {}
    br = (it.get("links") or {}).get("branches") or {}
    return {"osm_key": osm_key, "code": (js.get("meta") or {}).get("code"), "gis_id": it.get("id"),
            "gis_name": it.get("name"), "purpose": it.get("purpose_name"),
            "has_flats": it.get("has_apartments_info"), "branches": br.get("count"),
            "branches_raw": br or None, "address": it.get("address_name") or (it.get("address") or {}).get("name")}


def main():
    done = set()
    if CACHE.exists():
        done = {json.loads(line)["osm_key"] for line in open(CACHE, encoding="utf-8")}
    cand = candidates()
    todo = cand[~cand["osm_key"].isin(done)]
    print(f"кандидатов {len(cand)} (внутри ТТК {int((cand.dist_ttk_m == 0).sum())}), "
          f"уже в кэше {len(done)}, спросим сейчас до {MAX_REQ}", flush=True)
    s = direct_session()                                # напрямую, мимо системного прокси
    n = 0
    with open(CACHE, "a", encoding="utf-8") as out:
        for row in todo.itertuples():
            if n >= MAX_REQ:
                break
            status, js = dgis_get(URL, {"lon": row.qlon, "lat": row.qlat, "type": "building",
                                        "radius": 10, "fields": FIELDS}, session=s)
            n += 1
            code = (js.get("meta") or {}).get("code")
            if status in (401, 403, 429) or code in (401, 403, 429):
                print("СТОП: ответ", status, code, (js.get("meta") or {}).get("error"), flush=True)
                break
            out.write(json.dumps(parse(row.osm_key, js), ensure_ascii=False) + "\n")
            out.flush()
            time.sleep(PAUSE)
    print("запросов в этом запуске:", n)


if __name__ == "__main__":
    main()
