"""Магазины 11 сетей во всей зоне исследования (60 районов, data/study_area.gpkg) через 2ГИС Catalog API.
Логика как в Micro2_TTKnum.ipynb (сбор внутри ТТК): те же сети, запросы и фильтры форматов (valid_store),
сетка 0.018 x 0.011 градуса, клетка с выдачей > 40 делится на 4 (до глубины 7).
Отличия: полигон = вся зона; кэш ответов (data/dgis_stores_cache.jsonl) — можно прерывать и продолжать;
стоп на первом 401/403/429; напрямую, мимо системного прокси.
Выход: data/stores_zone_raw.parquet (всё, что прошло valid_store) и data/stores_zone.gpkg (продуктовые форматы,
флаги in_ttk / in_old_dataset).
Запуск: python 13_collect_zone_stores.py [--network Пятёрочка] [--max N]"""
import argparse
import json
import math
import time

import geopandas as gpd
import pandas as pd
import shapely
from shapely.geometry import Point, box, shape

from config import DATA, HERE, dgis_get, direct_session

URL = "https://catalog.api.2gis.com/3.0/items"
CACHE = DATA / "dgis_stores_cache.jsonl"
NETWORKS = {"Пятёрочка": ["Пятёрочка"], "Магнит": ["Магнит"], "Дикси": ["Дикси"], "Фасоль": ["Фасоль"],
            "Магнолия": ["Магнолия"], "Eurospar / Spar": ["Eurospar", "Spar"], "Перекрёсток": ["Перекрёсток"],
            "Супер Лента": ["Супер Лента"], "ВкусВилл": ["ВкусВилл"], "Азбука вкуса": ["Азбука вкуса"],
            "Азбука daily": ["Азбука daily"]}
EXCLUDE = r"офис|автошкола|кафе|алкомаркет|танцевально|аптека"      # как в 06_harmonize + аптеки
# стартовая клетка вдвое крупнее, чем в ноутбуке (по площади x4): зона в 5,6 раза больше ТТК, а на редкие сети
# мелкая сетка тратит запрос на каждую пустую клетку (проба «Азбука вкуса»: 402 запроса); плотные места всё
# равно делятся на 4, пока выдача > SPLIT_OVER
STEP_X, STEP_Y, SPLIT_OVER, MAX_DEPTH = 0.036, 0.022, 40, 8


def normalize(s):
    return str(s).lower().replace("ё", "е").strip()


def valid_store(network, name):
    """Без изменений из ноутбука сокомандника."""
    n = normalize(name)
    rules = {"Фасоль": ("фасоль,", ["минимаркет", "продуктовый магазин", "супермаркет"]),
             "Магнит": ("магнит,", ["супермаркет", "продуктовый магазин", "магазин у дома", "гипермаркет"]),
             "Азбука вкуса": ("азбука вкуса,", ["супермаркет", "минимаркет"]),
             "Азбука daily": ("азбука daily,", ["супермаркет", "минимаркет"]),
             "ВкусВилл": ("вкусвилл,", ["супермаркет", "минимаркет", "продуктовый магазин"])}
    if network in rules:
        start, kinds = rules[network]
        return n.startswith(start) and any(x in n for x in kinds)
    if network == "Eurospar / Spar":
        return ("spar" in n or "спар" in n) and any(x in n for x in ["супермаркет", "минимаркет",
                                                                       "продуктовый магазин"])
    aliases = {"Пятёрочка": "пятерочка", "Дикси": "дикси", "Магнолия": "магнолия", "Перекрёсток": "перекресток",
               "Супер Лента": "супер лента"}
    return aliases[network] in n


class Collector:
    def __init__(self, zone, max_req):
        self.zone, self.max_req, self.n = zone, max_req, 0
        self.s = direct_session()
        self.cache = {}
        if CACHE.exists():
            for line in open(CACHE, encoding="utf-8"):
                r = json.loads(line)
                self.cache[r["key"]] = r["result"]
        self.out = open(CACHE, "a", encoding="utf-8")
        self.records, self.issues = {}, []

    def search(self, query, cell, page=1):
        key = f"{query}|{cell.wkt}|{page}"
        if key in self.cache:
            return self.cache[key]
        if self.n >= self.max_req:
            raise StopIteration
        status, js = dgis_get(URL, {"q": query, "polygon": cell.wkt, "type": "branch", "page_size": 10,
                                    "page": page, "fields": "items.point"}, session=self.s, timeout=40)
        self.n += 1
        code = (js.get("meta") or {}).get("code")
        if status in (401, 403, 429) or code in (401, 403, 429):
            raise SystemExit(f"СТОП: ответ {status} {code} {(js.get('meta') or {}).get('error')}")
        result = js.get("result") or {"total": 0, "items": []}       # 404 = в клетке ничего нет
        self.cache[key] = result
        self.out.write(json.dumps({"key": key, "result": result}, ensure_ascii=False) + "\n")
        self.out.flush()
        time.sleep(0.25)
        return result

    def collect(self, network, query, cell, depth=0):
        if not self.zone.intersects(cell):
            return
        first = self.search(query, cell)
        total = first.get("total", 0)
        if total > SPLIT_OVER:
            if depth >= MAX_DEPTH:
                self.issues.append((network, query, "лимит выдачи", cell.wkt))
                return
            x1, y1, x2, y2 = cell.bounds
            xm, ym = (x1 + x2) / 2, (y1 + y2) / 2
            for child in (box(x1, y1, xm, ym), box(xm, y1, x2, ym), box(x1, ym, xm, y2), box(xm, ym, x2, y2)):
                self.collect(network, query, child, depth + 1)
            return
        items = list(first.get("items", []))
        for page in range(2, math.ceil(total / 10) + 1):
            items.extend(self.search(query, cell, page).get("items", []))
        if len(items) < total:
            self.issues.append((network, query, "неполная выдача", cell.wkt))
        for it in items:
            p = it.get("point") or {}
            lat, lon = p.get("lat"), p.get("lon")
            if lat is None or not self.zone.covers(Point(lon, lat)) or not valid_store(network, it.get("name", "")):
                continue
            self.records[(network, str(it["id"]))] = {"Сеть": network, "ID": str(it["id"]), "Название": it["name"],
                                                       "Адрес": it.get("address_name"), "Широта": lat,
                                                       "Долгота": lon}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", nargs="*")
    ap.add_argument("--max", type=int, default=10 ** 9)
    a = ap.parse_args()
    zone = gpd.read_file(DATA / "study_area.gpkg").geometry.iloc[0]
    x1, y1, x2, y2 = zone.bounds
    cells = [box(x1 + i * STEP_X, y1 + j * STEP_Y, min(x1 + (i + 1) * STEP_X, x2), min(y1 + (j + 1) * STEP_Y, y2))
             for i in range(math.ceil((x2 - x1) / STEP_X)) for j in range(math.ceil((y2 - y1) / STEP_Y))]
    cells = [c for c in cells if zone.intersects(c)]
    c = Collector(zone, a.max)
    print(f"клеток: {len(cells)}; ответов в кэше: {len(c.cache)}", flush=True)
    nets = {k: v for k, v in NETWORKS.items() if not a.network or k in a.network}
    try:
        for net, queries in nets.items():
            before = c.n
            for q in queries:
                for cell in cells:
                    c.collect(net, q, cell)
            print(f"{net}: найдено {sum(k[0] == net for k in c.records)}, запросов {c.n - before}", flush=True)
    except StopIteration:
        print(f"лимит запросов {a.max} исчерпан — запустите ещё раз, продолжит из кэша")
        return
    finally:
        c.out.close()
        print("запросов за запуск:", c.n)

    df = pd.DataFrame(c.records.values())
    df.to_parquet(DATA / "stores_zone_raw.parquet", index=False)
    if a.network:
        print("проба по сетям завершена; полный файл — после запуска без --network")
        return
    ttk = shape(json.load(open(HERE / "ttk.geojson", encoding="utf-8"))["features"][0]["geometry"])
    old = set(pd.read_excel(HERE / "retail_moscow_ttk_final.xlsx", sheet_name="Адреса магазинов")["ID"].astype(str))
    df["is_grocery"] = ~df["Название"].str.contains(EXCLUDE, case=False)
    df["in_ttk"] = shapely.contains_xy(ttk, df["Долгота"], df["Широта"])
    df["in_old_dataset"] = df["ID"].isin(old)
    g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["Долгота"], df["Широта"]), crs=4326)
    g.to_file(DATA / "stores_zone.gpkg", layer="stores")
    pd.DataFrame(c.issues, columns=["Сеть", "Запрос", "Проблема", "Участок"]).to_csv(
        DATA / "stores_zone_issues.csv", index=False, encoding="utf-8-sig")
    gro = g[g.is_grocery]
    print(gro.groupby(["Сеть", "in_ttk"]).size().unstack(fill_value=0).to_string())
    print(f"продуктовых: {len(gro)} (внутри ТТК {int(gro.in_ttk.sum())}, из них нет в старой выгрузке "
          f"{int((gro.in_ttk & ~gro.in_old_dataset).sum())}); проблем: {len(c.issues)}")


if __name__ == "__main__":
    main()
