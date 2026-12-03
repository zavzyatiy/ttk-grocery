"""Привязка домов ГИС ЖКХ (data/gisgkh_houses_moscow.parquet, без координат) к зданиям OSM
(data/osm_buildings.gpkg, с полигонами) по адресу.
Ключ: нормализованная улица (без типа «ул./улица/пр-кт...», ё->е, слова отсортированы) + номер дома
в виде «14к3с2». Неоднозначные ключи (одинаковые улица+номер в разных частях города) решаются по району:
соответствие ОКТМО (у ГИС ЖКХ) -> район (у OSM) выводится из однозначных совпадений.
Выход: data/houses_matched.parquet — дом ГИС ЖКХ + osm_key + район + координаты."""
import re

import geopandas as gpd
import pandas as pd

from config import DATA

TYPES = {"улица", "ул", "переулок", "пер", "проспект", "пр-кт", "проезд", "пр-д", "шоссе", "ш", "набережная",
         "наб", "бульвар", "б-р", "площадь", "пл", "тупик", "туп", "аллея", "ал", "линия", "лн", "просек",
         "квартал", "кв-л", "микрорайон", "мкр", "тер", "территория", "мост", "дорога", "дор", "въезд", "спуск",
         "заезд", "проулок", "городок", "пр"}


def norm_street(s):
    if not isinstance(s, str) or not s.strip():
        return None
    s = s.lower().replace("ё", "е")
    s = re.sub(r"[^\w\s\-]", " ", s)
    toks = [t for t in s.split() if t and t not in TYPES]
    return " ".join(sorted(toks)) or None


def canon_house(num, korp=None, stroy=None):
    def c(x):
        return re.sub(r"\s+", "", str(x).lower().replace("ё", "е")) if isinstance(x, str) and x.strip() else ""
    n = c(num)
    if not n:
        return None
    return n + (f"к{c(korp)}" if c(korp) else "") + (f"с{c(stroy)}" if c(stroy) else "")


# ГИС ЖКХ: "125252, Москва г, ул. Зорге, д. 14, корп. 3, строение 2"
GIS_RE = re.compile(r"^(?P<pre>.*), (?P<street>[^,]+), д\. (?P<num>[^,]+?)(?:, корп\. (?P<korp>[^,]+?))?"
                    r"(?:, строение (?P<stroy>[^,]+?))?$")
# OSM addr:housenumber: "14", "14 к3", "4А с1", "12/2 с2", "12 к2 с1", "12к2"
OSM_RE = re.compile(r"^(?P<num>[^\sкс]+?|\d+[а-яa-z]?(?:/\d+[а-яa-z]?)?)\s*(?:к\.?\s*(?P<korp>[\wа-я]+))?\s*"
                    r"(?:с(?:тр)?\.?\s*(?P<stroy>[\wа-я]+))?$", re.I)


def gis_keys(h):
    m = h["address"].fillna("").str.extract(GIS_RE)
    h["street_n"] = m["street"].map(norm_street)
    h["house_n"] = [canon_house(a, b, c) for a, b, c in zip(m["num"], m["korp"], m["stroy"])]
    h["postcode"] = h["address"].str.extract(r"^(\d{6})")[0]
    h["key"] = h["street_n"] + "|" + h["house_n"]
    return h


def osm_keys(b):
    hn = b["addr:housenumber"].fillna("").str.strip().str.lower().str.replace("ё", "е")
    m = hn.str.extract(OSM_RE)
    b["street_n"] = b["addr:street"].map(norm_street)
    b["house_n"] = [canon_house(a, k, s) for a, k, s in zip(m["num"], m["korp"], m["stroy"])]
    b["key"] = b["street_n"] + "|" + b["house_n"]
    return b


def main():
    h = gis_keys(pd.read_parquet(DATA / "gisgkh_houses_moscow.parquet"))
    h = h[h["house_type"].isin(["Многоквартирный", "Жилой", "Жилой дом блокированной застройки"])
          & h["demolished"].isna()].copy()
    b = osm_keys(gpd.read_file(DATA / "osm_buildings.gpkg", layer="buildings", ignore_geometry=True))
    b = b[b["key"].notna()].copy()
    b["is_res_tag"] = b["building"].isin(["apartments", "residential", "house", "dormitory", "detached",
                                          "terrace", "semidetached_house"])
    # на один адрес в OSM бывает несколько полигонов (части, пристройки): берём главный — жилой и крупный
    b = b.sort_values(["is_res_tag", "footprint_m2"], ascending=False)
    cand = h[["house_guid", "key", "oktmo", "postcode"]].merge(
        b[["osm_key", "key", "district", "addr:postcode", "footprint_m2", "lon", "lat", "is_res_tag"]],
        on="key", how="inner")
    n_district = cand.groupby("house_guid")["district"].transform("nunique")
    # 1) однозначные: ключ ведёт в один район -> по ним выводим ОКТМО -> район
    uniq = cand[n_district == 1]
    okt = (uniq.drop_duplicates("house_guid").groupby("oktmo")["district"]
               .agg(lambda s: s.value_counts().index[0]
                    if len(s) >= 20 and s.value_counts().iloc[0] >= 0.8 * len(s) else None)   # 1-4 совпадения
               .dropna())                                       # = случайные одноимённые адреса (Зеленоград и т.п.)
    cand["district_expected"] = cand["oktmo"].map(okt)
    ok = (n_district == 1) & (cand["district_expected"].isna() | (cand["district"] == cand["district_expected"]))
    ok |= (n_district > 1) & (cand["district"] == cand["district_expected"])
    m = cand[ok].drop_duplicates("house_guid")              # cand уже отсортирован: главный полигон первый
    m["match"] = "address"
    out = h.merge(m[["house_guid", "osm_key", "district", "lon", "lat", "match"]], on="house_guid", how="left")
    # дома ГИС ЖКХ из района нашей зоны, но без пары в OSM (по ОКТМО)
    out["district_by_oktmo"] = out["oktmo"].map(okt)
    out.to_parquet(DATA / "houses_matched.parquet", index=False)

    # --- отчёт по зоне исследования
    districts = set(gpd.read_file(DATA / "districts.gpkg", ignore_geometry=True)["name"])
    zone_okt = {k for k, v in okt.items() if v in districts}
    hz = out[out["oktmo"].isin(zone_okt)]
    mkd = hz[hz["house_type"] == "Многоквартирный"]
    print(f"ОКТМО->район выведено для {len(okt)} кодов, в зоне {len(zone_okt)}")
    print(f"домов ГИС ЖКХ в районах зоны: {len(hz)}, из них МКД {len(mkd)}")
    print(f"МКД с парой в OSM: {mkd['osm_key'].notna().mean():.1%}; "
          f"квартир в сопоставленных МКД: {mkd.loc[mkd.osm_key.notna(), 'n_Жилое'].sum():.0f} "
          f"из {mkd['n_Жилое'].sum():.0f} ({mkd.loc[mkd.osm_key.notna(), 'n_Жилое'].sum() / mkd['n_Жилое'].sum():.1%})")
    bz = gpd.read_file(DATA / "osm_buildings.gpkg", layer="buildings", ignore_geometry=True)
    apt = bz[bz["building"] == "apartments"]
    print(f"зданий OSM building=apartments в зоне: {len(apt)}, получили дом ГИС ЖКХ: "
          f"{apt['osm_key'].isin(out['osm_key']).mean():.1%}")
    print("несопоставленные МКД, примеры:")
    print(mkd[mkd.osm_key.isna()]["address"].sample(12, random_state=0).to_string())


if __name__ == "__main__":
    main()
