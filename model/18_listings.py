### .venv\Scripts\python.exe model\18_listings.py
# P7c step 8. Cian commercial rent listings (17_cian_commercial.py, office_type 2 retail + 5 free-purpose) ->
# model/data/p7_listings.csv: dedupe by id, in-TTK flag (ARCH ttk.geojson), district by polygon, rate ₽/m²/month
# as listed and net of VAT, area; every filter counted. District medians vs akgrnm.ru offer rates
# (New Documents/retail_rent_23_districts.xlsx) -> p7_listings_district.csv. Log -> p7_listings_log.txt.
# Rates are ASKING prices (both sources), not contract rents.
import json
import numpy as np
import pandas as pd
import geopandas as gpd

F_OFFERS = "data/cian_commercial/offers.jsonl"
F_DISTRICTS = "data/districts.gpkg"
F_TTK = "New Documents/ДАННЫЕ И МОДЕЛЬ ДЛЯ РЕБЯТ/данные/ttk.geojson"
F_AKGRNM = "New Documents/retail_rent_23_districts.xlsx"
OUT = "model/data/p7_listings.csv"
OUT_D = "model/data/p7_listings_district.csv"
LOG = "model/data/p7_listings_log.txt"
RATE_LO, RATE_HI = 500, 50_000     # ₽/m²/month outside this = flag rate_outlier (kept, not dropped)
AREA_MIN = 10                      # m²: smaller = kiosk / shelf space, dropped
STREET_FLOORS = (-1, 0, 1)         # basement/socle/ground: a grocery-usable floor (flag only)

lines = []
def say(s):
    print(s)
    lines.append(s)

raw = [json.loads(l) for l in open(F_OFFERS, encoding="utf-8")]
d = pd.DataFrame(raw)
d["id"] = d["id"].astype("int64").astype(str)
say(f"raw rows {len(d)} (offers.jsonl)")
n = len(d); d = d.drop_duplicates("id"); say(f"dedupe by id: {n} -> {len(d)}")
n = len(d); d = d[d.lat.notna() & d.lng.notna()]; say(f"has coordinates: {n} -> {len(d)}")
n = len(d); d = d[(d.total_area > 0) & (d.price_month > 0)]; say(f"area>0 and price>0: {n} -> {len(d)}")
n = len(d); d = d[d.currency.fillna("rur") == "rur"]; say(f"currency rur: {n} -> {len(d)}")
n = len(d); d = d[d.lease_term.fillna("longTerm") == "longTerm"]; say(f"long-term lease: {n} -> {len(d)}")
n = len(d); d = d[d.total_area >= AREA_MIN]; say(f"area >= {AREA_MIN} m2: {n} -> {len(d)}")

d["rate_listed"] = d.price_month / d.total_area
vat = np.where(d.vat_type.eq("included"), 1 + d.vat_rate.fillna(22) / 100, 1.0)
d["rate_novat"] = d.rate_listed / vat
d["rate_outlier"] = ~d.rate_listed.between(RATE_LO, RATE_HI)
d["street_level"] = d.floor.isin(STREET_FLOORS) | (d.floor_from.fillna(9) <= 1)
d["retail_spec"] = d.spec_types.apply(lambda x: isinstance(x, list) and any(
    s in ("products", "shop", "streetRetail", "trading", "shoppingFloorSpace") for s in x))

g = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d.lng, d.lat), crs=4326)
ttk = gpd.read_file(F_TTK).to_crs(4326).geometry.union_all()
g["in_ttk"] = g.within(ttk)
dist = gpd.read_file(F_DISTRICTS)[["name", "geometry"]].rename(columns={"name": "district_geo"})
g = gpd.sjoin(g, dist, how="left", predicate="within").drop(columns="index_right")
g = g[~g.index.duplicated()]
say(f"in TTK {int(g.in_ttk.sum())}, outside {int((~g.in_ttk).sum())}; query district != polygon district "
    f"{int((g.district != g.district_geo).sum())}")
say(f"rate_outlier (outside {RATE_LO}-{RATE_HI}) {int(g.rate_outlier.sum())}; street_level {int(g.street_level.sum())}; "
    f"retail specialty {int(g.retail_spec.sum())}; VAT included {int(g.vat_type.eq('included').sum())}")

cols = ["id", "district", "district_geo", "in_ttk", "lat", "lng", "address", "office_type", "total_area", "min_area",
        "rent_by_parts", "price_month", "rate_listed", "rate_novat", "vat_type", "vat_rate", "utilities_included",
        "rate_outlier", "floor", "floors", "street_level", "building_type", "building_class", "lease_type",
        "retail_spec", "added_ts", "url", "scraped"]
g[cols].to_csv(OUT, index=False, encoding="utf-8")
say(f"-> {OUT} ({len(g)} rows)")

# district medians (all listings of the district, in and out of TTK) vs akgrnm.ru
ok = g[~g.rate_outlier]
md = ok.groupby("district").agg(n=("id", "size"), n_in_ttk=("in_ttk", "sum"),
                                 area_med=("total_area", "median"),
                                 rate_med=("rate_listed", "median"), rate_novat_med=("rate_novat", "median"),
                                 rate_q25=("rate_listed", lambda x: x.quantile(.25)),
                                 rate_q75=("rate_listed", lambda x: x.quantile(.75))).reset_index()
ak = pd.read_excel(F_AKGRNM)
ak["key"] = ak["Район"].str.lower().str.replace("ё", "е").str.strip()
md["key"] = md.district.str.lower().str.replace("ё", "е").str.replace("район", "").str.strip()
md = md.merge(ak[["key", "₽/м²/мес.", "Лотов"]].rename(columns={"₽/м²/мес.": "akgrnm_rate", "Лотов": "akgrnm_n"}),
              on="key", how="left").drop(columns="key")
md["ratio"] = md.rate_med / md.akgrnm_rate
md.round(1).to_csv(OUT_D, index=False, encoding="utf-8")
say(f"-> {OUT_D}; akgrnm matched {int(md.akgrnm_rate.notna().sum())}/{len(md)}; "
    f"Spearman cian vs akgrnm {md.rate_med.corr(md.akgrnm_rate, method='spearman'):.2f}; "
    f"median ratio {md.ratio.median():.2f}")
say(md[["district", "n", "n_in_ttk", "rate_med", "akgrnm_rate", "ratio"]].round(2).to_string(index=False))
open(LOG, "w", encoding="utf-8").write("\n".join(lines) + "\n")
