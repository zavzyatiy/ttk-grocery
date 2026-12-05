### .venv\Scripts\python.exe model\01_stores.py
# P2a. Unified store registry for the model.
# In : data/final/stores_final.csv (2 254 zone stores, 548 in TTK) — base
#      New Documents/stores.ttk.csv (563, teammates) — reconciled only (D6)
#      ARCH/данные/store_area_cost.csv, area_sources_check.csv — area anchors, OSM contours
#      New Documents/retail_rent_23_districts.xlsx — r_d;  data/districts.gpkg — district polygons
#      data/financials/rev_per_store_params.csv — revenue per store by format
#      model/data/km_small_formats.csv — REC3: density-priced Eurospar / Express / Select / Азбука daily
# Out: model/data/stores.csv, model/data/stores_reconcile_563.csv, model/data/stores_log.txt
import os
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import cKDTree

ARCH = "New Documents/ДАННЫЕ И МОДЕЛЬ ДЛЯ РЕБЯТ/данные/"
F_STORES = "data/final/stores_final.csv"
F_TEAM563 = "New Documents/stores.ttk.csv"
F_AREA_TEAM = ARCH + "store_area_cost.csv"
F_AREA_ANCHOR = ARCH + "area_sources_check.csv"
F_RENT = "New Documents/retail_rent_23_districts.xlsx"
F_DISTRICTS = "data/districts.gpkg"
F_REV = "data/financials/rev_per_store_params.csv"
OUT_DIR = "model/data"

# not shops: same 4 rows that 16_concentration.py drops (2 254 -> 2 250)
NON_STORE_NAMES = ["цветочная студия", "ЖСК Магнолия", "автодром", "даркстор"]
TOTAL_TO_TRADE = 1.38          # total / trade area, teammates' factor (X5 IR)
EXPRESS_TRADE_M2 = 200.0       # SPAR International: SPAR Express sales area 100-300 m2 -> midpoint
SELECT_TOTAL_M2 = 300.0        # REC3 (owner 04.12, KM K4): Перекрёсток Select total area, was the chain anchor 1 550
F_KM_SMALL = "model/data/km_small_formats.csv"   # REC3: density-priced formats (14e_km_small_formats.py, owner 04.12)
VV_OFFLINE_SHARE = 0.47       # owner 2026-11-29: ~53 % of VkusVill revenue is online
MATCH_M = 40.0                 # teammates' 563 -> ours: same chain, nearest within 40 m

SEGMENT = {"Пятёрочка": "L", "Магнит": "L", "Дикси": "L",
           "Перекрёсток": "M", "Eurospar / Spar": "M", "Супер Лента": "M", "Магнолия": "M",
           "ВкусВилл": "H", "Азбука вкуса": "H", "Азбука daily": "H", "Фасоль": None}
OWNER = {"Пятёрочка": "X5", "Перекрёсток": "X5", "Магнит": "Магнит", "Дикси": "Магнит",
         "Азбука вкуса": "Магнит", "Азбука daily": "Магнит", "ВкусВилл": "ВкусВилл",
         "Магнолия": "Магнолия", "Eurospar / Spar": "Сладкая жизнь", "Супер Лента": "Лента",
         "Фасоль": "Фасоль (франчайзи)"}

os.makedirs(OUT_DIR, exist_ok=True)
log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.append(s)

# ---------------------------------------------------------------- base
s = pd.read_csv(F_STORES, dtype=str)
s = s[["ID", "Сеть", "Название", "Адрес", "Широта", "Долгота", "in_ttk", "dist_ttk_edge_m"]].copy()
s.columns = ["id", "chain", "name", "address", "lat", "lon", "in_ttk", "dist_ttk_edge_m"]
s["lat"] = s.lat.astype(float); s["lon"] = s.lon.astype(float); s["in_ttk"] = s.in_ttk == "True"
say(f"base {F_STORES}: {len(s)} rows, in TTK {s.in_ttk.sum()}")
drop = s.name.fillna("").str.contains("|".join(NON_STORE_NAMES))
say(f"drop non-stores: {drop.sum()} rows (in TTK {(drop & s.in_ttk).sum()}):",
    "; ".join(s[drop].name + " @ " + s[drop].address.fillna("?")))
s = s[~drop].reset_index(drop=True)
say(f"after filter: {len(s)}, in TTK {s.in_ttk.sum()}")

# format inside chain (from the 2GIS card name)
nm = s.name.fillna("")
s["format"] = s.chain
s.loc[nm.str.startswith("Eurospar Express"), "format"] = "Eurospar Express"
s.loc[s.chain.eq("Eurospar / Spar") & ~nm.str.startswith("Eurospar Express"), "format"] = "Eurospar"
s.loc[nm.str.startswith("Select Перекрёсток"), "format"] = "Перекрёсток Select"
s["segment"] = s.chain.map(SEGMENT)
s["owner_group"] = s.chain.map(OWNER)
s["flags"] = ""
def flag(mask, text):
    s.loc[mask, "flags"] = (s.loc[mask, "flags"] + ";" + text).str.strip(";")
flag(s.segment.isna(), "segment_NA_fasol")
flag(nm.str.contains("#Налету"), "kiosk_format")

# ---------------------------------------------------------------- district + rent
d = gpd.read_file(F_DISTRICTS)[["name", "touches_ttk", "geometry"]]
g = gpd.GeoDataFrame(s[["id"]], geometry=gpd.points_from_xy(s.lon, s.lat), crs=4326)
j = gpd.sjoin(g, d, how="left", predicate="within")
j = j[~j.index.duplicated()]
s["district"] = j["name"].values
say(f"district by polygon: matched {s.district.notna().sum()} / {len(s)}")
def dkey(x):
    if pd.isna(x): return None
    return x.replace("район", "").strip().replace("ё", "е")
r = pd.read_excel(F_RENT).iloc[:, :5]
r.columns = ["district_raw", "okrug", "rent_y", "rent_m", "n_lots"]
r = r[pd.to_numeric(r.rent_m, errors="coerce").notna()].copy()
r["key"] = r.district_raw.map(dkey)
say(f"rent table {F_RENT}: {len(r)} districts")
s["dkey"] = s.district.map(dkey)
s = s.merge(r[["key", "rent_m", "n_lots"]].rename(columns={"key": "dkey", "rent_m": "r_d"}), on="dkey", how="left")
ttk_keys = set(d[d.touches_ttk].name.map(dkey))
med = float(r[r.key.isin(ttk_keys)].rent_m.median())
s["r_src"] = np.where(s.r_d.notna(), "район (akgrnm.ru 01.10.2026)", "медиана районов ТТК")
miss = s.r_d.isna()
say(f"rent: by district {(~miss).sum()}, filled with TTK median {med:.0f} rub/m2/mo: {miss.sum()} "
    f"(in TTK {(miss & s.in_ttk).sum()}: {sorted(s[miss & s.in_ttk].district.fillna('NA').unique())})")
s["r_d"] = s.r_d.fillna(med).astype(float)

# ---------------------------------------------------------------- area
a = pd.read_csv(F_AREA_ANCHOR, dtype=str)
anchor = dict(zip(a["Сеть"], a["принято_м2"].astype(float)))
anchor_src = dict(zip(a["Сеть"], a["источник"]))
s["area_m2"] = s.chain.map(anchor)
s["area_src"] = "якорь сети: " + s.chain.map(anchor_src)
ex = s.format.eq("Eurospar Express")
s.loc[ex, "area_m2"] = round(EXPRESS_TRADE_M2 * TOTAL_TO_TRADE, -1)
s.loc[ex, "area_src"] = f"якорь формата: SPAR Express торг. 100-300 м² (SPAR Int.), {EXPRESS_TRADE_M2:.0f} x {TOTAL_TO_TRADE}"
# REC4 (owner 04.12, CRIT_p30 s.2): area_m2 (rent F, CIAN filter, tab:players) is TOTAL area for every format. The
# anchors of Eurospar (торг. 1 000) and Азбука daily (200) are SELLING -> x 1.38, rounded to 10 as Express. Only
# anchor rows: OSM shop contours (applied below) are polygon footprints = total area, kept as they are.
# Revenue of these formats stays density x SELLING area (km_small_formats.csv), it does not use area_m2.
for f_ in ["Eurospar", "Азбука daily"]:
    m_ = s.format.eq(f_)
    a_ = float(s.loc[m_, "area_m2"].iloc[0])
    s.loc[m_, "area_m2"] = round(a_ * TOTAL_TO_TRADE, -1)
    s.loc[m_, "area_src"] = s.loc[m_, "area_src"] + f" (торг.) x {TOTAL_TO_TRADE} = общая (REC4)"
    say(f"REC4 total area {f_}: anchor {a_:.0f} selling -> {round(a_ * TOTAL_TO_TRADE, -1):.0f} total, {m_.sum()} stores")
# OSM shop contours collected by teammates (in TTK only); keep only if the contour's name is this chain
t = pd.read_csv(F_AREA_TEAM, dtype=str)
t = t[t.gold_area.notna()][["ID", "Сеть", "gold_area", "gold_name"]]
t["ok"] = [str(gn).lower().replace("ё", "е")[:5] in ch.lower().replace("ё", "е") for gn, ch in zip(t.gold_name, t["Сеть"])]
say(f"OSM contours from teammates: {len(t)}; name matches chain {t.ok.sum()}; rejected:",
    "; ".join(t[~t.ok]["Сеть"] + " got contour '" + t[~t.ok].gold_name.fillna("no name") + "'"))
t_ok = t[t.ok | t.gold_name.isna()]
m = s.id.isin(t_ok.ID)
say(f"OSM contours joined by ID: {m.sum()} (of {len(t_ok)} accepted)")
s = s.merge(t_ok[["ID", "gold_area", "gold_name"]].rename(columns={"ID": "id"}), on="id", how="left")
use = s.gold_area.notna()
s.loc[use, "area_m2"] = s.loc[use, "gold_area"].astype(float).round(0)
s.loc[use, "area_src"] = "OSM-контур магазина"
flag(use & s.gold_name.isna(), "osm_contour_no_name")
s = s.drop(columns=["gold_area", "gold_name"])
# REC3 (owner 04.12, KM K4): Перекрёсток Select is a small format ("до 400 кв. м", retail.ru / X5), not a 1 112 m2
# Перекрёсток -> total area 300 m2 (selling ~220) for all its stores (none has an OSM contour)
sel = s.format.eq("Перекрёсток Select")
s.loc[sel, "area_m2"] = SELECT_TOTAL_M2
s.loc[sel, "area_src"] = f"якорь формата: Select общ. ~{SELECT_TOTAL_M2:.0f} м² (торг. ~220; retail.ru, X5; KM K4)"
s["F_month"] = (s.area_m2 * s.r_d).round(0)

# ---------------------------------------------------------------- revenue per store by format
v = pd.read_csv(F_REV, dtype=str)
rev = dict(zip(v.chain, v.rev_per_store_bn.astype(float) * 1000))   # mln rub / year, no VAT
rsrc = dict(zip(v.chain, v.source))
s["rev_year_mln"] = s.chain.map(rev)
s["rev_src"] = s.chain.map(rsrc)
s.loc[ex, "rev_year_mln"] = rev["Перекрёсток"]
s.loc[ex, "rev_src"] = "Eurospar Express приравнен к Перекрёстку (data/financials/README)"
vv = s.chain.eq("ВкусВилл")
s.loc[vv, "rev_year_mln"] = rev["ВкусВилл"] * VV_OFFLINE_SHARE
s.loc[vv, "rev_src"] = f"РСБУ АО ВкусВилл 2025 / магазины x {VV_OFFLINE_SHARE} (только офлайн, решение владельца)"
flag(s.chain.eq("Фасоль"), "rev_placeholder_magnit")
# REC3 (owner 04.12, KM K4/K5, ES option A): Eurospar and the small formats are priced by sales density, not by the
# chain average per store: Moscow revenue = density (rub/selling m2/yr excl. VAT) x offline share x k x selling m2
# (model/14e_km_small_formats.py -> model/data/km_small_formats.csv, rev_mln). stores.csv keeps the chain-average level
# (Moscow coefficient k is applied later, 11_c0.py) -> rev_year_mln = rev_mln / k, so k is applied exactly once.
km = pd.read_csv(F_KM_SMALL).assign(format=lambda d: d.format.str.replace(" (ES option A)", "", regex=False))
for _, r_ in km.iterrows():
    m_ = s.format.eq(r_.format)
    s.loc[m_, "rev_year_mln"] = r_.rev_mln / r_.k
    s.loc[m_, "rev_src"] = (f"плотность продаж x доля офлайн {r_.offline:g} x торг. {r_.selling_m2:.0f} м² "
                            f"(= {r_.rev_mln:.1f} млн с k {r_.k:g}; KM K4, km_small_formats.csv)")
    say(f"REC3 density pricing {r_.format}: {m_.sum()} stores, rev/store {r_.rev_mln:.1f} mln incl. k {r_.k:g} "
        f"-> rev_year_mln {r_.rev_mln / r_.k:.1f} (was {r_.old_rev_mln:.1f})")
s["rev_month"] = (s.rev_year_mln * 1e6 / 12).round(0)
s["rev_year_mln"] = s.rev_year_mln.round(1)

cols = ["id", "chain", "format", "segment", "owner_group", "name", "address", "lat", "lon", "in_ttk",
        "dist_ttk_edge_m", "district", "r_d", "r_src", "area_m2", "area_src", "F_month",
        "rev_year_mln", "rev_month", "rev_src", "flags"]
s = s[cols].sort_values(["in_ttk", "segment", "chain", "address"], ascending=[False, True, True, True])
s.to_csv(f"{OUT_DIR}/stores.csv", index=False, encoding="utf-8")
say(f"written {OUT_DIR}/stores.csv: {len(s)} rows, in TTK {s.in_ttk.sum()}")

# ---------------------------------------------------------------- VERIFY
T = s[s.in_ttk]
say("\nTTK stores by chain / format / segment:")
say(T.groupby(["segment", "chain", "format"], dropna=False).agg(
    n=("id", "size"), area=("area_m2", "median"), F_med=("F_month", "median"),
    rev_y=("rev_year_mln", "median")).to_string())
ETAP4_T12 = {"Пятёрочка": 103, "Магнит+Дикси": 79, "Магнолия": 78, "Перекрёсток": 38, "Eurospar / Spar": 29,
             "Супер Лента": 9, "ВкусВилл": 139, "Азбука вкуса+daily": 63}
RES_T6 = {"Фасоль": 10, "Азбука вкуса+daily": 63, "ВкусВилл": 139, "Магнолия": 78, "Дикси": 49, "Магнит": 30,
          "Пятёрочка": 103, "Eurospar / Spar": 29, "Супер Лента": 9, "Перекрёсток": 38}
cnt = T.chain.value_counts().to_dict()
def ours(k): return sum(cnt.get(c, 0) for c in k.replace("Азбука вкуса+daily", "Азбука вкуса+Азбука daily").split("+"))
for nm_, tab in [("etap4 table 12", ETAP4_T12), ("research table 6", RES_T6)]:
    bad = [f"{k}: ours {ours(k)} vs {v_}" for k, v_ in tab.items() if ours(k) != v_]
    say(f"{nm_}: {'all match' if not bad else bad}")

# teammates' 563 (sup_data.xlsx) -> ours
o = pd.read_csv(F_TEAM563, dtype=str)
def xy(df):
    return np.c_[(df["lon"].values - 37.62) * 111320 * np.cos(np.radians(55.75)), (df["lat"].values - 55.75) * 110540]
o = o.rename(columns={"Широта": "lat", "Долгота": "lon"}); o["lat"] = o.lat.astype(float); o["lon"] = o.lon.astype(float)
rows = []
for ch, a_ in o.groupby("Сеть"):
    b_ = s[s.chain == ch]
    dist, ix = cKDTree(xy(b_)).query(xy(a_))
    for k in range(len(a_)):
        rows.append(dict(team_row=a_.index[k], chain=ch, team_id_float=a_.ID.iloc[k], team_address=a_["Адрес"].iloc[k],
                         d_m=round(dist[k], 1), our_id=b_.id.iloc[ix[k]], our_address=b_.address.iloc[ix[k]],
                         our_in_ttk=b_.in_ttk.iloc[ix[k]]))
rc = pd.DataFrame(rows)
rc["status"] = np.where(rc.d_m <= MATCH_M, "matched", "not_in_ours")
rc = rc.astype({"our_in_ttk": object})
rc.loc[rc.status.eq("not_in_ours"), ["our_id", "our_address", "our_in_ttk"]] = None   # nearest is a different store
mt = rc.status.eq("matched")
dup = mt & rc[mt].sort_values("d_m").duplicated("our_id", keep="first").reindex(rc.index, fill_value=False)
rc.loc[dup, "status"] = "duplicate_card"
rc.loc[rc.team_address.eq("Доброслободская улица, 3") & rc.chain.eq("Магнолия"), "status"] = "not_a_store(dance club in 2GIS raw)"
rc.to_csv(f"{OUT_DIR}/stores_reconcile_563.csv", index=False, encoding="utf-8")
say(f"\nteammates' 563 vs ours: {rc.status.value_counts().to_dict()}")
say("by chain:\n" + rc.groupby(["chain", "status"]).size().unstack(fill_value=0).to_string())
say("ours in TTK absent from 563:", (~T.id.isin(rc[rc.status == "matched"].our_id)).sum())
say("teammates' ID exactly equal to ours (float precision loss):", rc.team_id_float.isin(s.id).sum(), "of", len(rc))

# F vs teammates' F_month (TTK)
tf = pd.read_csv(F_AREA_TEAM, dtype=str)[["ID", "F_month", "district"]].rename(columns={"ID": "id", "F_month": "F_team", "district": "d_team"})
c = T.merge(tf, on="id", how="left")
say(f"F join to store_area_cost by ID: {c.F_team.notna().sum()} / {len(T)}")
c["ratio"] = c.F_month / c.F_team.astype(float)
say(f"district differs from teammates': {(c.district != c.d_team).sum()}")
say("F ours / F teammates, by chain (median, min, max):\n" + c.groupby("chain").ratio.agg(["median", "min", "max"]).round(2).to_string())
say(f"TTK totals: F {T.F_month.sum()/1e6:.1f} mln rub/mo, revenue {T.rev_month.sum()/1e6:.1f} mln rub/mo")
open(f"{OUT_DIR}/stores_log.txt", "w", encoding="utf-8").write("\n".join(log) + "\n")
