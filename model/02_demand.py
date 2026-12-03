### .venv\Scripts\python.exe model\02_demand.py
# P2b. Demand base by building inside TTK: D_i = R_i + KAPPA * W_i (MODEL §1).
# In : data/final/buildings_final.gpkg, layers buildings (OSM polygons) + residential_points (GIS ZhKH houses
#      without an OSM polygon); New Documents/.../данные/ttk.geojson (TTK polygon);
#      New Documents/.../данные/cells_demand.csv (teammates' 50 m hex cells) — comparison only
# Out: model/data/buildings_ttk.parquet (one row per building with D > 0), model/data/demand_by_district.csv,
#      model/data/demand_log.txt
# R base = pop_est_mobile (Rosstat by district x Babkin 2020 mobile-data belt factor, 0.988 for districts
# crossing TTK) — the same variant teammates used (etap4 totals). pop_est (pure Rosstat) kept as R_rosstat.
import os
import numpy as np
import pandas as pd
import geopandas as gpd

ARCH = "New Documents/ДАННЫЕ И МОДЕЛЬ ДЛЯ РЕБЯТ/данные/"
F_BLD = "data/final/buildings_final.gpkg"
F_TTK = ARCH + "ttk.geojson"
F_CELLS = ARCH + "cells_demand.csv"
OUT_DIR = "model/data"
CRS_M = 32637                  # UTM 37N, metres

KAPPA = 0.3                    # worker weight: ~8 of 24 hours near work (MODEL §1)
KAPPA_SENS = [0.15, 0.5]       # robustness, README_исходных_данных.md
ETAP4 = {"R": 978_713, "W": 1_563_980, "D": 1_447_907, "n_D": 13_855}

KEEP = ["district", "oktmo", "is_res", "res_source", "is_apartments", "is_office", "office_src",
        "flats_est", "k", "footprint_m2", "gfa_m2", "floors", "dist_ttk_m", "gkh_nonres", "dgis_orgs",
        "dgis_purpose", "cian_n_sale", "cian_n_rent", "cian_sale_m2_med", "cian_sale2_m2_med",
        "cian_rent_m2_med", "cian_share_apartments"]

os.makedirs(OUT_DIR, exist_ok=True)
log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.append(s)

ttk = gpd.read_file(F_TTK).to_crs(CRS_M).geometry.union_all()
say("TTK area, km2:", round(ttk.area / 1e6, 1))

# ---- OSM polygons ----
b = gpd.read_file(F_BLD, layer="buildings")
say("buildings layer:", len(b), "rows; in_ttk (centroid):", int(b.in_ttk.sum()))
b = b[b.in_ttk].copy()
bm = b.to_crs(CRS_M)
pt = bm.geometry.representative_point()          # always inside the footprint -> snap to graph from here
inside = pt.within(ttk)
say("in_ttk by centroid:", len(b), "| representative point also inside TTK polygon:", int(inside.sum()),
    "(kept by in_ttk flag; disagreements are edge buildings)")
b["bld_id"] = b.osm_key
b["src"] = "osm_polygon"
b["x"], b["y"] = pt.x.values, pt.y.values
p4 = gpd.GeoSeries(pt, crs=CRS_M).to_crs(4326)
b["lon"], b["lat"] = p4.x.values, p4.y.values
b["R"] = b.pop_est_mobile.fillna(0.0)
b["R_rosstat"] = b.pop_est.fillna(0.0)
b["R_strict"] = b.pop_est_strict.fillna(0.0)
b["W"] = b.workers_est.fillna(0.0)
b["W_upper"] = b.workers_upper.fillna(0.0)

# ---- GIS ZhKH points without polygon ----
r = gpd.read_file(F_BLD, layer="residential_points").to_crs(CRS_M)
r_in = r[r.geometry.within(ttk)].copy()
say("residential_points:", len(r), "| inside TTK polygon:", len(r_in),
    "| their R (mobile):", round(r_in.pop_est_mobile.sum()))
r_in["bld_id"] = "gkh:" + r_in.house_guid.astype(str)
r_in["src"] = "gkh_point"
r_in["x"], r_in["y"] = r_in.geometry.x.values, r_in.geometry.y.values
p4 = r_in.geometry.to_crs(4326)
r_in["lon"], r_in["lat"] = p4.x.values, p4.y.values
r_in["R"] = r_in.pop_est_mobile.fillna(0.0)
r_in["R_rosstat"] = r_in.pop_est.fillna(0.0)
r_in["R_strict"] = r_in.pop_est_strict.fillna(0.0)
r_in["W"] = 0.0
r_in["W_upper"] = 0.0
r_in["is_res"] = True
r_in["res_source"] = "gkh_point"

cols = ["bld_id", "src", "lon", "lat", "x", "y", "R", "R_rosstat", "R_strict", "W", "W_upper"]
allb = pd.concat([pd.DataFrame(b[cols + KEEP]),
                  pd.DataFrame(r_in[cols + [c for c in KEEP if c in r_in.columns]])], ignore_index=True)
allb["D"] = allb.R + KAPPA * allb.W
allb["D_rosstat"] = allb.R_rosstat + KAPPA * allb.W
say("check: stored demand_mobile_work == R + 0.3 W (polygons):",
    bool(np.allclose(b.demand_mobile_work.fillna(0).values, (b.R + KAPPA * b.W).values)))

n0 = len(allb)
out = allb[allb.D > 0].copy()
say(f"filter D > 0: {n0} -> {len(out)} (dropped {n0 - len(out)} buildings with no residents and no office workers)")
say("  of kept: osm_polygon", int((out.src == "osm_polygon").sum()), "| gkh_point", int((out.src == "gkh_point").sum()))
say("  R>0:", int((out.R > 0).sum()), "| W>0:", int((out.W > 0).sum()), "| both:", int(((out.R > 0) & (out.W > 0)).sum()))
assert out.bld_id.is_unique and out.district.notna().all()

# ---- totals and check vs etap4 ----
pol = out[out.src == "osm_polygon"]
say("\nTOTALS (D = R + 0.3 W)            ours, polygons only | ours, + gkh points | etap4")
for k, v in [("R", "R"), ("W", "W"), ("D", "D")]:
    say(f"  {k:<3} {pol[v].sum():>14,.0f} {out[v].sum():>18,.0f} {ETAP4[k]:>10,}")
say(f"  n(D>0) {len(pol):>11,} {len(out):>18,} {ETAP4['n_D']:>10,}")
say("  R (pure Rosstat, pop_est):", f"{out.R_rosstat.sum():,.0f}", "| R strict:", f"{out.R_strict.sum():,.0f}",
    "| W upper:", f"{out.W_upper.sum():,.0f}")
say("  share of D from workers:", round(KAPPA * out.W.sum() / out.D.sum(), 3))
for kk in KAPPA_SENS:
    say(f"  kappa={kk}: D = {(out.R + kk * out.W).sum():,.0f}")

# ---- teammates' 50 m cells (comparison only) ----
c = pd.read_csv(F_CELLS, usecols=["district", "R", "W", "D"])
say("\ncells_demand.csv:", len(c), "cells, D>0:", int((c.D > 0).sum()),
    "| R", f"{c.R.sum():,.0f}", "W", f"{c.W.sum():,.0f}", "D", f"{c.D.sum():,.0f}")
cd = c.groupby("district")[["R", "W", "D"]].sum()

# ---- by district ----
dd = out.groupby("district").agg(n_bld=("bld_id", "size"), R=("R", "sum"), W=("W", "sum"), D=("D", "sum"),
                                 R_rosstat=("R_rosstat", "sum"))
dd["share_D"] = dd.D / dd.D.sum()
dd["share_R"] = dd.R / dd.R.sum()
dd = dd.join(cd.add_suffix("_cells"), how="left")
dd["R_cells_minus_ours"] = dd.R_cells - dd.R
dd = dd.sort_values("D", ascending=False)
say("\nBY DISTRICT (", len(dd), "districts )")
say(dd[["n_bld", "R", "W", "D", "share_D", "R_cells_minus_ours"]].round(3).to_string())

out.to_parquet(f"{OUT_DIR}/buildings_ttk.parquet", index=False)
dd.reset_index().to_csv(f"{OUT_DIR}/demand_by_district.csv", index=False, encoding="utf-8-sig")
with open(f"{OUT_DIR}/demand_log.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(log) + "\n")
say("\nwritten:", f"{OUT_DIR}/buildings_ttk.parquet", len(out), "rows;", f"{OUT_DIR}/demand_by_district.csv")
