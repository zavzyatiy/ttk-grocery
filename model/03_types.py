### .venv\Scripts\python.exe model\03_types.py
# P2c. Living-cost scale and consumer-type shares by district (MODEL §3).
# Scale = housing cost, RUB per m2 per month. Rent offers enter directly; sale offers -> imputed rent =
# price/m2 * gross monthly yield (rent/price), yield estimated on TTK buildings that have both.
# Building value = mix of its rent median and imputed-rent median, weight of rent = renter share.
# Buildings without offers -> median of K nearest valued residential buildings (<= RADIUS), else district.
# Terciles over PEOPLE (weight = residents R of the building), common for TTK -> shares p, q, h per district.
# In : data/cian_offers_clean.parquet (offers bound to OSM buildings via osm_key),
#      model/data/buildings_ttk.parquet (P2b), New Documents/district_cutoff_shares.csv (teammates, comparison)
# Out: model/data/building_cost.parquet, model/data/type_shares.csv, model/data/type_shares_variants.csv,
#      model/data/types_log.txt
import os, sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.stdout.reconfigure(encoding="utf-8")
F_CIAN = "data/cian_offers_clean.parquet"
F_BLD = "model/data/buildings_ttk.parquet"
F_TEAM = "New Documents/district_cutoff_shares.csv"
OUT_DIR = "model/data"

RENTER_SHARE = 0.15        # Moscow, share living in rented housing: ВЦИОМ 10.2026 (Moscow & SPb 15 %)
RENTER_SENS = [0.08, 0.30] # 0.08 = Lenta 2022 survey; 0.30 = upper stress value
K_NN = 5                   # neighbours for imputation
RADIUS = 700.0             # m, max distance to a neighbour
MIN_BLD_YIELD_DISTRICT = 10  # district-specific yield only if >= this many buildings with both deals
TEAM_CUTS = (2167, 2923)   # teammates' rent-only cutoffs, RUB/m2/month (research §6)

log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.append(s)

def wq(x, w, qs):
    """weighted quantiles (step: smallest x with cumulative weight share >= q)"""
    o = np.argsort(x); x, w = np.asarray(x)[o], np.asarray(w)[o]
    cw = np.cumsum(w) / w.sum()
    return [x[np.searchsorted(cw, q)] for q in qs]

# ---- offers ----
c = pd.read_parquet(F_CIAN)
b = pd.read_parquet(F_BLD)
say("Cian offers, all:", len(c), c.deal.value_counts().to_dict())
c = c[c.osm_key.notna()]
say("bound to an OSM building:", len(c))
c = c[c.osm_key.isin(b.bld_id)]
say("in TTK buildings with D>0 (P2b):", len(c), c.deal.value_counts().to_dict())
n0 = len(c); c = c[~((c.deal == "rent") & (c.lease_term == "fewMonths"))]
say("drop short-term rent (fewMonths):", n0 - len(c), "->", len(c))
c = c[c.price_m2 > 0]
c["is_rent"] = c.deal == "rent"
say("kept:", len(c), "rent", int(c.is_rent.sum()), "sale", int((~c.is_rent).sum()),
    "| sale of new buildings:", int((c.category == "newBuildingFlatSale").sum()))

# ---- per building medians ----
g = c.groupby(["osm_key", "is_rent"]).price_m2.agg(["median", "size"]).unstack("is_rent")
g.columns = [f"{s}_{'rent' if r else 'sale'}" for s, r in g.columns]
g = g.rename(columns={"median_rent": "rent_m2", "median_sale": "sale_m2", "size_rent": "n_rent",
                      "size_sale": "n_sale"})
g[["n_rent", "n_sale"]] = g[["n_rent", "n_sale"]].fillna(0).astype(int)
bb = b[["bld_id", "x", "y", "R", "D", "district"]].merge(g, left_on="bld_id", right_index=True, how="left")
bb[["n_rent", "n_sale"]] = bb[["n_rent", "n_sale"]].fillna(0).astype(int)

# ---- yield (monthly rent / price per m2) ----
both = bb[(bb.n_rent > 0) & (bb.n_sale > 0)].copy()
both["yld"] = both.rent_m2 / both.sale_m2
Y = both.yld.median()
say(f"buildings with both rent and sale: {len(both)}; yield median {Y*100:.3f} %/month = {Y*1200:.2f} %/year;"
    f" IQR {both.yld.quantile(.25)*1200:.2f}-{both.yld.quantile(.75)*1200:.2f} %/year")
say("  check, ratio of TTK medians rent/sale over all offers:",
    round(c[c.is_rent].price_m2.median() / c[~c.is_rent].price_m2.median() * 1200, 2), "%/year")
yd = both.groupby("district").yld.agg(["median", "size"])
yd["use"] = np.where(yd["size"] >= MIN_BLD_YIELD_DISTRICT, yd["median"], Y)
say("district yields, %/year (n buildings):",
    {k: f"{v*1200:.2f} ({n})" for k, v, n in zip(yd.index, yd["median"], yd["size"])})

def building_value(bb, yld, renter):
    """yld: scalar or Series per row; renter: scalar or Series per row"""
    imp = bb.sale_m2 * yld
    v = renter * bb.rent_m2 + (1 - renter) * imp
    v = v.where(bb.n_rent.gt(0) & bb.n_sale.gt(0), bb.rent_m2.fillna(imp))
    return v

def impute(bb, v):
    """residential buildings without own value -> median of K nearest valued residential buildings"""
    res = bb.R > 0
    have = res & v.notna()
    tree = cKDTree(bb.loc[have, ["x", "y"]].values)
    vals = v[have].values
    need = res & v.isna()
    d, j = tree.query(bb.loc[need, ["x", "y"]].values, k=K_NN, distance_upper_bound=RADIUS)
    ok = np.isfinite(d)
    nn = np.array([np.median(vals[j[i][ok[i]]]) if ok[i].any() else np.nan for i in range(len(j))])
    out = v.copy(); src = pd.Series(np.where(have, "own", None), index=bb.index, dtype=object)
    out[need] = nn; src[need] = np.where(np.isnan(nn), None, "knn")
    dmed = out[have].groupby(bb.district[have]).median()
    left = res & out.isna()
    if left.any():
        out[left] = bb.district[left].map(dmed).astype(float).values; src[left] = "district"
    return out, src

def shares(bb, v, cuts):
    r = bb[bb.R > 0]
    t = np.where(v[r.index] < cuts[0], "L", np.where(v[r.index] < cuts[1], "M", "H"))
    s = pd.crosstab(r.district, t, values=r.R, aggfunc="sum").fillna(0)
    s = s.reindex(columns=["L", "M", "H"], fill_value=0)
    return s.div(s.sum(axis=1), axis=0)

variants = {}
def run(name, v_own, note):
    v, src = impute(bb, v_own)
    r = bb.R > 0
    cuts = wq(v[r].values, bb.R[r].values, [1 / 3, 2 / 3])
    sh = shares(bb, v, cuts)
    variants[name] = dict(v=v, src=src, cuts=cuts, sh=sh, note=note)
    say(f"[{name}] cutoffs {cuts[0]:.0f} / {cuts[1]:.0f} RUB/m2/month — {note}")
    return v, src

# ---- variants ----
renter_proxy = (bb.n_rent / (bb.n_rent + bb.n_sale)).where(bb.n_rent + bb.n_sale > 0)
yld_d = bb.district.map(yd["use"]).fillna(Y)
v_base, src_base = run("base", building_value(bb, Y, RENTER_SHARE), f"rent+sale, TTK yield, renter {RENTER_SHARE}")
for rs in RENTER_SENS:
    run(f"renter_{rs}", building_value(bb, Y, rs), f"renter share {rs}")
run("renter_bld_proxy", building_value(bb, Y, renter_proxy), "renter share = rent offers / all offers of building")
run("yield_district", building_value(bb, yld_d, RENTER_SHARE), f"district yield if >= {MIN_BLD_YIELD_DISTRICT} bld")
run("rent_only_people", bb.rent_m2.where(bb.n_rent > 0), "rent offers only, weighted by people")

# teammates' replica: rent offers only, offer-weighted terciles (no people, no buildings)
rc = c[c.is_rent]
cuts_t = list(np.quantile(rc.price_m2, [1 / 3, 2 / 3]))
say(f"[rent_only_offers] cutoffs {cuts_t[0]:.0f} / {cuts_t[1]:.0f} — teammates' method on our offers "
    f"({len(rc)} rent offers); teammates' {TEAM_CUTS[0]} / {TEAM_CUTS[1]} on 3 841 offers")

# ---- imputation stats (base) ----
r = bb.R > 0
for s in ["own", "knn", "district"]:
    m = r & (src_base == s)
    say(f"base, residential buildings by value source {s}: {m.sum()} bld, R {bb.R[m].sum():.0f} "
        f"({bb.R[m].sum() / bb.R[r].sum() * 100:.1f} %)")
say("residential buildings with own value: rent only", int((r & (bb.n_rent > 0) & (bb.n_sale == 0)).sum()),
    "| sale only", int((r & (bb.n_rent == 0) & (bb.n_sale > 0)).sum()),
    "| both", int((r & (bb.n_rent > 0) & (bb.n_sale > 0)).sum()))

# ---- outputs ----
out = bb[["bld_id", "district", "R", "D", "n_rent", "n_sale", "rent_m2", "sale_m2"]].copy()
out["value_own"] = building_value(bb, Y, RENTER_SHARE)
out["value"] = v_base; out["value_src"] = src_base
cb = variants["base"]["cuts"]
out["type"] = np.where(out.R > 0, np.where(v_base < cb[0], "L", np.where(v_base < cb[1], "M", "H")), None)
out.to_parquet(f"{OUT_DIR}/building_cost.parquet", index=False)

team = pd.read_csv(F_TEAM).set_index("district")
sb = variants["base"]["sh"]; sro = variants["rent_only_people"]["sh"]
dist = b.groupby("district").agg(R=("R", "sum"), D=("D", "sum"))
ts = dist.join(sb.add_prefix("p_")).join(sro.add_prefix("rentonly_"))
ts = ts.join(variants["yield_district"]["sh"].add_prefix("ydist_"))
ts = ts.join(team[["share_low", "share_mid", "share_high", "n"]].rename(columns=lambda s: "team_" + s))
nores = ts.p_L.isna()
ts.loc[nores, ["p_L", "p_M", "p_H"]] = 1 / 3
ts["fallback"] = np.where(nores, "no residents -> TTK 1/3", np.where(ts.R < 5000, "R<5000: unstable", ""))
ts["n_bld_res"] = bb[r].groupby("district").size()
ts["n_bld_own"] = bb[r & (src_base == "own")].groupby("district").size()
ts["n_offers"] = c.merge(b[["bld_id", "district"]], left_on="osm_key", right_on="bld_id").groupby("district_y").size()
ts["dL_vs_team"] = ts.p_L - ts.team_share_low
ts["dH_vs_team"] = ts.p_H - ts.team_share_high
ts = ts.sort_values("p_H", ascending=False).round(4)
ts.reset_index().to_csv(f"{OUT_DIR}/type_shares.csv", index=False, encoding="utf-8")
say("fallback / unstable districts:", ts.fallback[ts.fallback != ""].to_dict())
say("D-weighted TTK shares (base):", (ts[["p_L", "p_M", "p_H"]].mul(ts.D, axis=0).sum() / ts.D.sum()).round(3).to_dict())

rows = []
for k, vv in variants.items():
    for d, s in vv["sh"].iterrows():
        rows.append(dict(variant=k, district=d, L=s.L, M=s.M, H=s.H, cut1=vv["cuts"][0], cut2=vv["cuts"][1]))
pd.DataFrame(rows).round(4).to_csv(f"{OUT_DIR}/type_shares_variants.csv", index=False, encoding="utf-8")
# max share shift vs base over districts (R-weighted mean abs diff)
for k, vv in variants.items():
    if k == "base": continue
    d = (vv["sh"] - sb).abs().max(axis=1)
    w = dist.R.reindex(d.index)
    say(f"  {k}: max |share - base| per district, R-weighted mean {np.average(d, weights=w):.3f}, max {d.max():.3f}")

with open(f"{OUT_DIR}/types_log.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(log) + "\n\n" + ts.to_string() + "\n")
print(ts.to_string())
