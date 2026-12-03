### .venv\Scripts\python.exe model\03b_types_full.py
# P2c-b. Robustness of type shares (owner, 2026-11-29):
#  (1) power: are there enough buildings to estimate the price-to-rent yield per district? bootstrap CI,
#      Kruskal-Wallis across districts, empirical-Bayes shrinkage of district yields to the common one;
#  (2) geography "full": the 21 districts that have demand inside TTK are taken in their FULL administrative
#      borders (data zone = 60 whole districts, data/final/README.md) for yields, imputation and shares.
#      Cutoffs stay the terciles of TTK residents (types are a TTK classification); shares per district are
#      over all residents of the district. Shares are then applied to the district's TTK buildings.
# In : data/final/buildings_final.gpkg, data/cian_offers_clean.parquet, model/data/buildings_ttk.parquet,
#      model/data/type_shares.csv (base from 03_types.py)
# Out: model/data/yield_by_district.csv, model/data/type_shares_full.csv, model/data/types_full_log.txt,
#      model/data/type_shares_base.csv, model/data/building_cost_full.parquet (building values of the base variant)
import sys
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import cKDTree
from scipy.stats import kruskal

sys.stdout.reconfigure(encoding="utf-8")
F_BLD_ALL = "data/final/buildings_final.gpkg"
F_CIAN = "data/cian_offers_clean.parquet"
F_TTK_BLD = "model/data/buildings_ttk.parquet"
F_BASE = "model/data/type_shares.csv"
OUT_DIR = "model/data"
CRS_M = 32637

RENTER_SHARE = 0.15
K_NN, RADIUS = 5, 700.0
N_BOOT = 2000
MIN_N_KW = 5               # districts with >= this many buildings enter the Kruskal-Wallis test
SEED = 1

log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.append(s)

def wq(x, w, qs):
    o = np.argsort(x); x, w = np.asarray(x)[o], np.asarray(w)[o]
    cw = np.cumsum(w) / w.sum()
    return [x[np.searchsorted(cw, q)] for q in qs]

# ---- buildings: TTK set (P2b) and full districts ----
tb = pd.read_parquet(F_TTK_BLD)
DISTR = sorted(tb.district.unique())
g = gpd.read_file(F_BLD_ALL, layer="buildings",
                  columns=["osm_key", "district", "in_ttk", "pop_est_mobile", "workers_est"])
g = g[g.district.isin(DISTR)].to_crs(CRS_M)
pt = g.geometry.representative_point()
fb = pd.DataFrame({"bld_id": g.osm_key.values, "district": g.district.values, "in_ttk": g.in_ttk.values.astype(bool),
                   "R": g.pop_est_mobile.fillna(0).values, "W": g.workers_est.fillna(0).values,
                   "x": pt.x.values, "y": pt.y.values})
rp = gpd.read_file(F_BLD_ALL, layer="residential_points").to_crs(CRS_M)
rp = rp[rp.district.isin(DISTR)]
fb = pd.concat([fb, pd.DataFrame({"bld_id": "gkh:" + rp.house_guid.astype(str).values, "district": rp.district.values,
                                  "in_ttk": rp.house_guid.astype(str).radd("gkh:").isin(tb.bld_id).values,
                                  "R": rp.pop_est_mobile.fillna(0).values, "W": 0.0,
                                  "x": rp.geometry.x.values, "y": rp.geometry.y.values})], ignore_index=True)
fb = fb[(fb.R > 0) | (fb.W > 0)].reset_index(drop=True)
fb["in_ttk"] = fb.bld_id.isin(tb.bld_id)           # exactly the P2b set
say(f"21 districts in full borders: {len(fb)} bld with D>0, R {fb.R.sum():,.0f} "
    f"(inside TTK {fb.R[fb.in_ttk].sum():,.0f} = P2b {tb.R.sum():,.0f})")

# ---- offers ----
c = pd.read_parquet(F_CIAN)
c = c[c.osm_key.isin(fb.bld_id) & ~((c.deal == "rent") & (c.lease_term == "fewMonths")) & (c.price_m2 > 0)]
c = c.assign(is_rent=c.deal == "rent", in_ttk=c.osm_key.isin(tb.bld_id))
say(f"offers in these bld: {len(c)} (rent {c.is_rent.sum()}, sale {(~c.is_rent).sum()}); "
    f"inside TTK {c.in_ttk.sum()} -> full districts add {(~c.in_ttk).sum()}")
m = c.groupby(["osm_key", "is_rent"]).price_m2.agg(["median", "size"]).unstack("is_rent")
m.columns = [f"{s}_{'rent' if r else 'sale'}" for s, r in m.columns]
m = m.rename(columns={"median_rent": "rent_m2", "median_sale": "sale_m2", "size_rent": "n_rent", "size_sale": "n_sale"})
fb = fb.merge(m, left_on="bld_id", right_index=True, how="left")
fb[["n_rent", "n_sale"]] = fb[["n_rent", "n_sale"]].fillna(0).astype(int)
fb["yld"] = (fb.rent_m2 / fb.sale_m2).where((fb.n_rent > 0) & (fb.n_sale > 0))

# ---- (1) power of district yields ----
rng = np.random.default_rng(SEED)
def yield_table(sub, tag):
    Y = sub.yld.median()
    rows = []
    for d in DISTR:
        y = sub.yld[sub.district == d].dropna().values
        if len(y) == 0:
            rows.append(dict(district=d, n=0)); continue
        bs = np.median(rng.choice(y, (N_BOOT, len(y))), axis=1)
        rows.append(dict(district=d, n=len(y), med=np.median(y), lo=np.quantile(bs, .05), hi=np.quantile(bs, .95),
                         se_log=np.std(np.log(bs)) if len(y) > 1 else np.nan))
    t = pd.DataFrame(rows).set_index("district")
    # empirical Bayes on log medians: tau2 = var(between) - mean(sampling var), districts with n >= MIN_N_KW
    ok = t.n >= MIN_N_KW
    lm = np.log(t.med[ok]); tau2 = max(0.0, lm.var() - (t.se_log[ok] ** 2).mean())
    se2 = (t.se_log ** 2).fillna(np.inf)
    w = (tau2 / (tau2 + se2)).where(t.n > 1, 0.0).fillna(0.0)
    t["w_shrink"] = w
    t["eb"] = np.exp(w * np.log(t.med.fillna(Y)) + (1 - w) * np.log(Y))
    t["ci_excl_common"] = (t.lo > Y) | (t.hi < Y)
    groups = [sub.yld[sub.district == d].dropna().values for d in t.index[ok]]
    H, p = kruskal(*groups)
    say(f"[{tag}] common yield {Y*1200:.2f} %/yr on {sub.yld.notna().sum()} bld; Kruskal-Wallis over "
        f"{ok.sum()} districts H={H:.1f}, p={p:.1e}; between-district sd of log-yield {np.sqrt(tau2):.3f} "
        f"(~{(np.exp(np.sqrt(tau2))-1)*100:.0f} %), districts whose 90% CI excludes common: {int(t.ci_excl_common.sum())}")
    return Y, t

Y_ttk, yt = yield_table(fb[fb.in_ttk], "TTK-cut")
Y_full, yf = yield_table(fb, "full")
yy = yt.add_suffix("_ttk").join(yf.add_suffix("_full"))
for col in [c_ for c_ in yy.columns if c_.startswith(("med", "lo", "hi", "eb"))]:
    yy[col] = yy[col] * 1200          # %/year
yy.round(3).to_csv(f"{OUT_DIR}/yield_by_district.csv", encoding="utf-8")
say("yields %/yr: n, median [90% CI], EB — TTK-cut | full:")
for d, r in yy.iterrows():
    say(f"  {d:24s} {r.n_ttk:4.0f} {r.med_ttk:5.2f} [{r.lo_ttk:5.2f},{r.hi_ttk:5.2f}] {r.eb_ttk:5.2f} | "
        f"{r.n_full:4.0f} {r.med_full:5.2f} [{r.lo_full:5.2f},{r.hi_full:5.2f}] {r.eb_full:5.2f}")

# ---- (2) shares ----
def values(bb, yld):
    imp = bb.sale_m2 * yld
    v = RENTER_SHARE * bb.rent_m2 + (1 - RENTER_SHARE) * imp
    return v.where((bb.n_rent > 0) & (bb.n_sale > 0), bb.rent_m2.fillna(imp))

def impute(bb, v):
    res = bb.R > 0; have = res & v.notna(); need = res & v.isna()
    tree = cKDTree(bb.loc[have, ["x", "y"]].values); vals = v[have].values
    d, j = tree.query(bb.loc[need, ["x", "y"]].values, k=K_NN, distance_upper_bound=RADIUS)
    ok = np.isfinite(d)
    nn = np.array([np.median(vals[j[i][ok[i]]]) if ok[i].any() else np.nan for i in range(len(j))])
    out = v.copy(); out[need] = nn
    left = res & out.isna()
    if left.any():
        out[left] = bb.district[left].map(out[have].groupby(bb.district[have]).median()).astype(float).values
    return out, int(left.sum())

def shares(bb, v, cuts):
    r = bb[bb.R > 0]; vv = v[r.index]
    t = np.where(vv < cuts[0], "L", np.where(vv < cuts[1], "M", "H"))
    s = pd.crosstab(r.district, t, values=r.R, aggfunc="sum").fillna(0).reindex(columns=["L", "M", "H"], fill_value=0)
    return s.div(s.sum(axis=1), axis=0)

res, vals = {}, {}
def run(name, bb, yld, note):
    v, nleft = impute(bb, values(bb, yld))
    r = (bb.R > 0) & bb.in_ttk
    cuts = wq(v[r].values, bb.R[r].values, [1 / 3, 2 / 3])            # TTK residents' terciles
    cuts_all = wq(v[bb.R > 0].values, bb.R[bb.R > 0].values, [1 / 3, 2 / 3])
    res[name] = shares(bb, v, cuts)
    vals[name] = (bb.assign(value=v)[["bld_id", "district", "in_ttk", "R", "value"]], cuts)
    own = (bb.R > 0) & ((bb.n_rent + bb.n_sale) > 0)
    say(f"[{name}] cuts (TTK residents) {cuts[0]:.0f}/{cuts[1]:.0f}; over all residents of the 21 districts "
        f"{cuts_all[0]:.0f}/{cuts_all[1]:.0f}; own value {bb.R[own].sum()/bb.R[bb.R>0].sum()*100:.1f} % of R; "
        f"district fallback {nleft} bld — {note}")

tt = fb[fb.in_ttk].reset_index(drop=True)
run("ttk_common", tt, Y_ttk, "= 03_types base (check)")
run("ttk_eb", tt, tt.district.map(yt.eb).fillna(Y_ttk), "TTK-cut, EB-shrunk district yields")
run("full_common", fb, Y_full, "full districts, one yield")
run("full_district", fb, fb.district.map(yf.med.where(yf.n >= 10, np.nan)).fillna(Y_full),
    "full districts, own district yield (n>=10)")
run("full_eb", fb, fb.district.map(yf.eb).fillna(Y_full), "full districts, EB-shrunk district yields")

base = pd.read_csv(F_BASE).set_index("district")
Rd = pd.DataFrame({"R_ttk": tt.groupby("district").R.sum(), "R_full": fb.groupby("district").R.sum(),
                   "D_ttk": tb.groupby("district").D.sum()})
out = Rd.join(base[["p_L", "p_M", "p_H", "ydist_L", "ydist_H", "team_share_low", "team_share_high"]])
for k, s in res.items():
    out = out.join(s.add_prefix(k + "_"))
out = out.sort_values("full_common_H", ascending=False)
out.round(4).to_csv(f"{OUT_DIR}/type_shares_full.csv", encoding="utf-8")
w = out.D_ttk
for k in res:
    if k == "ttk_common": continue
    dmax = pd.concat([(out[f"{k}_{t}"] - out[f"ttk_common_{t}"]).abs() for t in "LMH"], axis=1).max(axis=1)
    say(f"  {k}: D-weighted mean of max |share - base| {np.average(dmax.fillna(0), weights=w):.3f}, "
        f"max {dmax.max():.3f} ({dmax.idxmax()})")
show = ["R_ttk", "R_full"] + [f"{k}_{t}" for k in ["ttk_common", "full_common", "full_eb", "full_district"] for t in "LH"]
say(out[show].round(2).to_string())
with open(f"{OUT_DIR}/types_full_log.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(log) + "\n")

# ---- base for the model (owner, 2026-11-29): full districts + one common yield ----
BASE = "full_common"
tb_out = out[[f"{BASE}_{t}" for t in "LMH"]].rename(columns=lambda s: "p_" + s[-1])
tb_out = tb_out.join(out[["R_ttk", "R_full", "D_ttk"]]).assign(variant=BASE)
tb_out.round(4).reset_index().to_csv(f"{OUT_DIR}/type_shares_base.csv", index=False, encoding="utf-8")
print("base written:", f"{OUT_DIR}/type_shares_base.csv", len(tb_out), "districts, NaN:", int(tb_out.p_L.isna().sum()))
# building values of the base variant (FIG 30.11: living-cost histogram in the main text uses the base cutoffs)
bv, bc_cuts = vals[BASE]
bv = bv[bv.R > 0].assign(cut1=bc_cuts[0], cut2=bc_cuts[1])
bv.to_parquet(f"{OUT_DIR}/building_cost_full.parquet", index=False)
print("building values written:", f"{OUT_DIR}/building_cost_full.parquet", len(bv), "bld, cuts", bc_cuts)
