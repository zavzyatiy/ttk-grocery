### .venv\Scripts\python.exe model\15_alternatives.py
# P6. Re-checks of teammates' theory tests (research_pdf §11, §13, §14, §17) on OUR data: walking-graph distances
# (calib_dist.npz, P5), P2c type shares, P2a areas, P5b-corrected revenue (VAT + Moscow k).
# 1) Cannibalisation regression (research §11, "own chain cuts demand 5x more than others"): dependent = M0 demand Q,
#    which is a MODEL output (network Voronoi per type). In M0 a neighbour of ANOTHER type cannot cut Q at all and a
#    neighbour of the same type cuts it mechanically -> split "other chains" into same type / other type.
# 2) Seim (2006) sorting (§13): store type vs consumer-type shares of its district (our P2c base shares).
# 3) Holmes (2011) density (§14): chain store area vs distance to the nearest own-chain store (graph, P4 spacing).
# 4) Area elasticity of revenue across formats (§17, D4: alpha 1.12 vs 1.03) with P5b-corrected revenue.
# Store-to-store graph distance = distance from store j to the building nearest to store i (snap error ~ 10-30 m).
# In : model/data/calib_dist.npz, calib_Amt.csv, m0_stores.csv, stores.csv, buildings_ttk.parquet,
#      type_shares_base.csv, spacing_stores.csv, level_coef.csv, params.csv
# Out: model/data/alt_cannibal.csv, alt_sorting.csv, alt_holmes.csv, alt_area_elasticity.csv, alt_log.txt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

F_DIST = "model/data/calib_dist.npz"
F_A = "model/data/calib_Amt.csv"
F_M0 = "model/data/m0_stores.csv"
F_ST = "model/data/stores.csv"
F_BLD = "model/data/buildings_ttk.parquet"
F_SH = "model/data/type_shares_base.csv"
F_SP = "model/data/spacing_stores.csv"
F_LC = "model/data/level_coef.csv"
F_PAR = "model/data/params.csv"
OUT = "model/data/"
CRS_M = 32637
R_NB = 500.0         # m, neighbour radius (teammates: 500 m)
R_POP = 1000.0       # m, population around the store (teammates: 1 km)
VAT = 1.10
SEGS = ["L", "M", "H"]

log = open(OUT + "alt_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
pd.set_option("display.width", 250)

st = pd.read_csv(F_ST, dtype={"id": str})
A = pd.read_csv(F_A, dtype={"id": str}).query("variant == 'BASE'").reset_index(drop=True)
z = np.load(F_DIST, allow_pickle=True)
assert list(z["ids"]) == list(A.id), "store order differs from calib_dist.npz"
DIST = z["dist"]
m0 = pd.read_csv(F_M0, dtype={"id": str}).set_index("id")
S = A[["id", "chain", "format", "segment", "area_m2"]].merge(
    st[["id", "lat", "lon", "owner_group", "district", "rev_month"]], on="id", validate="1:1")
S["Q"] = S.id.map(m0.Q)
# REC3.1 (owner 04.12, KM K4): Перекрёсток Select total area 300 m2 (km_small_formats.csv, stores.csv), not the P2a 1 550
S.loc[S.format == "Перекрёсток Select", "area_m2"] = 300.0
b = pd.read_parquet(F_BLD)
x, y = Transformer.from_crs(4326, CRS_M, always_xy=True).transform(S.lon.values, S.lat.values)
dnb, inb = cKDTree(np.c_[b.x.values, b.y.values]).query(np.c_[x, y])
say(f"stores {len(S)}; store -> nearest building: median {np.median(dnb):.0f} m, p90 {np.percentile(dnb, 90):.0f} m")
SS = DIST[inb, :].astype(float)              # SS[i, j] = graph distance store i (via its building) -> store j
np.fill_diagonal(SS, np.inf)

# ---------- 1. cannibalisation regression ----------
seg, chain = S.segment.to_numpy(dtype=object), S.chain.to_numpy(dtype=object)
near = SS <= R_NB
same_chain = chain[:, None] == chain[None, :]
same_type = seg[:, None] == seg[None, :]
S["n_own"] = (near & same_chain).sum(1)
S["n_same_type_other"] = (near & same_type & ~same_chain).sum(1)
S["n_other_type"] = (near & ~same_type).sum(1)
S["n_comp"] = S.n_same_type_other + S.n_other_type
S["logpop1km"] = np.log1p(np.array([b.D.values[DIST[:, j] <= R_POP].sum() for j in range(len(S))]))
S["logQ"] = np.log(S.Q)
S["logarea"] = np.log(S.area_m2)
for c in ["M", "H"]:
    S[f"seg_{c}"] = (S.segment == c).astype(float)

pos = S.Q > 0
say(f"\nstores with Q = 0 in M0 (no building is nearest; excluded from the log regression): {int((~pos).sum())} "
    f"{S.loc[~pos, 'chain'].value_counts().to_dict()}")
def ols(cols, title):
    X = sm.add_constant(S.loc[pos, cols].astype(float))
    r = sm.OLS(S.logQ[pos], X).fit(cov_type="HC1")
    say(f"\n{title}: n {int(r.nobs)}, R2 {r.rsquared:.3f}")
    say(pd.DataFrame({"coef": r.params, "se": r.bse, "p": r.pvalues,
                      "effect_%": (np.exp(r.params) - 1) * 100}).round(4).to_string())
    return r

r1 = ols(["n_comp", "n_own", "logpop1km", "logarea", "seg_M", "seg_H"], "teammates' spec (all other chains together)")
r2 = ols(["n_same_type_other", "n_other_type", "n_own", "logpop1km", "logarea", "seg_M", "seg_H"],
         "split: other chains of the SAME type vs OTHER type")
say(f"\nratio own / other chains: teammates' spec {r1.params.n_own / r1.params.n_comp:.1f}; split spec: own / same-type-other "
    f"{r2.params.n_own / r2.params.n_same_type_other:.2f}")
say("means: " + ", ".join(f"{c} {S[c].mean():.2f}" for c in ["n_own", "n_same_type_other", "n_other_type"]))
pd.DataFrame([dict(spec=n, var=k, coef=r.params[k], se=r.bse[k], p=r.pvalues[k]) for n, r in [("teammates", r1), ("split", r2)]
              for k in r.params.index]).to_csv(OUT + "alt_cannibal.csv", index=False)

# ---------- 2. Seim sorting ----------
sh = pd.read_csv(F_SH)
S = S.merge(sh[["district", "p_L", "p_M", "p_H"]], on="district", how="left")
say(f"\nSORTING (Seim): stores without district shares {int(S.p_H.isna().sum())}")
rows = []
for c in SEGS:
    yv = (S.segment == c).astype(float)
    r = sm.OLS(yv, sm.add_constant(S[f"p_{c}"])).fit(cov_type="HC1")
    say(f"  store level: Pr(store is {c}) on district p_{c}: +10 p.p. -> {r.params.iloc[1]*10:+.1f} p.p. (se {r.bse.iloc[1]*10:.1f}, "
        f"p {r.pvalues.iloc[1]:.3f}); mean p_{c} at {c}-stores {S.loc[S.segment == c, f'p_{c}'].mean():.3f} vs others "
        f"{S.loc[S.segment != c, f'p_{c}'].mean():.3f}")
    rows.append(dict(level="store", type=c, slope=r.params.iloc[1], se=r.bse.iloc[1], p=r.pvalues.iloc[1]))
dd = S.groupby("district").agg(n=("id", "size"), **{f"share_{c}": ("segment", lambda s, c=c: (s == c).mean()) for c in SEGS},
                               **{f"p_{c}": (f"p_{c}", "first") for c in SEGS}).reset_index()
dd = dd[dd.n >= 5]
for c in SEGS:
    rho, p = spearmanr(dd[f"p_{c}"], dd[f"share_{c}"])
    sl = np.polyfit(dd[f"p_{c}"], dd[f"share_{c}"], 1)[0]
    say(f"  district level ({len(dd)} districts with >= 5 stores): share of {c} stores vs p_{c}: Spearman {rho:+.2f} (p {p:.3f}), "
        f"slope {sl*10:+.1f} p.p. per +10 p.p.")
    rows.append(dict(level="district", type=c, slope=sl, se=np.nan, p=p, spearman=rho))
pd.DataFrame(rows).to_csv(OUT + "alt_sorting.csv", index=False)

# ---------- 3. Holmes: area vs own-chain spacing ----------
sp = pd.read_csv(F_SP, dtype={"id": str})[["id", "nn_own_chain_m"]]
H = S.merge(sp, on="id").groupby("format").agg(n=("id", "size"), area=("area_m2", "mean"),
                                              nn_own_med=("nn_own_chain_m", "median")).reset_index()
H = H[H.n >= 5]
rho, p = spearmanr(H.area, H.nn_own_med)
b_ = np.polyfit(np.log(H.area), np.log(H.nn_own_med), 1)[0]
say(f"\nHOLMES: {len(H)} formats with >= 5 stores in TTK; Spearman(area, median graph distance to own-chain store) "
    f"{rho:+.2f} (p {p:.3f}); log-log slope {b_:.2f}")
say(H.sort_values("area").round(0).to_string(index=False))
H.to_csv(OUT + "alt_holmes.csv", index=False)

# ---------- 4. area elasticity across formats, P5b-corrected revenue ----------
par = pd.read_csv(F_PAR)
PB = par[par.param == "P_bar_BASE"].set_index("variant").value.to_dict()
km = pd.read_csv(F_LC).query("param == 'k_moscow'").set_index("format").value
S["rev_model"] = S.segment.map(PB) * S.Q
# REC3.1 (owner 04.12): Select is priced by sales density x area (km_small_formats.csv) -> excluded like the other
# density-priced small formats, otherwise its revenue fits the area by construction
S["placeholder"] = S.format.isin(["Азбука daily", "Eurospar Express", "Перекрёсток Select"])
rows = []
for name, k_on, vat in [("raw (P4)", False, 1.0), ("VAT+MOSCOW (P5b)", True, VAT)]:
    S["rev_tgt"] = S.rev_month * (S.format.map(km).astype(float) if k_on else 1.0)
    F = S[~S.placeholder].groupby(["segment", "format"]).agg(rep=("rev_tgt", "sum"), mod=("rev_model", "sum"),
                                                             area=("area_m2", "mean")).reset_index()
    F["capture"] = F.rep / (F["mod"] / vat)
    X = sm.add_constant(np.log(F.area))
    r = sm.OLS(np.log(F.capture), X).fit()
    Xf = pd.concat([np.log(F.area).rename("logarea"), pd.get_dummies(F.segment, drop_first=True, dtype=float)], axis=1)
    rf = sm.OLS(np.log(F.capture), sm.add_constant(Xf)).fit()
    say(f"\nAREA ELASTICITY {name}, {len(F)} formats: no FE slope {r.params.iloc[1]:.2f} (se {r.bse.iloc[1]:.2f}, R2 {r.rsquared:.2f}); "
        f"with segment FE {rf.params['logarea']:.2f} (se {rf.bse['logarea']:.2f}, R2 {rf.rsquared:.2f})")
    rows += [dict(variant=name, spec="noFE", slope=r.params.iloc[1], se=r.bse.iloc[1], r2=r.rsquared),
             dict(variant=name, spec="segmentFE", slope=rf.params["logarea"], se=rf.bse["logarea"], r2=rf.rsquared)]
pd.DataFrame(rows).to_csv(OUT + "alt_area_elasticity.csv", index=False)
log.close()
