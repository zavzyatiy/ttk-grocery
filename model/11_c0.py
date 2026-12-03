### .venv\Scripts\python.exe model\11_c0.py
# P5b. C0 — one-scalar level calibration (MODEL §5 C0): every TTK consumer spends a share (1 - o) of the food budget
# in the 10 chains, o = spending outside the sample (P2d: narrow 0.129, broad 0.508) or o fitted to reports.
# Also C_type (3 scalars, one per store type) = E1 with a diagonal S (type t goes to its own format or outside), nesting step.
# Target: format revenue, ₽/month (reported revenue per store x stores in TTK). Rent F is the same number in model and
# data, so a gap in «revenue - rent» = a gap in revenue; fit is in logs (relative gaps, chains differ 10x in size).
# Fit set: 10 formats with real reported revenue (placeholders Азбука daily, Eurospar Express excluded; variant ALL12).
# In : model/data/calib_Amt.csv (P5a), stores.csv (P2a), params.csv (P2d)
# Category level (owner 2026-11-29: within-category chain gaps need not be explained): model / reported revenue per
# category for M0 and level corrections VAT (/1.10) and worker weight 0.1 (instead of 0.3).
# Out: model/data/calib_c0.csv (format x variant), calib_c0_fit.csv (variant fit metrics), calib_c0_category.csv,
#      calib_c0_corr_fit.csv (fits per correction variant), calib_kappa_profile.csv, calib_c0_log.txt
# In (P5b): model/data/level_coef.csv (14_level_coef.py) — run 14 before 11.
import numpy as np
import pandas as pd

F_A = "model/data/calib_Amt.csv"
F_ST = "model/data/stores.csv"
F_PAR = "model/data/params.csv"
OUT = "model/data/"
MARGIN = 0.25
VAT = 1.10           # consumer spending (E0, basket) incl. VAT; chain revenue in reports excl. VAT (01_stores.py); food 10 %
KAPPA_BASE, KAPPA_ALT = 0.3, 0.1   # worker weight in D = R + kappa W (MODEL §1); 0.1 = check
SEGS = ["L", "M", "H"]
# Level corrections in the C0 / C_type fits (owner 2026-11-29, P5b accepted): model spending / VAT, reported revenue
# per store x Moscow coefficient k_f (level_coef.csv, base). False = P5 raw numbers (archived in model/data/archive_P5_raw/).
LEVEL_CORR = True

log = open(OUT + "calib_c0_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")

par = pd.read_csv(F_PAR)
PB = par[par.param == "P_bar_BASE"].set_index("variant").value.to_dict()
OS = par[par.param == "outside_share"].set_index("variant").value.to_dict()
st = pd.read_csv(F_ST, dtype={"id": str})
A = pd.read_csv(F_A, dtype={"id": str})
A = A[A.variant == "BASE"].merge(st[["id", "F_month", "rev_month", "rev_src", "flags"]], on="id", validate="1:1")
A["placeholder"] = A["flags"].fillna("").str.contains("rev_same|rev_placeholder", regex=True) | \
    A.rev_src.str.contains("приравнен|подставлена|та же средняя", regex=True)
A["P_bar"] = A.segment.map(PB)
KM0 = pd.read_csv("model/data/level_coef.csv").query("param == 'k_moscow'").set_index("format").value
A["rev_m0"] = A.P_bar * A.Q_m0 / (VAT if LEVEL_CORR else 1.0)
A["rev_tgt"] = A.rev_month * (A.format.map(KM0).astype(float) if LEVEL_CORR else 1.0)   # reported, Moscow-corrected
say(f"LEVEL_CORR {LEVEL_CORR}: model spending / {VAT if LEVEL_CORR else 1.0}, reported revenue x k_moscow")
say(f"stores {len(A)}; placeholder revenue: {A[A.placeholder].format.value_counts().to_dict()}")

K = A.groupby(["segment", "format"]).agg(n=("id", "size"), rev_rep=("rev_tgt", "sum"), F=("F_month", "sum"),
                                        rev_m0=("rev_m0", "sum"), placeholder=("placeholder", "any")).reset_index()
fit = ~K.placeholder
say(f"formats {len(K)}, fit set {int(fit.sum())}; reported revenue fit set {K.rev_rep[fit].sum()/1e9:.2f} bn ₽/month, "
    f"M0 model {K.rev_m0[fit].sum()/1e9:.2f}")

def metrics(pred, mask):
    g = np.log(K.rev_rep[mask] / pred[mask])
    return dict(rmse_log=float(np.sqrt((g**2).mean())), max_abs_log=float(g.abs().max()),
                within25=int((g.abs() <= np.log(1.25)).sum()), level=float(K.rev_rep[mask].sum() / pred[mask].sum()))

rows, preds = [], {}
def add(name, lam, k, note):
    pred = K.rev_m0 * (lam if np.isscalar(lam) else K.segment.map(lam))
    preds[name] = pred
    m10 = metrics(pred, fit)
    rows.append(dict(variant=name, k_params=k, **{f"fit10_{a}": b for a, b in m10.items()},
                     all12_rmse_log=metrics(pred, K.index == K.index)["rmse_log"], note=note,
                     lam=lam if np.isscalar(lam) else ";".join(f"{c}={lam[c]:.3f}" for c in SEGS)))

add("M0", 1.0, 0, "all food budget of TTK goes to the 10 chains")
for k_, o in OS.items():
    add(f"C0_{k_}", 1 - o, 0, f"o = {o} (P2d, outside share {k_})")
g = np.log(K.rev_rep[fit] / K.rev_m0[fit])
lam_fit = float(np.exp(g.mean()))
add("C0_fit", lam_fit, 1, "o fitted: exp(mean log gap) on fit set")
lam_tot = float(K.rev_rep[fit].sum() / K.rev_m0[fit].sum())
add("C0_total", lam_tot, 1, "o so that total revenue matches")
lam_t = {c: float(np.exp(g[K.segment[fit] == c].mean())) for c in SEGS}
add("C_type", lam_t, 3, "one scalar per store type (= E1 with a diagonal S: s_tt = lam_t, s_t0 = 1 - lam_t)")

# leave-one-format-out for the fitted scalars (honest comparison with E1, which has 9 parameters on 10 points)
loo = {"C0_fit": [], "C_type": []}
idx = np.flatnonzero(fit)
for j in idx:
    rest = [i for i in idx if i != j]
    gr = np.log(K.rev_rep[rest] / K.rev_m0[rest])
    loo["C0_fit"].append(np.log(K.rev_rep[j] / (K.rev_m0[j] * np.exp(gr.mean()))))
    same = [i for i in rest if K.segment[i] == K.segment[j]]
    lt = np.exp(np.log(K.rev_rep[same] / K.rev_m0[same]).mean()) if same else np.exp(gr.mean())
    loo["C_type"].append(np.log(K.rev_rep[j] / (K.rev_m0[j] * lt)))
R = pd.DataFrame(rows)
R["loo_rmse_log"] = R.variant.map({k: float(np.sqrt(np.mean(np.square(v)))) for k, v in loo.items()})
R.to_csv(OUT + "calib_c0_fit.csv", index=False)
pd.set_option("display.width", 250)
say("\nfit table (log gap = log(reported / model); rmse_log 0.69 = typical factor 2):")
say(R.round(3).to_string(index=False))
say(f"implied outside share: C0_fit o = {1-lam_fit:.3f}, C0_total o = {1-lam_tot:.3f}; per type "
    + ", ".join(f"{c} {1-v:.3f}" for c, v in lam_t.items()))

# per format table + profit check (store level, margin 25 %)
T = K.copy()
for nme, p in preds.items():
    T[f"rev_{nme}"] = p
    T[f"ratio_{nme}"] = T.rev_rep / p
T["rev_minus_rent_rep"] = T.rev_rep - T.F
T["rev_minus_rent_C0_fit"] = T.rev_C0_fit - T.F
T.to_csv(OUT + "calib_c0.csv", index=False)
say("\nper format, reported / model revenue ratio:")
say(T[["segment", "format", "n", "placeholder", "rev_rep"] + [f"ratio_{n}" for n in preds]]
    .assign(rev_rep=lambda x: x.rev_rep / 1e6).round(3).to_string(index=False))

for nme, lam in [("M0", 1.0), ("C0_narrow", 1 - OS["narrow"]), ("C0_fit", lam_fit)]:
    pm = MARGIN * lam * A.rev_m0 - A.F_month
    pr = MARGIN * A.rev_tgt - A.F_month
    say(f"store profit sign {nme}: model<0 {int((pm<0).sum())}, reported<0 {int((pr<0).sum())}, "
        f"both<0 {int(((pm<0)&(pr<0)).sum())}, agree {((pm<0)==(pr<0)).mean()*100:.1f}%")
# ---------- category level: M0 and level corrections (P5b) ----------
# Corrections (model/data/level_coef.csv, 14_level_coef.py): VAT (model spending / 1.10, accepted), MOSCOW (reported
# revenue per store x k_f: a TTK store sells more than the chain's national average; base / low / high), KAPPA01 (worker
# weight 0.1 instead of 0.3, sensitivity only). Blocks: none / each alone / all combinations. For every variant:
# category overstatement (model / reported), implied outside share, and the fits C0_fit (1 scalar) and C_type (3 scalars).
LC = pd.read_csv("model/data/level_coef.csv")
KM = LC[LC.param == "k_moscow"].set_index("format")
for col in ["value", "low", "high"]:
    A[f"k_{col}"] = A.format.map(KM[col]).astype(float)
CORR = [("M0", 1.0, KAPPA_BASE, None), ("VAT", VAT, KAPPA_BASE, None), ("MOSCOW", 1.0, KAPPA_BASE, "value"),
        ("KAPPA01", 1.0, KAPPA_ALT, None), ("VAT+MOSCOW", VAT, KAPPA_BASE, "value"), ("VAT+KAPPA01", VAT, KAPPA_ALT, None),
        ("MOSCOW+KAPPA01", 1.0, KAPPA_ALT, "value"), ("VAT+MOSCOW+KAPPA01", VAT, KAPPA_ALT, "value"),
        ("VAT+MOSCOW_low", VAT, KAPPA_BASE, "low"), ("VAT+MOSCOW_high", VAT, KAPPA_BASE, "high")]
def own(kap):
    return sum(np.where(A.segment == c, A[f"A_R_{c}"] + kap * A[f"A_W_{c}"], 0.0) for c in SEGS)
crow, frow = [], []
for nme, vat, kap, kcol in CORR:
    A["m"] = A.P_bar * own(kap) / vat
    A["r"] = A.rev_month * (A[f"k_{kcol}"] if kcol else 1.0)
    for scope, msk in [("all538", np.ones(len(A), bool)), ("real10", ~A.placeholder.values)]:
        g = A[msk].groupby("segment")[["m", "r"]].sum()
        g.loc["ALL"] = g.sum()
        for c, r in g.iterrows():
            crow.append(dict(variant=nme, scope=scope, segment=c, vat=vat, kappa=kap, k_moscow=kcol or "none",
                             rev_model_bn=r.m / 1e9, rev_rep_bn=r.r / 1e9, overstatement=r.m / r.r,
                             implied_outside=1 - r.r / r.m, lambda_c=r.r / r.m))
    F = A.groupby(["segment", "format"]).agg(m=("m", "sum"), r=("r", "sum"), ph=("placeholder", "any")).reset_index()
    F = F[~F.ph]
    gl = np.log(F.r / F.m)
    lam0 = float(np.exp(gl.mean())); e0 = gl - np.log(lam0)
    lt = F.segment.map({c: float(np.exp(gl[F.segment == c].mean())) for c in SEGS})
    et = gl - np.log(lt)
    frow.append(dict(variant=nme, C0_fit_lambda=lam0, C0_fit_rmse_log=float(np.sqrt((e0**2).mean())),
                     C_type_rmse_log=float(np.sqrt((et**2).mean())), M0_rmse_log=float(np.sqrt((gl**2).mean())),
                     **{f"C_type_lambda_{c}": float(np.exp(gl[F.segment == c].mean())) for c in SEGS}))
C = pd.DataFrame(crow)
C.to_csv(OUT + "calib_c0_category.csv", index=False)
FR = pd.DataFrame(frow)
FR.to_csv(OUT + "calib_c0_corr_fit.csv", index=False)
names = [c[0] for c in CORR]
say("\ncategory level: model / reported revenue (overstatement); implied outside share = 1 - 1/overstatement")
for scope in ["all538", "real10"]:
    for val in ["overstatement", "implied_outside"]:
        say(f"  scope {scope}, {val}:")
        say(C[C.scope == scope].pivot_table(index="variant", columns="segment", values=val, sort=False)
            .reindex(names)[["L", "M", "H", "ALL"]].round(2).to_string())
say("\nformat-level fit per correction variant (10 formats with real revenue; rmse_log of log(reported / model)):")
say(FR.round(3).to_string(index=False))

# revealed worker weight: rmse of C_type over a kappa grid (VAT + MOSCOW base) — is kappa identified by the data?
A["r"] = A.rev_month * A.k_value
prof = []
for kap in np.round(np.arange(0, 1.01, 0.05), 2):
    A["m"] = A.P_bar * own(kap) / VAT
    F = A.groupby(["segment", "format"]).agg(m=("m", "sum"), r=("r", "sum"), ph=("placeholder", "any")).reset_index()
    F = F[~F.ph]; gl = np.log(F.r / F.m)
    et = gl - np.log(F.segment.map({c: float(np.exp(gl[F.segment == c].mean())) for c in SEGS}))
    prof.append(dict(kappa=kap, C_type_rmse_log=float(np.sqrt((et**2).mean())), C0_rmse_log=float(gl.std(ddof=0))))
PR = pd.DataFrame(prof)
PR.to_csv(OUT + "calib_kappa_profile.csv", index=False)
say("\nkappa profile (VAT + MOSCOW base): fit of the per-category multiplier and of one scalar")
say(PR.round(3).to_string(index=False))
log.close()
