### .venv\Scripts\python.exe model\12_e1_optuna.py
# P5c. E1 — probabilistic format choice (MODEL §5 E1): s_{t,c} = Pr(goes to store type c | consumer type t),
# rows over c in {0 outside, L, M, H} sum to 1 (owner Q7: outside column, confirmed in principle).
# Store m of type c: Q_m = sum_t s_{t,c} A_{m,t} (A from P5a); format revenue R_k = P_bar_c * sum_{m in k} Q_m.
# Loss = rmse over fit formats of log(R_rep / R_model) (same target as model/11_c0.py; rent F cancels).
# Search: Optuna TPE (owner's idea, as hyper-parameter tuning), several seeds; check: scipy multi-start on logits.
# Identification: spread over seeds and near-optimal trials, profile loss per s_{t,c}, leave-one-format-out.
# Variants: OUT (base), NOOUT (rows over L/M/H only), OUT_E6 (A with outside stores within 1.5 km), OUT_ALL12 (fit
#           also on placeholder formats). M0 = identity matrix, C0 = identity x scalar.
# In : model/data/calib_Amt.csv, stores.csv, params.csv, calib_c0.csv, calib_c0_fit.csv (model/11_c0.py)
# Out: model/data/calib_e1_S.csv, calib_e1_fit.csv, calib_e1_profile.csv, calib_summary.csv, calib_e1_log.txt
import numpy as np
import pandas as pd
import optuna
from scipy.optimize import minimize
from ckpt import ck                     # REC3: phase checkpoints when run by 25_rec3_chain.py (CKPT_DIR)

F_A = "model/data/calib_Amt.csv"
F_ST = "model/data/stores.csv"
F_PAR = "model/data/params.csv"
F_C0 = "model/data/calib_c0.csv"
F_C0FIT = "model/data/calib_c0_fit.csv"
OUT = "model/data/"
SEGS = ["L", "M", "H"]
COLS = ["0", "L", "M", "H"]
SEEDS = [1, 2, 3, 4, 5]
N_TRIALS = 2000
N_STARTS = 40              # scipy multi-start
GRID = np.r_[0.0, 0.02, 0.05, np.arange(0.1, 1.0001, 0.1)]
NEAR = 1.10                # near-optimal = rmse within +10 % of the best
# Level corrections (owner 2026-11-29, P5b accepted): model spending / VAT, reported revenue x k_moscow (level_coef.csv).
# False = P5 raw run (results archived in model/data/archive_P5_raw/).
LEVEL_CORR = True
VAT = 1.10

log = open(OUT + "calib_e1_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
optuna.logging.set_verbosity(optuna.logging.WARNING)

par = pd.read_csv(F_PAR)
PB = par[par.param == "P_bar_BASE"].set_index("variant").value.to_dict()
st = pd.read_csv(F_ST, dtype={"id": str})
AA = pd.read_csv(F_A, dtype={"id": str}).merge(st[["id", "F_month", "rev_month", "rev_src", "flags"]], on="id")
KM0 = pd.read_csv("model/data/level_coef.csv").query("param == 'k_moscow'").set_index("format").value
AA["rev_tgt"] = AA.rev_month * (AA.format.map(KM0).astype(float) if LEVEL_CORR else 1.0)
AA["placeholder"] = AA["flags"].fillna("").str.contains("rev_same|rev_placeholder", regex=True) | \
    AA.rev_src.str.contains("приравнен|подставлена|та же средняя", regex=True)

def formats(variant):
    a = AA[AA.variant == variant]
    K = a.groupby(["segment", "format"]).agg(n=("id", "size"), rev_rep=("rev_tgt", "sum"), A_L=("A_L", "sum"),
                                            A_M=("A_M", "sum"), A_H=("A_H", "sum"),
                                            placeholder=("placeholder", "any")).reset_index()
    K["P_bar"] = K.segment.map(PB) / (VAT if LEVEL_CORR else 1.0)
    return K

# S is a 3 x 4 numpy array: rows t = L, M, H; columns c = 0, L, M, H
def predict(S, D):
    return D["P"] * (D["A"] * S[:, D["ci"]].T).sum(axis=1)

def rmse(S, D, mask):
    p = np.maximum(predict(S, D)[mask], 1e-9)
    return float(np.sqrt(np.mean((D["logR"][mask] - np.log(p)) ** 2)))

def S_from_logits(z, cols, fix=None):
    jc = [COLS.index(c) for c in cols]
    z = np.asarray(z).reshape(3, len(cols))
    e = np.exp(z - z.max(axis=1, keepdims=True))
    e = e / e.sum(axis=1, keepdims=True)
    S = np.zeros((3, 4)); S[:, jc] = e
    if fix:
        i, j, val = fix
        oth = [k for k in jc if k != j]
        S[i, oth] = S[i, oth] / S[i, oth].sum() * (1 - val); S[i, j] = val
    return S

def scipy_fit(D, mask, cols, starts=N_STARTS, seed=0, fix=None):
    rng = np.random.default_rng(seed)
    best = (np.inf, None)
    for _ in range(starts):
        r = minimize(lambda z: rmse(S_from_logits(z, cols, fix), D, mask) ** 2, rng.normal(0, 2, 3 * len(cols)),
                     method="L-BFGS-B")
        if r.fun < best[0]:
            best = (r.fun, S_from_logits(r.x, cols, fix))
    return np.sqrt(best[0]), best[1]

def optuna_fit(D, mask, cols, seed):
    jc = [COLS.index(c) for c in cols]
    def objective(trial):
        S = np.zeros((3, 4))
        for i, t in enumerate(SEGS):
            x = np.array([-np.log(trial.suggest_float(f"x_{t}{c}", 1e-9, 1.0)) for c in cols])
            S[i, jc] = x / x.sum()
        trial.set_user_attr("S", S.ravel().tolist())
        return rmse(S, D, mask)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True))
    study.optimize(objective, n_trials=N_TRIALS)
    trials = [(t.value, np.array(t.user_attrs["S"]).reshape(3, 4)) for t in study.trials]
    return study.best_value, np.array(study.best_trial.user_attrs["S"]).reshape(3, 4), trials

def Sframe(S, **tags):
    return pd.DataFrame([dict(t=t, c=c, s=S[i, j], **tags) for i, t in enumerate(SEGS) for j, c in enumerate(COLS)])

def show(S, title):
    say(f"  {title}:  rows t, columns c = " + " / ".join(COLS))
    for i, t in enumerate(SEGS):
        say(f"    {t}: " + "  ".join(f"{S[i, j]:.3f}" for j in range(4)) + f"   (sum {S[i].sum():.3f})")

VARIANTS = [("OUT", "BASE", COLS, "fit10"), ("NOOUT", "BASE", SEGS, "fit10"),
            ("OUT_E6", "E6_1500", COLS, "fit10"), ("OUT_ALL12", "BASE", COLS, "all12")]
S_rows, fit_rows, prof_rows, summary = [], [], [], []
for name, av, cols, fs in VARIANTS:
    K = formats(av)
    D = dict(P=K.P_bar.values, A=K[["A_L", "A_M", "A_H"]].values, ci=K.segment.map(COLS.index).values,
             logR=np.log(K.rev_rep.values))
    mask = (~K.placeholder.values) if fs == "fit10" else np.ones(len(K), bool)
    jc = [COLS.index(c) for c in cols]
    say(f"\n===== {name}: A={av}, columns {cols}, fit on {int(mask.sum())} formats, free params {3*(len(cols)-1)} =====")
    I = np.zeros((3, 4)); I[[0, 1, 2], [1, 2, 3]] = 1
    say(f"  M0 (identity) rmse_log {rmse(I, D, mask):.3f}")
    res = []
    for sd in SEEDS:
        v, S, trials = ck(f"{name}_optuna{sd}", lambda: optuna_fit(D, mask, cols, sd))
        res.append((v, S, trials))
        S_rows.append(Sframe(S, variant=name, method=f"optuna_seed{sd}", rmse_log=v))
        say(f"  optuna seed {sd} ({N_TRIALS} trials): rmse_log {v:.4f}")
    v_sp, S_sp = ck(f"{name}_scipy", lambda: scipy_fit(D, mask, cols))
    S_rows.append(Sframe(S_sp, variant=name, method="scipy_best", rmse_log=v_sp))
    say(f"  scipy multi-start ({N_STARTS}): rmse_log {v_sp:.4f}")
    best_v, best_S = min([(v, S) for v, S, _ in res] + [(v_sp, S_sp)], key=lambda r: r[0])
    show(best_S, f"BEST (rmse_log {best_v:.4f})")
    arr = np.array([S.ravel() for _, S, _ in res] + [S_sp.ravel()])
    near = np.array([S.ravel() for _, _, tr in res for v, S in tr if v <= best_v * NEAR])
    say(f"  spread of s: 5 optuna seeds + scipy (min..max) | {len(near)} near-optimal optuna trials (rmse <= best x {NEAR}):")
    for i, t in enumerate(SEGS):
        for j in jc:
            k = i * 4 + j
            say(f"    s_{t},{COLS[j]}: best {best_S[i, j]:.3f} | seeds {arr[:, k].min():.3f}..{arr[:, k].max():.3f} | "
                f"near-opt {near[:, k].min():.3f}..{near[:, k].max():.3f}")
    p = predict(best_S, D)
    fit_rows.append(K[["segment", "format", "n", "placeholder", "rev_rep"]].assign(variant=name, rev_model=p,
                                                                                  ratio=K.rev_rep / p))
    say("  per format reported / model: " + ", ".join(f"{f} {r:.2f}" for f, r in zip(K.format, K.rev_rep / p)))
    lvl = K.rev_rep.values[mask].sum() / p[mask].sum()
    idx = np.flatnonzero(mask)
    loo = []
    for j in idx:
        m2 = mask.copy(); m2[j] = False
        _, Sj = ck(f"{name}_loo{j}", lambda: scipy_fit(D, m2, cols, starts=15, seed=int(j)))
        loo.append(D["logR"][j] - np.log(max(predict(Sj, D)[j], 1e-9)))
    loo_r = float(np.sqrt(np.mean(np.square(loo))))
    say(f"  leave-one-format-out rmse_log {loo_r:.3f}  (per format: " +
        ", ".join(f"{K.format[j]} {l:+.2f}" for j, l in zip(idx, loo)) + ")")
    summary.append(dict(variant=f"E1_{name}", k_params=3 * (len(cols) - 1), fit_rmse_log=best_v, loo_rmse_log=loo_r,
                        level=lvl, outside_share_by_type=";".join(f"{t}={best_S[i, 0]:.3f}" for i, t in enumerate(SEGS))))
    if name in ("OUT", "NOOUT"):
        say("  profile: min rmse_log with one s_{t,c} pinned (range of s where rmse <= best x 1.10):")
        for i, t in enumerate(SEGS):
            for j in jc:
                prof = ck(f"{name}_prof{i}_{j}", lambda: [(gv, scipy_fit(D, mask, cols, starts=8, seed=int(gv * 100), fix=(i, j, gv))[0]) for gv in GRID])
                prof_rows += [dict(variant=name, t=t, c=COLS[j], s=gv, rmse_log=r) for gv, r in prof]
                ok = [gv for gv, r in prof if r <= best_v * NEAR]
                say(f"    s_{t},{COLS[j]}: s in [{min(ok) if ok else np.nan:.2f}, {max(ok) if ok else np.nan:.2f}] keeps "
                    f"rmse <= {best_v*NEAR:.3f}; rmse at s=0 {prof[0][1]:.3f}, s=0.5 {prof[8][1]:.3f}, s=1 {prof[-1][1]:.3f}")

Sx = pd.concat(S_rows)
Sx.to_csv(OUT + "calib_e1_S.csv", index=False)
pd.concat(fit_rows).to_csv(OUT + "calib_e1_fit.csv", index=False)
pd.DataFrame(prof_rows).to_csv(OUT + "calib_e1_profile.csv", index=False)
rs = Sx.groupby(["variant", "method", "t"]).s.sum()
say(f"\nrow sums of S: min {rs.min():.6f}, max {rs.max():.6f} (must be 1)")

# ---------- C0 vs E1 summary ----------
c0 = pd.read_csv(F_C0)
c0fit = pd.read_csv(F_C0FIT).set_index("variant")
fm = ~c0.placeholder
crow = []
for nme in ["M0", "C0_narrow", "C0_broad", "C0_fit", "C_type"]:
    g = np.log(c0.rev_rep[fm] / c0[f"rev_{nme}"][fm])
    crow.append(dict(variant=nme, k_params=int(c0fit.k_params[nme]), fit_rmse_log=float(np.sqrt((g**2).mean())),
                     loo_rmse_log=c0fit.loo_rmse_log[nme], level=float(c0.rev_rep[fm].sum() / c0[f"rev_{nme}"][fm].sum())))
T = pd.DataFrame(crow + summary)[["variant", "k_params", "fit_rmse_log", "loo_rmse_log", "level", "outside_share_by_type"]]
pd.set_option("display.width", 250)
say("\nC0 vs E1 (10 formats with real revenue, OUT_ALL12 = 12; rmse of log(reported/model); "
    "level = reported/model total on the fit set):")
say(T.round(3).to_string(index=False))
T.to_csv(OUT + "calib_summary.csv", index=False)
log.close()
