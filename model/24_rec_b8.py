### .venv\Scripts\python.exe model\24_rec_b8.py
# REC B8 (2026-12-03): one log for the fit errors quoted in 3.4 / 3.7: RMSE of log(reported / model revenue) over the
# formats with real revenue (no placeholders), base level corrections VAT+MOSCOW, kappa 0.3, exactly as 11_c0.py:
#   M1 (lambda 1), M2 fitted (one scalar = exp mean log ratio), M2 with the external broad outside share (1 - 0.508),
#   M3 fitted (scalar per segment = exp mean log ratio in the segment),
#   M3 base (lambda_c = 1 / segment overstatement, calib_c0_category.csv VAT+MOSCOW all538 = the model's lambda_c).
# Out: model/data/rec_b8_log.txt, rec_b8_rmse.csv
import numpy as np
import pandas as pd

OUT = "model/data/"
VAT, KAP = 1.10, 0.3
SEGS = ["L", "M", "H"]
log = open(OUT + "rec_b8_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); log.write(s + "\n"); log.flush()

par = pd.read_csv(OUT + "params.csv")
PB = par[par.param == "P_bar_BASE"].set_index("variant").value.to_dict()
OS = par[par.param == "outside_share"].set_index("variant").value.to_dict()
st = pd.read_csv(OUT + "stores.csv", dtype={"id": str})
A = pd.read_csv(OUT + "calib_Amt.csv", dtype={"id": str})
A = A[A.variant == "BASE"].merge(st[["id", "F_month", "rev_month", "rev_src", "flags"]], on="id", validate="1:1")
A["placeholder"] = A["flags"].fillna("").str.contains("rev_same|rev_placeholder", regex=True) | \
    A.rev_src.str.contains("приравнен|подставлена|та же средняя", regex=True)
A["P_bar"] = A.segment.map(PB)
KM = pd.read_csv(OUT + "level_coef.csv").query("param == 'k_moscow'").set_index("format").value
own = sum(np.where(A.segment == c, A[f"A_R_{c}"] + KAP * A[f"A_W_{c}"], 0.0) for c in SEGS)
A["m"] = A.P_bar * own / VAT
A["r"] = A.rev_month * A.format.map(KM).astype(float)
F = A.groupby(["segment", "format"]).agg(m=("m", "sum"), r=("r", "sum"), ph=("placeholder", "any")).reset_index()
F = F[~F.ph].reset_index(drop=True)
gl = np.log(F.r / F.m)
cat = pd.read_csv(OUT + "calib_c0_category.csv")
LAM = cat[(cat.variant == "VAT+MOSCOW") & (cat.scope == "all538")].set_index("segment").lambda_c.to_dict()
say(f"formats in the fit: {len(F)}: " + ", ".join(F.format))
say("lambda_c (M3 base): " + ", ".join(f"{c} {LAM[c]:.3f}" for c in SEGS))
def rmse(lam):
    return float(np.sqrt(((gl - np.log(lam)) ** 2).mean()))
lt = F.segment.map({c: float(np.exp(gl[F.segment == c].mean())) for c in SEGS})
rows = [("M1", 1.0), ("M2 fitted", float(np.exp(gl.mean()))), ("M2 external broad 1-0.508", 1 - OS["broad"]),
        ("M3 fitted (scalar per segment)", lt.values), ("M3 base (lambda_c from overstatement)", F.segment.map(LAM).values)]
out = []
for name, lam in rows:
    e = rmse(lam)
    out.append(dict(model=name, rmse_log=e))
    say(f"  {name:40s} RMSE log {e:.3f}" + (f"  (lambda {lam:.3f})" if np.isscalar(lam) else ""))
say("check vs calib_c0_corr_fit.csv VAT+MOSCOW: M0 1.126, C0_fit 0.853, C_type 0.712")
pd.DataFrame(out).to_csv(OUT + "rec_b8_rmse.csv", index=False)
log.close()
