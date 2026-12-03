### .venv\Scripts\python.exe model\07_profit.py
# P4a. Profit in ₽/month (MODEL §4): pi_m = P_bar(T_m) * Q_m - F_m, F_m = S_m * r_d(m) (stores.csv F_month).
# In : model/data/m0_stores.csv (P3, Q base), model/data/stores.csv (P2a: area, rent, reported revenue),
#      model/data/params.csv (P2d: P_bar_BASE, outside_share narrow/broad).
# Out: model/data/m0_profit.csv (per store), m0_profit_chain.csv (per chain / format / owner / segment), m0_profit_log.txt
# BASE = spec + owner Q8 (2026-11-29): pi = MARGIN * P_bar * Q - F, gross margin 25 % (variants 20 / 30 %);
# all food budget of TTK demand D goes to the 10 chains (no outside option). Info only: C0 scalar (1 - outside share).
import numpy as np
import pandas as pd

F_M0 = "model/data/m0_stores.csv"
F_ST = "model/data/stores.csv"
F_PAR = "model/data/params.csv"
OUT = "model/data/"
MARGIN = 0.25          # gross margin on revenue, owner Q8 2026-11-29 (grocery retail 20-30 %; teammates 25 %)
MARGINS = [0.20, 0.30, 0.12, 0.08] # variants; 12 / 8 % = net of staff / all cash opex, IFRS 2024 (P7 alt. model)
SEGS = ["L", "M", "H"]

log = open(OUT + "m0_profit_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")

par = pd.read_csv(F_PAR)
PB = par[par.param == "P_bar_BASE"].set_index("variant").value.to_dict()
OS = par[par.param == "outside_share"].set_index("variant").value.to_dict()
say("P_bar BASE ₽/month:", PB, "| outside share:", OS)

m0 = pd.read_csv(F_M0, dtype={"id": str})
st = pd.read_csv(F_ST, dtype={"id": str})
st = st[st.in_ttk.astype(str) == "True"]
say("stores: m0", len(m0), "| registry in TTK", len(st), "| registry without segment (Фасоль):", int(st.segment.isna().sum()))
d = m0[["id", "chain", "format", "segment", "address", "district", "Q", "s"]].merge(
    st[["id", "owner_group", "area_m2", "r_d", "F_month", "rev_month", "rev_src", "flags"]], on="id", how="left",
    validate="1:1")
assert d.F_month.notna().all() and d.rev_month.notna().all()
d["P_bar"] = d.segment.map(PB)
d["rev_model"] = d.P_bar * d.Q                       # ₽/month
d["pi_model"] = MARGIN * d.rev_model - d.F_month
d["pi_rep"] = MARGIN * d.rev_month - d.F_month        # same margin on reported revenue (E1 target, MODEL §5)
d["rev_minus_rent_model"] = d.rev_model - d.F_month   # old definition, no COGS
for m in MARGINS:
    d[f"pi_model_m{int(m*100)}"] = m * d.rev_model - d.F_month
    d[f"pi_rep_m{int(m*100)}"] = m * d.rev_month - d.F_month
d["ratio_rep_model"] = d.rev_month / d.rev_model      # implied captured share per store
d["rent_to_rev_model"] = d.F_month / d.rev_model
d["placeholder_rev"] = d["flags"].fillna("").str.contains("rev_same|rev_placeholder", regex=True) | \
    d.rev_src.str.contains("приравнен|подставлена|та же средняя", regex=True)
for k, v in OS.items():
    d[f"pi_c0_{k}"] = MARGIN * (1 - v) * d.rev_model - d.F_month
d.to_csv(OUT + "m0_profit.csv", index=False)

# ---------- totals ----------
tot_model, tot_rep, tot_F = d.rev_model.sum(), d.rev_month.sum(), d.F_month.sum()
say(f"\nTOTAL ₽ bn/month: model revenue {tot_model/1e9:.2f}, reported {tot_rep/1e9:.2f} "
    f"(ratio {tot_rep/tot_model:.3f}), rent {tot_F/1e9:.3f} (rent/model rev {tot_F/tot_model:.3f})")
say(f"stores with pi_model < 0: {int((d.pi_model<0).sum())} | pi_rep < 0: {int((d.pi_rep<0).sum())} | "
    + " | ".join(f"pi_c0_{k}<0: {int((d[f'pi_c0_{k}']<0).sum())}" for k in OS)
    + "".join(f" | m{int(m*100)}: model<0 {int((d[f'pi_model_m{int(m*100)}']<0).sum())}, rep<0 {int((d[f'pi_rep_m{int(m*100)}']<0).sum())}" for m in MARGINS))
say(f"rent / (margin x revenue): model {tot_F/(MARGIN*tot_model):.3f}, reported {tot_F/(MARGIN*tot_rep):.3f}")

# ---------- aggregates ----------
def agg(g):
    r = pd.Series({
        "n": len(g), "Q": g.Q.sum(), "Q_per_store": g.Q.mean(),
        "rev_model_mln": g.rev_model.sum() / 1e6, "rev_rep_mln": g.rev_month.sum() / 1e6,
        "F_mln": g.F_month.sum() / 1e6,
        "pi_model_mln": g.pi_model.sum() / 1e6, "pi_rep_mln": g.pi_rep.sum() / 1e6,
        "ratio_rep_model": g.rev_month.sum() / g.rev_model.sum(),
        "ratio_store_med": g.ratio_rep_model.median(),
        "ratio_store_p10": g.ratio_rep_model.quantile(0.1), "ratio_store_p90": g.ratio_rep_model.quantile(0.9),
        "corr_logQ_cross": np.nan,
        "pi_model_per_store_mln": g.pi_model.mean() / 1e6, "pi_rep_per_store_mln": g.pi_rep.mean() / 1e6,
        "rent_to_rev_model": g.F_month.sum() / g.rev_model.sum(),
        "n_pi_model_neg": int((g.pi_model < 0).sum()), "n_pi_rep_neg": int((g.pi_rep < 0).sum()),
        "placeholder_rev": bool(g.placeholder_rev.any()),
    })
    return r

rows = []
for lev, keys in [("segment", ["segment"]), ("owner", ["owner_group"]), ("chain", ["segment", "chain"]),
                  ("format", ["segment", "chain", "format"])]:
    a = d.groupby(keys).apply(agg, include_groups=False).reset_index()
    a.insert(0, "level", lev)
    a["name"] = a[keys].astype(str).agg(" | ".join, axis=1)
    rows.append(a)
A = pd.concat(rows, ignore_index=True)
A = A[["level", "name"] + [c for c in A.columns if c not in ("level", "name", "segment", "owner_group", "chain", "format")]]
A = A.drop(columns="corr_logQ_cross")
A.to_csv(OUT + "m0_profit_chain.csv", index=False)
pd.set_option("display.width", 250)
cols = ["name", "n", "Q_per_store", "rev_model_mln", "rev_rep_mln", "ratio_rep_model", "ratio_store_p10",
        "ratio_store_med", "ratio_store_p90", "rent_to_rev_model", "pi_model_per_store_mln", "pi_rep_per_store_mln", "n_pi_model_neg", "n_pi_rep_neg",
        "placeholder_rev"]
for lev in ["segment", "owner", "chain", "format"]:
    say(f"\n--- {lev} (₽ mln/month) ---")
    say(A[A.level == lev][cols].round(3).to_string(index=False))

# ---------- does the model rank stores like the reported data? ----------
# reported revenue is one number per chain/format -> within-chain variation cannot be checked; across chains:
fc = A[(A.level == "format") & ~A.placeholder_rev]
rho = np.corrcoef(np.log(fc.rev_model_mln / fc.n), np.log(fc.rev_rep_mln / fc.n))[0, 1]
say(f"\nacross formats with real revenue ({len(fc)}): corr log(model rev/store) vs log(reported rev/store) = {rho:.3f}")
cv = fc.ratio_rep_model.std() / fc.ratio_rep_model.mean()
say(f"implied captured share across these formats: min {fc.ratio_rep_model.min():.3f}, max {fc.ratio_rep_model.max():.3f}, "
    f"CV {cv:.2f} -> one scalar (C0) cannot fit all chains if CV is large")
# size: is the gap explained by store area (Huff-type attraction, E3)?
ar = d.groupby("format").area_m2.mean()
fc = fc.assign(area=fc.name.str.split(" \\| ").str[-1].map(ar))
b = np.polyfit(np.log(fc.area), np.log(fc.ratio_rep_model), 1)
r2 = np.corrcoef(np.log(fc.area), np.log(fc.ratio_rep_model))[0, 1] ** 2
say(f"log(implied share) on log(mean area) across {len(fc)} formats: slope {b[0]:.2f}, R2 {r2:.2f}")
say(fc[["name", "area", "ratio_rep_model"]].sort_values("area").round(3).to_string(index=False))
log.close()
