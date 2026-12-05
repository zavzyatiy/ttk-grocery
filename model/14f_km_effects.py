### .venv\Scripts\python.exe model\14f_km_effects.py
# KM step K5: effects of the KM candidate (owner decisions 04.12.2026) on the reported-revenue side, BEFORE the model
# chain is re-run (that is REC3). Same store set as the paper (in_ttk, no Фасоль; 538) and the same k-corrected revenue as
# 24_rec_b7.py: revenue x k. OLD = level_coef.csv; NEW = level_coef_KM.csv, with Select / Азбука daily / Eurospar Express /
# Eurospar priced by density x area (km_small_formats.csv, k already inside). Select area 1 550 -> 300 (owner 04.12).
import pandas as pd

D = "model/data/"
OUT = D + "km_effects.csv"
LOG = D + "km_effects_log.txt"

s = pd.read_csv(D + "stores.csv", dtype={"id": str})
s = s[s.in_ttk & (s.format != "Фасоль")].copy()
k_old = pd.read_csv(D + "level_coef.csv").query("param == 'k_moscow'").set_index("format").value
k_new = pd.read_csv(D + "level_coef_KM.csv").query("param == 'k_moscow'").set_index("format").value
sf = pd.read_csv(D + "km_small_formats.csv")
sf["format"] = sf.format.str.replace(" (ES option A)", "", regex=False)
sf = sf.set_index("format")

s["rev_old"] = s.rev_year_mln * s.format.map(k_old)
s["rev_new"] = s.rev_year_mln * s.format.map(k_new)
dens = s.format.isin(sf.index)
s.loc[dens, "rev_new"] = s.loc[dens, "format"].map(sf.rev_mln)
s["area_new"] = s.area_m2
s.loc[s.format.eq("Перекрёсток Select"), "area_new"] = float(sf.loc["Перекрёсток Select", "new_area_total_m2"])

out = []
def say(*a):
    t = " ".join(str(x) for x in a); print(t); out.append(t)

say(f"stores {len(s)}; revenue x k, bn rub/yr: old {s.rev_old.sum() / 1e3:.1f}, new {s.rev_new.sum() / 1e3:.1f}")
f = s.groupby(["segment", "format"]).agg(n=("id", "size"), rev_old=("rev_old", "mean"), rev_new=("rev_new", "mean"),
                                          area_old=("area_m2", "mean"), area_new=("area_new", "mean"))
f["per_m2_old"] = f.rev_old / f.area_old
f["per_m2_new"] = f.rev_new / f.area_new
say("\nper format (mean per store, mln/yr; per model m2):\n" + f.round(2).to_string())
seg = s.groupby("segment")[["rev_old", "rev_new"]].sum() / 1e3
seg["change_%"] = (seg.rev_new / seg.rev_old - 1) * 100
say("\nper segment, bn rub/yr:\n" + seg.round(1).to_string())

g = s.groupby("owner_group")[["rev_old", "rev_new"]].sum()
sh = (g / g.sum() * 100).sort_values("rev_new", ascending=False)
say("\nowner shares, % of TTK revenue x k:\n" + sh.round(1).to_string())
for c in ["rev_old", "rev_new"]:
    top = sh[c].sort_values(ascending=False)
    say(f"{c}: CR3 {top.iloc[:3].sum():.1f} % ({', '.join(top.index[:3])}), HHI {(top ** 2).sum():.0f}")

rows = f.reset_index().assign(level="format")
rows = pd.concat([rows, seg.reset_index().assign(level="segment"), sh.reset_index().assign(level="owner")])
rows.round(3).to_csv(OUT, index=False)
open(LOG, "w", encoding="utf-8").write("\n".join(out) + "\n")
