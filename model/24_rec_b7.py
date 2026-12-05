### .venv\Scripts\python.exe model\24_rec_b7.py
# REC B7 (2026-12-03): concentration inside TTK by owner group from ONE script, with and without the Moscow level
# coefficient k (level_coef.csv value / low / high), same store set as the paper (f00_common.stores_ttk: in_ttk, no
# Фасоль; 538 stores) and same formulas as f02_stage2.conc. Owner rule 03.12: the paper uses only k-corrected shares;
# this log is the source of the one sentence "без поправки лидировал бы Магнит".
# Out: model/data/rec_b7_log.txt, rec_b7_conc.csv
import numpy as np
import pandas as pd

D = "model/data/"
log = open(D + "rec_b7_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); log.write(s + "\n"); log.flush()

s = pd.read_csv(D + "stores.csv", dtype={"id": str})
s = s[s.in_ttk & (s.format != "Фасоль")].copy()
K = pd.read_csv(D + "level_coef.csv").query("param == 'k_moscow'").set_index("format")
s["rev_none"] = s.rev_year_mln
for col in ["value", "low", "high"]:
    s[f"rev_{col}"] = s.rev_year_mln * s.format.map(K[col])
say(f"stores {len(s)}, owner groups {s.owner_group.nunique()}; revenue bn rub/yr: none {s.rev_none.sum()/1e3:.1f}, "
    f"k base {s.rev_value.sum()/1e3:.1f} (+{(s.rev_value.sum()/s.rev_none.sum()-1)*100:.1f}%), "
    f"low {s.rev_low.sum()/1e3:.1f}, high {s.rev_high.sum()/1e3:.1f}")
rows = []
for col in ["none", "value", "low", "high"]:
    g = s.groupby("owner_group")[f"rev_{col}"].sum()
    sh = (g / g.sum()).sort_values(ascending=False)
    hhi = float((sh ** 2).sum())
    say(f"\nk = {col}: HHI {hhi:.3f} (1/HHI {1/hhi:.1f}), CR1 {sh.iloc[0]*100:.1f}%, CR3 {sh.iloc[:3].sum()*100:.1f}%")
    say("   " + ", ".join(f"{o} {v*100:.1f}%" for o, v in sh.items()))
    for o, v in sh.items():
        rows.append(dict(k=col, owner=o, share=v, HHI=hhi, CR3=sh.iloc[:3].sum()))
n = s.groupby("owner_group").size().sort_values(ascending=False)
say("\nby store count: " + ", ".join(f"{o} {v} ({v/len(s)*100:.1f}%)" for o, v in n.items())
    + f"; HHI {float(((n/len(s))**2).sum()):.3f}")
# TXT3 04.12 (teammate): per-store spread with the same k as the shares (main text 2.1 and 3.4)
f = s.groupby("format")[["rev_none", "rev_value"]].mean().sort_values("rev_value")
say("\nrevenue per store by format, mln rub/yr (none -> with k): " + ", ".join(
    f"{i} {r.rev_none:.1f} -> {r.rev_value:.1f}" for i, r in f.iterrows()))
for col in ["rev_none", "rev_value"]:
    say(f"{col}: max/min {f[col].max()/f[col].min():.2f} ({f[col].idxmax()} {f[col].max():.1f} = "
        f"{f[col].max()/12:.1f}/month, {f[col].idxmin()} {f[col].min():.1f} = {f[col].min()/12:.2f}/month)")
pd.DataFrame(rows).to_csv(D + "rec_b7_conc.csv", index=False)
log.close()
