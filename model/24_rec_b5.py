### .venv\Scripts\python.exe model\24_rec_b5.py
# REC B5 (2026-12-03): which districts enter the district-level Spearman correlation of 15_alternatives.py (Seim sorting).
# Rule in 15_alternatives.py: dd = district aggregates of the 538 model stores, kept if n >= 5 stores. This script
# lists store counts per district of the 538 and the excluded ones. Out: model/data/rec_b5_log.txt
import numpy as np
import pandas as pd

OUT = "model/data/"
MIN_N = 5
log = open(OUT + "rec_b5_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); log.write(s + "\n"); log.flush()

st = pd.read_csv(OUT + "stores.csv", dtype={"id": str})
z = np.load(OUT + "calib_dist.npz", allow_pickle=True)
S = st[st.id.isin(list(z["ids"]))]
n = S.groupby("district").size().sort_values(ascending=False)
say(f"model stores {len(S)} in {len(n)} districts; rule n >= {MIN_N}: kept {(n >= MIN_N).sum()}, excluded {(n < MIN_N).sum()}")
say("kept:     " + ", ".join(f"{d} {k}" for d, k in n[n >= MIN_N].items()))
say("excluded: " + ", ".join(f"{d} {k}" for d, k in n[n < MIN_N].items()))
say(f"stores in excluded districts: {int(n[n < MIN_N].sum())}")
log.close()
