### .venv\Scripts\python.exe model\24_rec_b11.py
# REC B11 (2026-12-03): one permutation test for the same-segment NN distance, to replace two differing runs:
#   tab:m:spacing (model/fig/f03_model.py, SEED 7, 2000 perms, p7_graph, stores in one graph node -> distance 0)
#   spacing_log.txt (model/09_spacing.py, SEED 1, 2000 perms, own graph build, same node -> snap_i + snap_j).
# Here: the f03 graph and distances (what the paper's table uses), fixed SEED, N_PERM = 20000 (Monte Carlo s.e. of p
# about 0.004 at p = 0.5); also the 09 rule for stores in one node, to show how much the rule matters.
# Out: model/data/rec_b11_log.txt, rec_b11_perm.csv
import os
import sys
sys.path.insert(0, os.path.abspath("model/fig"))
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from f00_common import graph, to_m

D = "model/data/"
SEGS = ["L", "M", "H"]
N_PERM = 20000
SEED = 20261203
log = open(D + "rec_b11_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); log.write(s + "\n"); log.flush()

st = pd.read_csv(D + "m0_stores.csv", dtype={"id": str})
st["x"], st["y"] = to_m.transform(st.lon.values, st.lat.values)
z = np.load(D + "p7_graph.npz")
G = csr_matrix((z["data"], z["indices"], z["indptr"]), shape=(int(z["N"]), int(z["N"])))
_, _, _, snap = graph()
st["node"], st["snap"] = snap(st.x.values, st.y.values)
un, inv = np.unique(st.node.values, return_inverse=True)
DM = np.vstack([dijkstra(G, directed=False, indices=un[i:i + 40])[:, un] for i in range(0, len(un), 40)])
DB = DM[inv][:, inv] + st.snap.values[:, None] + st.snap.values[None, :]       # rule 09: snap both ends
np.fill_diagonal(DB, np.inf)
DA = DB.copy()                                                                  # rule f03: same node -> 0
DA[(st.node.values[:, None] == st.node.values[None, :]) & ~np.eye(len(st), dtype=bool)] = 0.0
same = int(((st.node.values[:, None] == st.node.values[None, :]).sum() - len(st)) / 2)
say(f"stores {len(st)}, graph nodes {len(un)}, store pairs sharing a node {same}; N_PERM {N_PERM}, SEED {SEED}")
lab = st.segment.values

rows = []
for name, DS in [("f03 rule (same node = 0), = tab:m:spacing", DA), ("09 rule (same node = snap sum)", DB)]:
    def nn_med(labels, a):
        m = labels == a
        return np.median(DS[np.ix_(m, m)].min(1))
    rng = np.random.default_rng(SEED)
    null = {c: np.empty(N_PERM) for c in SEGS}
    for i in range(N_PERM):
        p = rng.permutation(lab)
        for c in SEGS:
            null[c][i] = nn_med(p, c)
    say(f"\n{name}")
    for c in SEGS:
        o = nn_med(lab, c); n = null[c]; pv = (n >= o).mean()
        say(f"  {c}: observed {o:.0f} m | null median {np.median(n):.0f} [5-95%: {np.quantile(n, .05):.0f}-"
            f"{np.quantile(n, .95):.0f}] | ratio {o/np.median(n):.2f} | p(null >= obs) {pv:.3f} "
            f"(MC s.e. {np.sqrt(pv*(1-pv)/N_PERM):.3f})")
        rows.append(dict(rule=name, seg=c, observed=o, null_median=np.median(n), q05=np.quantile(n, .05),
                         q95=np.quantile(n, .95), p=pv, n_perm=N_PERM, seed=SEED))
pd.DataFrame(rows).to_csv(D + "rec_b11_perm.csv", index=False)
log.close()
