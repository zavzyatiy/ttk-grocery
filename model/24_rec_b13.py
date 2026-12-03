### .venv\Scripts\python.exe model\24_rec_b13.py
# REC B13 (2026-12-03): holding-level permutation test inside a segment. For the stores of holding h in segment c:
#   own   = median walking distance to the nearest OTHER store of the same holding and segment,
#   rival = median walking distance to the nearest store of another holding of the same segment,
#   D     = own - rival.
# A holding that decides for the whole network (cannibalisation counted, rivals' stores not) keeps its own stores
# farther apart than from rivals -> D > 0 beyond what the geography and group sizes give. Null: permute holding labels
# over the SAME addresses of segment c (counts kept). p = share of permutations with D_null >= D_obs.
# Distances: p7_graph + snapping as model/fig/f03_model.py (same node -> 0), the paper's walking graph.
# Out: model/data/rec_b13_log.txt, rec_b13_perm.csv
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
N_PERM = 10000
SEED = 20261203
log = open(D + "rec_b13_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); log.write(s + "\n"); log.flush()

st = pd.read_csv(D + "m0_stores.csv", dtype={"id": str})
own_of = pd.read_csv(D + "stores.csv", dtype={"id": str}).set_index("id").owner_group
st["owner"] = st.id.map(own_of)
assert st.owner.notna().all()
st["x"], st["y"] = to_m.transform(st.lon.values, st.lat.values)
z = np.load(D + "p7_graph.npz")
G = csr_matrix((z["data"], z["indices"], z["indptr"]), shape=(int(z["N"]), int(z["N"])))
_, _, _, snap = graph()
st["node"], st["snap"] = snap(st.x.values, st.y.values)
un, inv = np.unique(st.node.values, return_inverse=True)
DM = np.vstack([dijkstra(G, directed=False, indices=un[i:i + 40])[:, un] for i in range(0, len(un), 40)])
DS = DM[inv][:, inv] + st.snap.values[:, None] + st.snap.values[None, :]
np.fill_diagonal(DS, np.inf)
DS[(st.node.values[:, None] == st.node.values[None, :]) & ~np.eye(len(st), dtype=bool)] = 0.0
say(f"stores {len(st)}; N_PERM {N_PERM}, SEED {SEED}; holdings by segment: "
    + "; ".join(f"{c}: " + ", ".join(f"{o} {n}" for o, n in st[st.segment == c].owner.value_counts().items()) for c in SEGS))

def stats(Dc, lab, h):
    m = lab == h
    own = np.median(Dc[np.ix_(m, m)].min(1))
    riv = np.median(Dc[np.ix_(m, ~m)].min(1))
    return own, riv
rows = []
rng = np.random.default_rng(SEED)
for c in SEGS:
    idx = np.flatnonzero(st.segment.values == c)
    Dc = DS[np.ix_(idx, idx)]
    lab = st.owner.values[idx]
    hs = [h for h in pd.Series(lab).value_counts().index if (lab == h).sum() >= 5]
    obs = {h: stats(Dc, lab, h) for h in hs}
    null = {h: np.empty((N_PERM, 2)) for h in hs}
    for i in range(N_PERM):
        p = rng.permutation(lab)
        for h in hs:
            null[h][i] = stats(Dc, p, h)
    say(f"\nsegment {c} ({len(idx)} stores)")
    for h in hs:
        o, r = obs[h]; n = null[h]; dn = n[:, 0] - n[:, 1]
        pv = float((dn >= o - r).mean()); p_own = float((n[:, 0] >= o).mean())
        say(f"  {h} (n={int((lab == h).sum())}): own {o:.0f} m vs rival {r:.0f} m, D {o - r:+.0f} | null: own "
            f"{np.median(n[:, 0]):.0f}, rival {np.median(n[:, 1]):.0f}, D {np.median(dn):+.0f} [5-95%: "
            f"{np.quantile(dn, .05):+.0f}..{np.quantile(dn, .95):+.0f}] | p(D_null >= D_obs) {pv:.3f}; "
            f"p(own_null >= own_obs) {p_own:.3f}")
        rows.append(dict(seg=c, owner=h, n=int((lab == h).sum()), own=o, rival=r, D=o - r, null_own=np.median(n[:, 0]),
                         null_rival=np.median(n[:, 1]), null_D=np.median(dn), q05=np.quantile(dn, .05),
                         q95=np.quantile(dn, .95), p_D=pv, p_own=p_own, n_perm=N_PERM, seed=SEED))
pd.DataFrame(rows).to_csv(D + "rec_b13_perm.csv", index=False)
log.close()
