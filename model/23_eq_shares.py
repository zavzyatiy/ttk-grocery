### .venv\Scripts\python.exe model\23_eq_shares.py
# P7f. Owner shares of segment demand (L: X5 vs Магнит, H: ВкусВилл vs Магнит/Азбука) in the status quo, in the pure
# equilibria of the whole-map location game (17b_fullgame.py) and in the one-entrant counterfactuals:
#   "only B enters" = B's best reply to A's status quo (what A defends against), "only A enters" likewise.
# share_o = sum_b W_c[b] * Wo[b, o] / sum_b W_c[b]  (nearest-store assignment on the walking graph, as in 17b).
# Cache and state() are copied from 17b_fullgame.py (sections 1-2), not imported (linear script).
# Checks: (1) equilibria recovered from the reaction functions = nodes in p7_full_eq.csv;
#         (2) A's demand loss when B enters at y = column "loss" of p7_full_react_<seg>.csv;
#         (3) status-quo shares vs per-store demand Q of m0_stores.csv summed by owner (in-ring stores only).
# In : model/data/p7_graph.npz, p7_feasible.csv, p7_full_react_L.csv, p7_full_react_H.csv, p7_full_eq.csv,
#      m0_stores.csv, stores.csv
# Out: model/data/p7_eq_shares.csv, p7_eq_shares_log.txt
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

OUT = "model/data/"
SEGS = ["L", "M", "H"]
MODELS = ["DIAG", "C0", "M0", "FMT", "DIAG_m12", "DIAG_m08"]
PLAYERS = {"L": [("X5", "Пятёрочка"), ("Магнит", "Магнит")],
           "H": [("ВкусВилл", "ВкусВилл"), ("Магнит", "Азбука вкуса")]}
N_JOBS = 8
SBATCH = 24

log = open(OUT + "p7_eq_shares_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

# ---------- inputs (as 17b) ----------
g = np.load(OUT + "p7_graph.npz")
N = int(g["N"])
bn, bsd, DCUR, W = g["bn"], g["bsd"], g["dcur"], g["w"]
WO = {c: g[f"Wo_{c}"] for c in SEGS}
OWN = {c: list(g[f"own_{c}"]) for c in SEGS}
C = pd.read_csv(OUT + "p7_feasible.csv")
C = C[C.strict].reset_index(drop=True)
K = len(C)
NODE2K = {int(n): k for k, n in enumerate(C.node.values)}
assert len(NODE2K) == K
say(f"strict feasible points {K}; buildings {len(bn)}")

# ---------- 1. cache (copied from 17b) ----------
def pairs_chunk(A_data, A_ind, A_ptr, n, bidx, bnode, bsnap, rad, cnode, csnap, batch):
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    G_ = csr_matrix((A_data, A_ind, A_ptr), shape=(n, n))
    R, Cc, D = [], [], []
    for a in range(0, len(bidx), batch):
        ii = bidx[a:a + batch]
        dd = dijkstra(G_, directed=False, indices=bnode[ii], limit=float(rad[ii].max()))
        Dm = dd[:, cnode] + csnap[None, :] + bsnap[ii][:, None]
        r, k = np.nonzero(Dm < rad[ii][:, None])
        R.append(ii[r]); Cc.append(k); D.append(Dm[r, k])
    return np.concatenate(R), np.concatenate(Cc), np.concatenate(D)

t0 = time.time()
rad = DCUR.max(0)
order = np.argsort(rad)
chunks = [order[k::N_JOBS * 4] for k in range(N_JOBS * 4)]
parts = Parallel(n_jobs=N_JOBS)(delayed(pairs_chunk)(g["data"], g["indices"], g["indptr"], N, ch, bn, bsd, rad,
                                                     C.node.values, C.snap_m.values, SBATCH) for ch in chunks)
PR = np.concatenate([p[0] for p in parts]); PC = np.concatenate([p[1] for p in parts])
PD = np.concatenate([p[2] for p in parts])
o_ = np.lexsort((PR, PC))
PR, PC, PD = PR[o_], PC[o_], PD[o_]
CPTR = np.searchsorted(PC, np.arange(K + 1))
say(f"cache: {len(PR):,} building-point pairs in {time.time()-t0:.0f} s")

# ---------- 2. state after new stores (copied from 17b) ----------
def state(ci, c, stores):
    dc = DCUR[ci].copy(); Wo = WO[c].copy(); newpt = np.full(len(bn), -1)
    grp = {}
    for oi, k in stores:
        grp.setdefault(k, []).append(oi)
    for k, owners in grp.items():
        sl = slice(CPTR[k], CPTR[k + 1])
        r, d = PR[sl], PD[sl]
        take = d < dc[r]
        r, d = r[take], d[take]
        dc[r] = d; newpt[r] = k
        Wo[r] = 0.0
        for oi in owners:
            Wo[r, oi] += 1.0 / len(owners)
    return dc, Wo, newpt

def shares(ci, c, stores):
    _, Wo, _ = state(ci, c, stores)
    return W[ci] @ Wo / W[ci].sum(), Wo

def where(k):
    return "status quo" if k < 0 else C.district[k]

# ---------- 3. scenarios per segment x model ----------
eqf = pd.read_csv(OUT + "p7_full_eq.csv")
m0 = pd.read_csv(OUT + "m0_stores.csv", dtype={"id": str})
st = pd.read_csv(OUT + "stores.csv", dtype={"id": str})
m0 = m0.merge(st[["id", "owner_group"]], on="id", how="left")
rows = []
for c in ["L", "H"]:
    ci = SEGS.index(c)
    (A, fa), (B, fb) = PLAYERS[c]
    ia, ib = OWN[c].index(A), OWN[c].index(B)
    rf = pd.read_csv(OUT + f"p7_full_react_{c}.csv")
    ra, rb = rf[rf.player == A].set_index("rival"), rf[rf.player == B].set_index("rival")
    say(f"\n=== {c}: {A} ({fa}) vs {B} ({fb}); segment demand {W[ci].sum():,.0f} ===")

    sq, Wo_sq = shares(ci, c, [])
    q = m0[m0.segment == c].groupby("owner_group").Q.sum()
    say(f"  status quo shares: {A} {sq[ia]:.4f}, {B} {sq[ib]:.4f} (sum {sq.sum():.6f}); "
        f"check m0_stores Q (in-ring stores): " + ", ".join(f"{o} {v/q.sum():.4f}" for o, v in q.items()))

    cache = {}
    def get(ka, kb):
        key = (ka, kb)
        if key not in cache:
            stores = ([(ia, ka)] if ka >= 0 else []) + ([(ib, kb)] if kb >= 0 else [])
            s, Wo = shares(ci, c, stores)
            # check (2): A's loss from B alone and B's loss from A alone = react "loss"
            if ka < 0 and kb >= 0:
                la = W[ci] @ (Wo_sq[:, ia] - Wo[:, ia])
                assert abs(la - ra.loss[kb]) < 1e-3 * max(1.0, la), (la, ra.loss[kb])
            if kb < 0 and ka >= 0:
                lb = W[ci] @ (Wo_sq[:, ib] - Wo[:, ib])
                assert abs(lb - rb.loss[ka]) < 1e-3 * max(1.0, lb), (lb, rb.loss[ka])
            cache[key] = s
        return cache[key]

    for mdl in MODELS:
        bra, brb = ra[f"br_{mdl}"].astype(int), rb[f"br_{mdl}"].astype(int)
        eqs = [(int(bra[y]), int(y)) for y in rb.index if brb[int(bra[y])] == y]
        # check (1): same equilibria as p7_full_eq.csv
        e = eqf[(eqf.seg == c) & (eqf.model == mdl) & eqf[A].notna()]
        ref = sorted((NODE2K.get(int(x), -1) if x >= 0 else -1, NODE2K.get(int(y), -1) if y >= 0 else -1)
                     for x, y in zip(e[A], e[B]))
        assert sorted(eqs) == ref, (c, mdl, eqs, ref)
        scen = [("status quo", -1, -1),
                (f"only {B} enters (best reply to {A} status quo)", -1, int(brb[-1])),
                (f"only {A} enters (best reply to {B} status quo)", int(bra[-1]), -1)]
        scen += [(f"equilibrium {j + 1} of {len(eqs)}", xa, yb) for j, (xa, yb) in enumerate(eqs)]
        if not eqs:
            say(f"  {mdl}: no pure equilibrium (counterfactuals only)")
        for name, ka, kb in scen:
            s = get(ka, kb)
            rows.append(dict(seg=c, model=mdl, scenario=name, n_eq=len(eqs), point_A=where(ka), point_B=where(kb),
                             owner_A=A, owner_B=B, share_A=s[ia], share_B=s[ib],
                             dpp_A_vs_sq=100 * (s[ia] - sq[ia]), dpp_B_vs_sq=100 * (s[ib] - sq[ib]),
                             demand_A=s[ia] * W[ci].sum(), demand_B=s[ib] * W[ci].sum()))
            say(f"  {mdl:9s} {name:55s} {A}->{where(ka):22s} {B}->{where(kb):22s} | "
                f"{A} {100*s[ia]:6.2f} % ({100*(s[ia]-sq[ia]):+5.2f} pp), {B} {100*s[ib]:6.2f} % ({100*(s[ib]-sq[ib]):+5.2f} pp)")

pd.DataFrame(rows).to_csv(OUT + "p7_eq_shares.csv", index=False)
say("\nchecks passed: equilibria = p7_full_eq.csv; one-entrant losses = react 'loss'")
say("written: p7_eq_shares.csv, p7_eq_shares_log.txt")
