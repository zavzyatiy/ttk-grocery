### .venv\Scripts\python.exe model\19_exit_game.py
# P7 step 4 (owner 2026-11-30): EXIT as a strategy. Strategy of a chain = status quo | open one store at any of the 6 153
# strict feasible points | close one of its own stores. Everything else as in 17b_fullgame.py (same payoffs, same cache).
#  (1) preemption value, store by store: close store m with rivals passive vs close m and let each rival best-respond on
#      the map without m (sequential: exit, then the rival's reply); value of preemption = the difference.
#  (2) simultaneous games with exit: L, H — exact reaction functions over all rival choices (open / close / status quo);
#      M — best-response dynamics from random starts (equilibria verified exactly, list not guaranteed complete).
# Closing m: its buildings go to the nearest remaining store (old or new). For that, every store gets a sparse list
# "its buildings -> feasible points closer than their next nearest old store" (beyond the 17b cache radius).
# Approximation: if two adjacent stores close at once and a building loses both, points farther than its next-nearest
# old store are not considered for it (rare; logged).
# In : as 17b + model/data/calib_dist.npz, m0_profit.csv
# Out: model/data/p7_exit_preempt.csv, p7_exit_eq.csv, p7_exit_log.txt
import time
import numpy as np
import pandas as pd
import os
os.environ["PYTHONPATH"] = os.path.abspath("model")   # before the first worker starts: workers import model/p7_exitlib.py
from joblib import Parallel, delayed
from ckpt import ck                     # REC3: phase checkpoints when run by 25_rec3_chain.py (CKPT_DIR)

OUT = "model/data/"
MU, VAT, C0_MULT = 0.25, 1.10, 0.409172  # REC3 KM k + density-priced formats (was 0.403430)
MU_OF = {"DIAG_m12": 0.12, "DIAG_m08": 0.08}
MODELS = ["DIAG", "C0", "DIAG_m12", "DIAG_m08"]
SEGS = ["L", "M", "H"]
PLAYERS = {"L": [("X5", "Пятёрочка"), ("Магнит", "Магнит")],
           "M": [("Магнолия", "Магнолия"), ("X5", "Перекрёсток"), ("Сладкая жизнь", "Eurospar"), ("Лента", "Супер Лента")],
           "H": [("ВкусВилл", "ВкусВилл"), ("Магнит", "Азбука вкуса")]}
TIE_M = 0.5
N_JOBS, SBATCH = 8, 24
M_STARTS, M_ROUNDS, SEED = 300, 60, 0

log = open(OUT + "p7_exit_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

par = pd.read_csv(OUT + "params.csv")
PB = par[par.param == "P_bar_BASE"].set_index("variant").value.to_dict()
cat = pd.read_csv(OUT + "calib_c0_category.csv")
LAM = cat[(cat.variant == "VAT+MOSCOW") & (cat.scope == "all538")].set_index("segment").lambda_c.to_dict()
def mu(m): return MU_OF.get(m, MU)
def rho(m, c): return (C0_MULT if m == "C0" else LAM[c]) * PB[c] / VAT
st = pd.read_csv(OUT + "stores.csv", dtype={"id": str})
AREA = st.groupby("format").area_m2.agg(lambda s: s.mode().iloc[0]).to_dict()
g = np.load(OUT + "p7_graph.npz")
N = int(g["N"])
bn, bsd, DCUR, W = g["bn"], g["bsd"], g["dcur"], g["w"]
WO = {c: g[f"Wo_{c}"] for c in SEGS}
OWN = {c: list(g[f"own_{c}"]) for c in SEGS}
C = pd.read_csv(OUT + "p7_feasible.csv")
C = C[C.strict].reset_index(drop=True)
K, RD = len(C), C.r_d.values
z = np.load(OUT + "calib_dist.npz", allow_pickle=True)
DIST, ids = z["dist"], list(z["ids"])
S = pd.DataFrame({"id": ids}).merge(st[["id", "chain", "format", "segment", "owner_group", "district", "F_month"]],
                                     on="id", how="left")
NB = len(bn)

# ---------- cache (as 17b), column-sorted ----------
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
parts = ck("pairs", lambda: Parallel(n_jobs=N_JOBS)(delayed(pairs_chunk)(g["data"], g["indices"], g["indptr"], N, order[k::N_JOBS * 4],
                                                     bn, bsd, rad, C.node.values, C.snap_m.values, SBATCH)
                                for k in range(N_JOBS * 4)))
PR = np.concatenate([p[0] for p in parts]); PC = np.concatenate([p[1] for p in parts])
PD = np.concatenate([p[2] for p in parts])
o_ = np.lexsort((PR, PC)); PR, PC, PD = PR[o_], PC[o_], PD[o_]
CPTR = np.searchsorted(PC, np.arange(K + 1))
say(f"cache {len(PR):,} pairs in {time.time()-t0:.0f} s")

# ---------- per store: its buildings and their distances to points closer than the next nearest old store ----------
SEGCOL = {c: np.flatnonzero(S.segment.values == c) for c in SEGS}
def store_chunk(js, GD, GI, GP, n, DIST, DCUR, segcol, segidx, bn, bsd, cnode, csnap):
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    G_ = csr_matrix((GD, GI, GP), shape=(n, n))
    out = []
    for j in js:
        ci = segidx[j]
        aff = np.flatnonzero(DIST[:, j] <= DCUR[ci] + TIE_M)
        if len(aff) == 0:
            out.append((j, aff, np.zeros(0, int), np.zeros(0, int), np.zeros(0))); continue
        cols = segcol[ci][segcol[ci] != j]
        nd = DIST[aff][:, cols].astype(float).min(1)
        dd = dijkstra(G_, directed=False, indices=bn[aff], limit=float(nd.max()))
        Dm = dd[:, cnode] + csnap[None, :] + bsd[aff][:, None]
        r, k = np.nonzero(Dm < nd[:, None])
        out.append((j, aff, r, k, Dm[r, k]))
    return out
t0 = time.time()
segidx = np.array([SEGS.index(c) for c in S.segment])
segcol = [SEGCOL[c] for c in SEGS]
res = ck("stores", lambda: sum(Parallel(n_jobs=N_JOBS)(delayed(store_chunk)(js, g["data"], g["indices"], g["indptr"], N, DIST, DCUR, segcol,
                                                       segidx, bn, bsd, C.node.values, C.snap_m.values)
                                  for js in np.array_split(np.arange(len(S)), N_JOBS * 3)), []))
AFF, SP = {}, {}
for j, aff, r, k, d in res:
    AFF[j] = aff; SP[j] = (r, k, d)
say(f"per-store lists: {sum(len(v[0]) for v in SP.values()):,} pairs in {time.time()-t0:.0f} s")
order_j = np.arange(len(S))
APTR = np.r_[0, np.cumsum([len(AFF[j]) for j in order_j])]
SPTR = np.r_[0, np.cumsum([len(SP[j][0]) for j in order_j])]
np.savez(OUT + "p7_exit_cache.npz", PR=PR, PC=PC, PD=PD, CPTR=CPTR, APTR=APTR, SPTR=SPTR,
         AFF=np.concatenate([AFF[j] for j in order_j]), SR=np.concatenate([SP[j][0] for j in order_j]),
         SK=np.concatenate([SP[j][1] for j in order_j]), SD=np.concatenate([SP[j][2] for j in order_j]))
import p7_exitlib as L_

# ---------- 1. preemption value, store by store ----------
say("\n=== 1. exit with rivals passive vs exit followed by the best reply of a rival (preemption) ===")
PRE = []
for mdl in ["DIAG", "DIAG_m12"]:
    t0 = time.time()
    PRE += ck(f"pre_{mdl}", lambda: sum(Parallel(n_jobs=N_JOBS)(delayed(L_.preempt_chunk)(js, mdl)
                                       for js in np.array_split(np.arange(len(S)), N_JOBS * 3)), []))
    P_ = pd.DataFrame([r for r in PRE if r["model"] == mdl])
    say(f"  {mdl} ({time.time()-t0:.0f} s): exit pays with rivals passive {int((P_.exit_passive > 0).sum())} / {len(P_)}; "
        f"after the rival's best reply {int((P_.exit_with_reply > 0).sum())}; median preemption value "
        f"{P_.preemption.median()/1e6:.2f} M₽/mo (p90 {P_.preemption.quantile(.9)/1e6:.2f}); by owner: "
        + ", ".join(f"{k} {int((d.exit_passive>0).sum())}->{int((d.exit_with_reply>0).sum())}"
                    for k, d in P_.groupby("owner")))
pd.DataFrame(PRE).to_csv(OUT + "p7_exit_preempt.csv", index=False)

# ---------- 2. games with exit ----------
EQ = []
for c in ["L", "H"]:
    ci = SEGS.index(c)
    A_, B_ = PLAYERS[c]
    chA = [-1] + list(range(K)) + list(K + L_.OWNCOL[(c, A_[0])])
    chB = [-1] + list(range(K)) + list(K + L_.OWNCOL[(c, B_[0])])
    for mdl in MODELS:
        t0 = time.time()
        RA = ck(f"ra_{c}_{mdl}", lambda: sum(Parallel(n_jobs=N_JOBS)(delayed(L_.react_chunk)(ci, c, 0, 1, b, mdl) for b in np.array_split(chB, N_JOBS * 4)), []))
        RB = ck(f"rb_{c}_{mdl}", lambda: sum(Parallel(n_jobs=N_JOBS)(delayed(L_.react_chunk)(ci, c, 1, 0, b, mdl) for b in np.array_split(chA, N_JOBS * 4)), []))
        bra = {int(y): (int(s), v + cm) for y, s, v, cm in RA}
        brb = {int(y): (int(s), v + cm) for y, s, v, cm in RB}
        eqs = [(bra[y][0], y) for y in chB if bra[y][0] in brb and brb[bra[y][0]][0] == y]
        nclose = sum(1 for y in chB if bra[y][0] >= K), sum(1 for y in chA if brb[y][0] >= K)
        say(f"\n=== {c} {mdl} with exit ({time.time()-t0:.0f} s): pure equilibria {len(eqs)}; best reply is a closure for "
            f"{nclose[0]} / {nclose[1]} of rival choices ===")
        for xa, yb in eqs:
            say(f"     {A_[0]}: {L_.sname(xa)}; {B_[0]}: {L_.sname(yb)} | M₽/mo {A_[0]} {bra[yb][1]/1e6:+.2f}, {B_[0]} {brb[xa][1]/1e6:+.2f}")
            EQ.append(dict(seg=c, model=mdl, method="reaction functions with exit (exact)", n_found=len(eqs),
                           profile=f"{A_[0]}: {L_.sname(xa)}; {B_[0]}: {L_.sname(yb)}",
                           payoffs=f"{A_[0]} {bra[yb][1]/1e6:+.2f}; {B_[0]} {brb[xa][1]/1e6:+.2f}"))
        if not eqs:
            EQ.append(dict(seg=c, model=mdl, method="reaction functions with exit (exact)", n_found=0,
                           profile="no pure equilibrium"))

c = "M"; ci = SEGS.index(c)
for mdl in MODELS:
    t0 = time.time()
    out = ck(f"m_{mdl}", lambda: Parallel(n_jobs=N_JOBS)(delayed(L_.dynamics)(ci, c, mdl, SEED + s) for s in range(M_STARTS)))
    found = {}
    for prof, pays in out:
        if prof is not None:
            found.setdefault(prof, [pays, 0])[1] += 1
    say(f"\n=== M {mdl} with exit: {M_STARTS} starts in {time.time()-t0:.0f} s -> {len(found)} equilibria, "
        f"{sum(1 for r in out if r[0] is None)} runs without convergence ===")
    for prof, (pays, hits) in sorted(found.items(), key=lambda kv: -kv[1][1])[:6]:
        desc = "; ".join(f"{o}: {L_.sname(s)}" for (o, _), s in zip(PLAYERS[c], prof))
        pv = "; ".join(f"{o} {v/1e6:+.2f}" for (o, _), v in zip(PLAYERS[c], pays))
        say(f"     [{hits}] {desc} | M₽/mo {pv}")
        EQ.append(dict(seg=c, model=mdl, method=f"BR dynamics with exit, {M_STARTS} starts", n_found=len(found),
                       hits=hits, profile=desc, payoffs=pv))
pd.DataFrame(EQ).to_csv(OUT + "p7_exit_eq.csv", index=False)
say("\nwritten: p7_exit_preempt.csv, p7_exit_eq.csv")
