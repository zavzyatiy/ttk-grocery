### .venv\Scripts\python.exe model\17b_fullgame.py
# P7 step 2b. Location game on the WHOLE feasible set (owner 2026-11-29; replaces the 6-point games of 17_game.py B).
# Strategy of a chain = status quo (open nothing) or one new store at any STRICT feasible point (6 153).
# Payoff vs status quo: Pi_o = -MU*rho*loss_o(rivals' new stores) + [MU*rho*cap_others_o(x | rivals) - r_d(x)*S_o]
#   cap_others = demand the new store takes from OTHER owners on the map that already includes the rivals' new stores
#   (own capture = cannibalisation: no revenue). Two new stores on one point split its catchment equally (M0 rule).
# Cache: for every building all feasible points within its radius max_c dcur_c (a point farther than the current
#   nearest store can never take the building) -> sparse pairs; any best response = a weighted sum over cached pairs.
# L, H (two owners): full reaction functions BR_o(y) for every rival choice y -> all pure Nash = crossings (exact).
# M (four owners): best-response dynamics from random starts (stochastic search; equilibria verified exactly; the
#   found set is not guaranteed to be complete).
# Status quo: entry is optimal iff rho > rho* = min_x r_d(x) S / (MU * cap_others(x)); reported as rho*/rho.
# In : model/data/p7_graph.npz, p7_feasible.csv (16_candidates.py), params.csv, calib_c0_category.csv, calib_c0.csv,
#      stores.csv
# Out: model/data/p7_full_react_<seg>.csv (reaction functions, L/H), p7_full_eq.csv (all equilibria, all segments x
#      models), p7_full_statusquo.csv, p7_full_log.txt
import time
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, coo_matrix
from joblib import Parallel, delayed
from ckpt import ck                     # REC3: phase checkpoints when run by 25_rec3_chain.py (CKPT_DIR)

OUT = "model/data/"
MU = 0.25
VAT = 1.10
C0_MULT = 0.409172  # REC3 KM k + density-priced formats (was 0.403430)
SEGS = ["L", "M", "H"]
MODELS = ["DIAG", "C0", "M0", "FMT", "DIAG_m12", "DIAG_m08"]
# alternative model (owner 2026-11-29): margin net of store opex from IFRS 2024 (smart-lab, KNOWLEDGE): gross 24-25 %
# (BASE) | minus staff ~12 % (staff is a store-level cost) | minus all cash opex ~8 % (lower bound: HQ/logistics included)
MU_OF = {"DIAG_m12": 0.12, "DIAG_m08": 0.08}
def mu(model):
    return MU_OF.get(model, MU)
PLAYERS = {"L": [("X5", "Пятёрочка"), ("Магнит", "Магнит")],
           "M": [("Магнолия", "Магнолия"), ("X5", "Перекрёсток"), ("Сладкая жизнь", "Eurospar"), ("Лента", "Супер Лента")],
           "H": [("ВкусВилл", "ВкусВилл"), ("Магнит", "Азбука вкуса")]}
N_JOBS = 8 
SBATCH = 24
M_STARTS = 400                  # random starts of best-response dynamics in M
M_ROUNDS = 60
SEED = 0

log = open(OUT + "p7_full_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

# ---------- inputs ----------
par = pd.read_csv(OUT + "params.csv")
PB = par[par.param == "P_bar_BASE"].set_index("variant").value.to_dict()
cat = pd.read_csv(OUT + "calib_c0_category.csv")
LAM = cat[(cat.variant == "VAT+MOSCOW") & (cat.scope == "all538")].set_index("segment").lambda_c.to_dict()
cf = pd.read_csv(OUT + "calib_c0.csv")
LAMF = dict(zip(cf.format, cf.ratio_M0))              # reported / model revenue per format (sensitivity FMT)
def rho(model, c, f):
    model = model.split("_m")[0]
    return {"DIAG": LAM[c] * PB[c] / VAT, "C0": C0_MULT * PB[c] / VAT, "M0": PB[c], "FMT": LAMF[f] * PB[c] / VAT}[model]
st = pd.read_csv(OUT + "stores.csv", dtype={"id": str})
AREA = st.groupby("format").area_m2.agg(lambda s: s.mode().iloc[0]).to_dict()

g = np.load(OUT + "p7_graph.npz")
N = int(g["N"])
bn, bsd, DCUR, W = g["bn"], g["bsd"], g["dcur"], g["w"]
WO = {c: g[f"Wo_{c}"] for c in SEGS}
OWN = {c: list(g[f"own_{c}"]) for c in SEGS}
C = pd.read_csv(OUT + "p7_feasible.csv")
C = C[C.strict].reset_index(drop=True)
K = len(C)
RD = C.r_d.values
say(f"strategies per chain: status quo + {K} strict feasible points; buildings {len(bn)}")

# ---------- 1. cache: building x feasible point distances within the building's radius ----------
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
        R.append(ii[r]); Cc.append(k); D.append(Dm[r, k])                       # float64: ties with dcur must stay exact
    return np.concatenate(R), np.concatenate(Cc), np.concatenate(D)

t0 = time.time()
rad = DCUR.max(0)
order = np.argsort(rad)
chunks = [order[k::N_JOBS * 4] for k in range(N_JOBS * 4)]
parts = ck("pairs", lambda: Parallel(n_jobs=N_JOBS)(delayed(pairs_chunk)(g["data"], g["indices"], g["indptr"], N, ch, bn, bsd, rad,
                                                     C.node.values, C.snap_m.values, SBATCH) for ch in chunks))
PR = np.concatenate([p[0] for p in parts]); PC = np.concatenate([p[1] for p in parts])
PD = np.concatenate([p[2] for p in parts])
o_ = np.lexsort((PR, PC))                                   # sorted by point -> column slices
PR, PC, PD = PR[o_], PC[o_], PD[o_]
CPTR = np.searchsorted(PC, np.arange(K + 1))
say(f"cache: {len(PR):,} building-point pairs in {time.time()-t0:.0f} s ({len(PR)/len(bn):.0f} points per building)")
# check against 16_candidates screening (same strict points): dQ with the current map
for ci, c in enumerate(SEGS):
    m = PD < DCUR[ci][PR]
    dq = np.bincount(PC[m], weights=W[ci][PR[m]], minlength=K)
    say(f"  check {c}: max |dQ cache - p7_feasible| = {np.abs(dq - C[f'{c}_dQ'].values).max():.6f}")

# ---------- 2. state of a segment after new stores; capture from others for every point ----------
def state(ci, c, stores):
    """stores: list of (owner index, point). Returns dcur, owner shares Wo, newpt (-1 = old store), loss per owner"""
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

def cap_others(ci, oi, dc, Wo, newpt, stores):
    """demand a new store of owner oi at every point takes from other owners, given the state (incl. same-point split)"""
    m = PD < dc[PR]
    cap = np.bincount(PC[m], weights=W[ci][PR[m]] * (1.0 - Wo[PR[m], oi]), minlength=K)
    occ = {}
    for o2, k in stores:
        occ.setdefault(k, []).append(o2)
    for k, owners in occ.items():                           # joining an occupied point: 1/(n+1) of its catchment
        r = np.flatnonzero(newpt == k)
        cap[k] = (W[ci][r] * (1.0 - Wo[r, oi])).sum() / (len(owners) + 1)
    return cap

def loss(ci, oi, Wo):
    return W[ci] @ (WO[SEGS[ci]][:, oi] - Wo[:, oi])

# ---------- 3. status quo: when is "open nothing" optimal? ----------
say("\n=== status quo (no rival entry): entry optimal iff rho > rho* = min_x r S / (MU cap_others) ===")
sq = []
for ci, c in enumerate(SEGS):
    dc, Wo, npt = state(ci, c, [])
    for o, f in PLAYERS[c]:
        oi = OWN[c].index(o)
        cap = cap_others(ci, oi, dc, Wo, npt, [])
        rstar = np.where(cap > 0, RD * AREA[f] / (MU * np.maximum(cap, 1e-9)), np.inf)
        k = int(np.argmin(rstar))
        row = dict(seg=c, owner=o, format=f, S=AREA[f], rho_star=rstar[k], point_star=C.district[k],
                   cap_at_star=cap[k], rent_at_star=RD[k] * AREA[f])
        for mdl in MODELS:
            row[f"rho_{mdl}"] = rho(mdl, c, f)
            row[f"ratio_{mdl}"] = rstar[k] * (MU / mu(mdl)) / rho(mdl, c, f)   # < 1: entry pays; status quo if > 1
        sq.append(row)
        say(f"  {c} {o}/{f}: rho* {rstar[k]:,.0f} ₽/buyer at {C.district[k]} (cap {cap[k]:,.0f}); rho*/rho: "
            + ", ".join(f"{mdl} {row[f'ratio_{mdl}']:.2f}" for mdl in MODELS))
        gv = MU * rho("DIAG", c, f) * cap - RD * AREA[f]
        kb = int(np.argmax(gv))
        dq_new = np.bincount(PC[PD < DCUR[ci][PR]], weights=W[ci][PR[PD < DCUR[ci][PR]]], minlength=K)[kb]
        rep = cf.set_index("format").loc[f]
        avg = rep.rev_rep / rep.n                                   # reported revenue per store, ₽/month (Moscow k, ex VAT)
        row.update(best_point=C.district[kb], best_new_demand=dq_new, best_store_revenue=rho("DIAG", c, f) * dq_new,
                   avg_reported_store_revenue=avg, revenue_ratio=rho("DIAG", c, f) * dq_new / avg)
        say(f"     capacity check: best new {f} (DIAG) sells {rho('DIAG', c, f)*dq_new/1e6:.1f} M₽/mo = "
            f"{rho('DIAG', c, f)*dq_new/avg:.1f} x the reported average {f} ({avg/1e6:.1f} M₽/mo)")
pd.DataFrame(sq).to_csv(OUT + "p7_full_statusquo.csv", index=False)

# ---------- 4. L, H: full reaction functions ----------
def react_chunk(ci, c, me, rival, ys):
    """for rival choices ys (-1 = status quo): my capture vector argmax per model"""
    oi, ri = OWN[c].index(me[0]), OWN[c].index(rival[0])
    out = []
    for y in ys:
        stores = [] if y < 0 else [(ri, y)]
        dc, Wo, npt = state(ci, c, stores)
        cap = cap_others(ci, oi, dc, Wo, npt, stores)
        ls = loss(ci, oi, Wo)
        row = [y, ls]
        for mdl in MODELS:
            gv = mu(mdl) * rho(mdl, c, me[1]) * cap - RD * AREA[me[1]]
            k = int(np.argmax(gv))
            best = (k, gv[k]) if gv[k] > 0 else (-1, 0.0)
            row += [best[0], best[1]]
        out.append(row)
    return out

EQ = []
for c in ["L", "H"]:
    ci = SEGS.index(c)
    A, B = PLAYERS[c]
    t0 = time.time()
    ys = np.arange(-1, K)
    blocks = np.array_split(ys, N_JOBS * 4)
    RA = ck(f"ra_{c}", lambda: sum(Parallel(n_jobs=N_JOBS)(delayed(react_chunk)(ci, c, A, B, b) for b in blocks), []))
    RB = ck(f"rb_{c}", lambda: sum(Parallel(n_jobs=N_JOBS)(delayed(react_chunk)(ci, c, B, A, b) for b in blocks), []))
    cols = ["rival", "loss"] + sum([[f"br_{m}", f"gain_{m}"] for m in MODELS], [])
    RA, RB = pd.DataFrame(RA, columns=cols), pd.DataFrame(RB, columns=cols)
    say(f"\n=== {c}: reaction functions {A[0]} and {B[0]} on {K + 1} choices each: {time.time()-t0:.0f} s ===")
    pd.concat([RA.assign(player=A[0]), RB.assign(player=B[0])]).to_csv(OUT + f"p7_full_react_{c}.csv", index=False)
    ia, ib = RA.set_index("rival"), RB.set_index("rival")
    for mdl in MODELS:
        bra, brb = ia[f"br_{mdl}"].astype(int), ib[f"br_{mdl}"].astype(int)
        eqs = [(int(bra[y]), int(y)) for y in ys if brb[int(bra[y])] == y]
        nsq = int((bra == -1).sum()), int((brb == -1).sum())
        say(f"  {mdl}: pure equilibria {len(eqs)}; status quo is the best reply to {nsq[0]} / {nsq[1]} of rival choices")
        for xa, yb in eqs:
            pa = -mu(mdl) * rho(mdl, c, A[1]) * ia.loss[yb] + ia[f"gain_{mdl}"][yb]
            pb = -mu(mdl) * rho(mdl, c, B[1]) * ib.loss[xa] + ib[f"gain_{mdl}"][xa]
            da = "status quo" if xa < 0 else C.district[xa]
            db = "status quo" if yb < 0 else C.district[yb]
            say(f"     {A[0]} -> {da}, {B[0]} -> {db} | payoff vs status quo M₽/mo: {A[0]} {pa/1e6:+.2f}, {B[0]} {pb/1e6:+.2f}")
            EQ.append(dict(seg=c, model=mdl, method="reaction functions (exact)", n_found=len(eqs),
                           **{f"{o}": (-1 if k < 0 else int(C.node[k])) for (o, _), k in zip([A, B], [xa, yb])},
                           profile=f"{A[0]}→{da}; {B[0]}→{db}", payoffs=f"{A[0]} {pa/1e6:+.2f}; {B[0]} {pb/1e6:+.2f}"))
        if not eqs:
            EQ.append(dict(seg=c, model=mdl, method="reaction functions (exact)", n_found=0, profile="no pure equilibrium"))

# ---------- 5. M: best-response dynamics from random starts ----------
def br_one(ci, c, p, prof, mdl):
    players = PLAYERS[c]
    oi = OWN[c].index(players[p][0])
    others = [(OWN[c].index(players[q][0]), k) for q, k in enumerate(prof) if q != p and k >= 0]
    dc, Wo, npt = state(ci, c, others)
    cap = cap_others(ci, oi, dc, Wo, npt, others)
    gv = mu(mdl) * rho(mdl, c, players[p][1]) * cap - RD * AREA[players[p][1]]
    k = int(np.argmax(gv))
    cur = gv[prof[p]] if prof[p] >= 0 else 0.0
    best_k, best_v = (k, gv[k]) if gv[k] > 0 else (-1, 0.0)
    return best_k, best_v, cur, -mu(mdl) * rho(mdl, c, players[p][1]) * loss(ci, oi, Wo)

def dynamics(ci, c, mdl, seed):
    rng = np.random.default_rng(seed)
    n = len(PLAYERS[c])
    prof = [int(rng.integers(-1, K)) for _ in range(n)]
    for rnd in range(M_ROUNDS):
        moved = False
        for p in rng.permutation(n):
            bk, bv, cur, _ = br_one(ci, c, p, prof, mdl)
            if bv > cur + 1e-6:
                prof[p] = bk; moved = True
        if not moved:
            pays = []
            for p in range(n):
                bk, bv, cur, ls = br_one(ci, c, p, prof, mdl)
                assert bv <= cur + 1e-6
                pays.append(ls + cur)
            return tuple(prof), tuple(pays), rnd
    return None, None, M_ROUNDS

c = "M"; ci = SEGS.index(c)
for mdl in MODELS:
    t0 = time.time()
    res = ck(f"m_{mdl}", lambda: Parallel(n_jobs=N_JOBS)(delayed(dynamics)(ci, c, mdl, SEED + s) for s in range(M_STARTS)))
    found = {}
    for prof, pays, rnd in res:
        if prof is not None:
            found.setdefault(prof, [pays, 0])[1] += 1
    ncyc = sum(1 for r in res if r[0] is None)
    say(f"\n=== M {mdl}: {M_STARTS} random starts in {time.time()-t0:.0f} s -> {len(found)} distinct equilibria, "
        f"{ncyc} runs without convergence in {M_ROUNDS} rounds ===")
    for prof, (pays, hits) in sorted(found.items(), key=lambda kv: -kv[1][1]):
        desc = "; ".join(f"{o}→{'status quo' if k < 0 else C.district[k]}" for (o, _), k in zip(PLAYERS[c], prof))
        pv = "; ".join(f"{o} {v/1e6:+.2f}" for (o, _), v in zip(PLAYERS[c], pays))
        say(f"     [{hits} starts] {desc} | M₽/mo: {pv}")
        EQ.append(dict(seg=c, model=mdl, method=f"best-response dynamics, {M_STARTS} starts", n_found=len(found),
                       hits=hits, profile=desc, payoffs=pv,
                       **{o: (-1 if k < 0 else int(C.node[k])) for (o, _), k in zip(PLAYERS[c], prof)}))
pd.DataFrame(EQ).to_csv(OUT + "p7_full_eq.csv", index=False)
say("\nwritten: p7_full_react_L.csv, p7_full_react_H.csv, p7_full_eq.csv, p7_full_statusquo.csv")
