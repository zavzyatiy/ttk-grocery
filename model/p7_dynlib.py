# P7d helper = COPY of model/p7_exitlib.py (P7, 2026-11-30; that file is NOT edited, the P7 session uses it), extended:
#  (1) point sets other than the 6 153 strict feasible nodes (19c_listings_game.py): ensure(tag, rate) loads
#      model/data/p7_dyn_pts_<tag>.csv + p7_dyn_cache_<tag>.npz; rent of a new store = point rate x format area; a point
#      where no listing fits the format is not allowed for that format (ELIG);
#  (2) multi-period entry / exit dynamics (20_dynamics.py): class Dyn, dyn_run(). Distances building -> strict feasible
#      point up to DYN_CAP_M from model/data/p7_dyn_*.npy (memory-mapped, shared by worker processes).
# Workers import this module and load the data ONCE from disk.
import time
import numpy as np
import pandas as pd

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
# dynamics
DYN_CAP_M = 3000.0              # building -> new point distances kept up to this (> max current nearest 2 728 m)
EPS = 1000.0                    # a move must gain more than 1 000 RUB/month (no moves on rounding noise)
BURN_R, WIN_R = 1000, 1000          # rounds discarded / averaged: 20c_burnin.py (54 traces x 3 000): on plateau by
                                    # round 500 L 100 %, M 89 %, H 67 %; by 1 000 L 100, M 94, H 89 % (max 1 600)
MAX_MOVES = 40000               # safety cap (array capacity)
A_MAX = 4_000_000               # active pair list is materialised once it is smaller than this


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
C_STRICT = pd.read_csv(OUT + "p7_feasible.csv")
C_STRICT = C_STRICT[C_STRICT.strict].reset_index(drop=True)
C, K, RD = C_STRICT, len(C_STRICT), C_STRICT.r_d.values
z = np.load(OUT + "calib_dist.npz", allow_pickle=True)
DIST, ids = z["dist"], list(z["ids"])
S = pd.DataFrame({"id": ids}).merge(st[["id", "chain", "format", "segment", "owner_group", "district", "F_month"]],
                                     on="id", how="left")
NB = len(bn)
SEGCOL = {c: np.flatnonzero(S.segment.values == c) for c in SEGS}
OWNCOL = {(c, o): SEGCOL[c][S.owner_group.values[SEGCOL[c]] == o] for c in SEGS for o in OWN[c]}

# ---------- point set (P7d extension) ----------
TAG, RATE = None, None
PR = PC = PD = CPTR = None
AFF, SP, RENT, ELIG = {}, {}, {}, {}
def ensure(tag="strict", rate="listed"):
    """load point set `tag` ('strict' = P7 cache p7_exit_cache.npz; 'lst_*' = listing points) and rent basis `rate`"""
    global TAG, RATE, C, K, RD, PR, PC, PD, CPTR, AFF, SP, RENT, ELIG
    if (tag, rate) == (TAG, RATE):
        return
    if tag != TAG:
        if tag == "strict":
            C = C_STRICT; X = np.load(OUT + "p7_exit_cache.npz")
        else:
            C = pd.read_csv(OUT + f"p7_dyn_pts_{tag}.csv"); X = np.load(OUT + f"p7_dyn_cache_{tag}.npz")
        K, RD = len(C), C.r_d.values
        PR, PC, PD, CPTR = X["PR"], X["PC"], X["PD"], X["CPTR"]
        _AP, _SPT, _AF, _SR, _SK, _SD = X["APTR"], X["SPTR"], X["AFF"], X["SR"], X["SK"], X["SD"]   # read once
        AFF, SP = {}, {}
        for j in range(len(S)):
            a = slice(_AP[j], _AP[j + 1]); s_ = slice(_SPT[j], _SPT[j + 1])
            AFF[j] = _AF[a]; SP[j] = (_SR[s_], _SK[s_], _SD[s_])
    RENT, ELIG = {}, {}
    for c_ in SEGS:
        for _, f in PLAYERS[c_]:
            if tag == "strict":
                RENT[f], ELIG[f] = RD * AREA[f], np.ones(K, bool)
            else:
                r = C[f"{rate}_{f}"].values.astype(float)
                ELIG[f] = np.isfinite(r); RENT[f] = np.where(ELIG[f], r, 0.0) * AREA[f]
    TAG, RATE = tag, rate

# ---------- state after actions (as p7_exitlib) ----------
def build(ci, c, acts):
    """acts: list of (owner index, strategy); strategy -1 status quo, 0..K-1 open at point, >= K close store column s-K"""
    dc = DCUR[ci].copy(); Wo = WO[c].copy(); newpt = np.full(NB, -1); affm = np.zeros(NB, bool)
    closed = [s - K for _, s in acts if s >= K]
    if closed:
        aff = np.unique(np.concatenate([AFF[j] for j in closed]))
        rem = np.setdiff1d(SEGCOL[c], closed)
        d2 = DIST[aff][:, rem].astype(float)
        dc[aff] = d2.min(1)
        Wo[aff] = 0.0
        Wo[aff, [OWN[c].index(x) for x in S.owner_group.values[rem[d2.argmin(1)]]]] = 1.0
        affm[aff] = True
    grp = {}
    for oi, s in acts:
        if 0 <= s < K:
            grp.setdefault(s, []).append(oi)
    for k, owners in grp.items():
        sl = slice(CPTR[k], CPTR[k + 1])
        r, d = PR[sl], PD[sl]
        keep = ~affm[r]
        r, d = r[keep], d[keep]
        for j in closed:
            rr, kk, dd = SP[j]
            sel = kk == k
            r = np.r_[r, AFF[j][rr[sel]]]; d = np.r_[d, dd[sel]]
        take = d < dc[r]
        r, d = r[take], d[take]
        dc[r] = d; newpt[r] = k; Wo[r] = 0.0
        for oi in owners:
            Wo[r, oi] += 1.0 / len(owners)
    return dict(dc=dc, Wo=Wo, newpt=newpt, affm=affm, closed=closed, grp=grp)

def open_caps(ci, oi, s_):
    dc, Wo, affm = s_["dc"], s_["Wo"], s_["affm"]
    m = (PD < dc[PR]) & ~affm[PR]
    cap = np.bincount(PC[m], weights=W[ci][PR[m]] * (1.0 - Wo[PR[m], oi]), minlength=K)
    for j in s_["closed"]:
        rr, kk, dd = SP[j]
        r = AFF[j][rr]
        mm = dd < dc[r]
        cap += np.bincount(kk[mm], weights=W[ci][r[mm]] * (1.0 - Wo[r[mm], oi]), minlength=K)
    for k, owners in s_["grp"].items():
        r = np.flatnonzero(s_["newpt"] == k)
        cap[k] = (W[ci][r] * (1.0 - Wo[r, oi])).sum() / (len(owners) + 1)
    return cap

def close_losses(ci, c, oi, s_, cols):
    """demand oi loses to other owners if it closes store column j (given the state), for each j in cols"""
    dc, Wo, newpt = s_["dc"], s_["Wo"], s_["newpt"]
    out = np.zeros(len(cols))
    rem_all = np.setdiff1d(SEGCOL[c], s_["closed"])
    for t, j in enumerate(cols):
        if j in s_["closed"]:
            out[t] = np.nan; continue
        aff = AFF[j]
        keep = (newpt[aff] < 0) & ~s_["affm"][aff]                 # still served by j
        a = aff[keep]
        if len(a) == 0:
            continue
        rem = rem_all[rem_all != j]
        d2 = DIST[a][:, rem].astype(float)
        nd = d2.min(1); no = np.array([OWN[c].index(x) for x in S.owner_group.values[rem[d2.argmin(1)]]])
        for k, owners in s_["grp"].items():                         # a rival's new store may be the new nearest
            rr, kk, dd = SP[j]
            sel = (kk == k)
            if not sel.any():
                continue
            pos = {b: i for i, b in enumerate(a)}
            for b_, d_ in zip(AFF[j][rr[sel]], dd[sel]):
                i = pos.get(b_)
                if i is not None and d_ < nd[i]:
                    nd[i] = d_; no[i] = owners[0]
        out[t] = W[ci][a] @ (Wo[a, oi] - (no == oi))
    return out

def best_reply(ci, c, p, others, mdl):
    """others: list of (owner index, strategy) of the other players; returns best strategy, its value, all-close values"""
    o, f = PLAYERS[c][p]
    oi = OWN[c].index(o)
    s_ = build(ci, c, others)
    common = -mu(mdl) * rho(mdl, c) * (W[ci] @ (WO[c][:, oi] - s_["Wo"][:, oi]))
    gv = mu(mdl) * rho(mdl, c) * open_caps(ci, oi, s_) - RENT[f]          # P7d: point rent (RD * AREA on strict)
    gv[~ELIG[f]] = -np.inf                                                 # P7d: no fitting premise at the point
    cols = OWNCOL[(c, o)]
    cv = -mu(mdl) * rho(mdl, c) * close_losses(ci, c, oi, s_, cols) + S.F_month.values[cols]
    ko, kc = int(np.argmax(gv)), int(np.nanargmax(cv))
    cand = [(-1, 0.0), (ko, gv[ko]), (K + cols[kc], cv[kc])]
    best = max(cand, key=lambda t: t[1])
    return best[0], best[1], common, gv, cv, cols

def value_of(ci, c, p, s, others, mdl):
    _, _, common, gv, cv, cols = best_reply(ci, c, p, others, mdl)
    if s < 0:
        return common
    if s < K:
        return common + gv[s]
    return common + cv[list(cols).index(s - K)]

def sname(s, c=None):
    if s < 0:
        return "status quo"
    if s < K:
        return f"open {C.district[s]}"
    j = s - K
    return f"close {S.chain[j]} ({S.district[j]})"


def react_chunk(ci, c, p, q, choices, mdl, tag="strict", rate="listed"):
    ensure(tag, rate)
    qi = OWN[c].index(PLAYERS[c][q][0])
    return [(y,) + best_reply(ci, c, p, [] if y == -1 else [(qi, y)], mdl)[:3] for y in choices]


def br_chunk(c, p, mdl, tag="strict", rate="listed"):
    """level 1: best reply of player p to the current map; returns the open values over all points and the close values"""
    ensure(tag, rate)
    ci = SEGS.index(c)
    bs, bv, cm, gv, cv, cols = best_reply(ci, c, p, [], mdl)
    return bs, bv, gv, cv, cols


def dynamics(ci, c, mdl, seed, tag="strict", rate="listed"):
    ensure(tag, rate)
    rng = np.random.default_rng(seed)
    n = len(PLAYERS[c])
    prof = [int(rng.choice(np.r_[-1, np.flatnonzero(ELIG[f])])) for _, f in PLAYERS[c]]   # P7d: allowed points only
    for rnd in range(M_ROUNDS):
        moved = False
        for p in rng.permutation(n):
            others = [(OWN[c].index(PLAYERS[c][q][0]), prof[q]) for q in range(n) if q != p]
            bs, bv, cm, gv, cv, cols = best_reply(ci, c, p, others, mdl)
            cur = 0.0 if prof[p] < 0 else (gv[prof[p]] if prof[p] < K else cv[list(cols).index(prof[p] - K)])
            if bv > cur + 1e-6:
                prof[p] = bs; moved = True
        if not moved:
            pays = [value_of(ci, c, p, prof[p], [(OWN[c].index(PLAYERS[c][q][0]), prof[q]) for q in range(n) if q != p], mdl)
                    for p in range(n)]
            return tuple(prof), tuple(pays)
    return None, None


# =====================================================================================================================
# P7d (2): multi-period entry / exit dynamics on the 6 153 strict points.
# Period = round: the chains of one segment move in a random order; a move = status quo | open ONE store at any strict
# point | close ONE own store (old or opened earlier); myopic best reply to the CURRENT map. Opening costs
# (1+m) * rent + capex annuity per month, closing saves (1+m) * rent (capex is sunk) -> inaction band. Stop when nobody
# moves in a full round = steady state (no profitable single open / close for anybody).
# State per building: nearest and second-nearest store (d1, s1, d2, s2); two stores within TIE_M split the building.
# Closing value uses the second-nearest store (exact unless three stores tie); the state after a closing is recomputed
# exactly for the affected buildings.
# =====================================================================================================================
DY = {}
def dyn_load():
    if not DY:
        for k in ["kptr", "kr", "kd", "kk", "bptr", "bk", "bd"]:
            DY[k] = np.load(OUT + f"p7_dyn_{k}.npy", mmap_mode="r")


class Dyn:
    def __init__(s, c, mdl, m_mult, ann, start="real", cap=MAX_MOVES + 1000):
        dyn_load()
        s.c, s.ci, s.mdl = c, SEGS.index(c), mdl
        s.mm = mu(mdl) * rho(mdl, c)
        s.w = W[s.ci].astype(float)
        s.oi = np.array([OWN[c].index(o) for o, _ in PLAYERS[c]])
        s.fmt = [f for _, f in PLAYERS[c]]
        cols = SEGCOL[c]; J = len(cols); n = J + cap
        s.J = J
        s.kind = np.zeros(n, np.int8); s.kind[J:] = 1
        s.ref = np.full(n, -1, np.int64); s.ref[:J] = cols                       # DIST column (old) or point (new)
        s.own = np.full(n, -1, np.int64)
        s.own[:J] = [OWN[c].index(x) for x in S.owner_group.values[cols]]
        s.cost = np.zeros(n); s.cost[:J] = (1.0 + m_mult) * S.F_month.values[cols]  # avoidable cost per month
        s.annv = np.zeros(n)
        s.active = np.zeros(n, bool); s.active[:J] = (start == "real")
        s.n = J
        s.copen = {f: (1.0 + m_mult) * RD * AREA[f] + ann[f] for f in s.fmt}
        s.ann, s.m_mult = ann, m_mult
        s.occn = np.zeros(K, np.int64); s.occ = {}
        s.A = None
        s.rebuild()

    # ---- top-2 nearest stores ----
    def _insert(s, sid, r, d):
        m1 = d < s.d1[r]
        r1, e1 = r[m1], d[m1]
        r2, e2 = r[~m1], d[~m1]
        m2 = e2 < s.d2[r2]
        r2, e2 = r2[m2], e2[m2]
        s.s2[r1] = s.s1[r1]; s.d2[r1] = s.d1[r1]; s.s1[r1] = sid; s.d1[r1] = e1
        s.s2[r2] = sid; s.d2[r2] = e2

    def _col(s, sid):
        if s.kind[sid] == 0:
            d = DIST[:, s.ref[sid]].astype(float); r = np.flatnonzero(np.isfinite(d)); return r, d[r]
        k = s.ref[sid]; a, b = DY["kptr"][k], DY["kptr"][k + 1]
        return np.asarray(DY["kr"][a:b]), np.asarray(DY["kd"][a:b], float)

    def rebuild(s):
        s.d1 = np.full(NB, np.inf); s.d2 = np.full(NB, np.inf)
        s.s1 = np.full(NB, -1, np.int64); s.s2 = np.full(NB, -1, np.int64)
        for sid in np.flatnonzero(s.active[:s.n]):
            s._insert(sid, *s._col(sid))
        s.A = None

    def share(s, oi):
        # dynamics: strictly nearest store serves a building (no equal split); with one store per point this keeps the
        # top-2 state exact (equal splits need the whole tied set, which top-2 loses -> open/close cycling, fixed 30.11)
        o1 = np.where(s.s1 >= 0, s.own[s.s1], -1); o2 = np.where(s.s2 >= 0, s.own[s.s2], -1)
        tie = np.zeros(len(s.s1), bool)
        sh = (o1 == oi) * 1.0
        return sh, o1, o2, tie

    # ---- values of the moves ----
    def open_vals(s, p, exact=False):
        oi, f = s.oi[p], s.fmt[p]
        sh = s.share(oi)[0]
        gw = s.w * (1.0 - sh)
        if s.A is None or exact:
            R, D, KK = DY["kr"], DY["kd"], DY["kk"]
            m = D < s.d1[R]
            if not exact and m.sum() < A_MAX:
                s.A = (np.asarray(R[m]), np.asarray(KK[m]), np.asarray(D[m]))
            cap = np.bincount(KK[m], weights=gw[R[m]], minlength=K)
        else:
            ar, ak, ad = s.A
            m = ad < s.d1[ar]
            if m.mean() < 0.7:
                s.A = (ar[m], ak[m], ad[m]); ar, ak, ad = s.A; m = np.ones(len(ar), bool)
            cap = np.bincount(ak[m], weights=gw[ar[m]], minlength=K)
        cap[s.occn > 0] = -np.inf                                       # one store per point (one premise, one chain)
        return s.mm * cap - s.copen[f]

    def close_vals(s, p):
        oi = s.oi[p]
        sh, o1, o2, tie = s.share(oi)
        v1 = s.s1 >= 0
        l1 = s.w * (sh - (o2 == oi))                                   # s1 closes -> s2 serves
        l2 = s.w * (sh - (o1 == oi))                                   # s2 closes (matters only in a tie)
        nn = s.n
        loss = np.bincount(s.s1[v1], weights=l1[v1], minlength=nn)[:nn]
        t = tie & (s.s2 >= 0)
        loss += np.bincount(s.s2[t], weights=l2[t], minlength=nn)[:nn]
        mine = np.flatnonzero(s.active[:nn] & (s.own[:nn] == oi))
        return mine, s.cost[mine] - s.mm * loss[mine]

    def best(s, p, exact=False):
        gv = s.open_vals(p, exact)
        ko = int(np.argmax(gv))
        mine, cv = s.close_vals(p)
        if len(mine):
            kc = int(np.argmax(cv))
            if cv[kc] > gv[ko]:
                return "close", int(mine[kc]), float(cv[kc])
        return "open", ko, float(gv[ko])

    # ---- moves ----
    def do_open(s, p, k):
        sid = s.n; s.n += 1
        f = s.fmt[p]
        s.ref[sid], s.own[sid], s.active[sid] = k, s.oi[p], True
        s.cost[sid] = (1.0 + s.m_mult) * RD[k] * AREA[f]; s.annv[sid] = s.ann[f]
        s.occ.setdefault(k, []).append(sid); s.occn[k] += 1
        s._insert(sid, *s._col(sid))
        return sid

    def do_close(s, sid):
        s.active[sid] = False
        if s.kind[sid] == 1:
            k = s.ref[sid]; s.occ[k].remove(sid); s.occn[k] -= 1
        aff = np.flatnonzero((s.s1 == sid) | (s.s2 == sid))
        if len(aff) == 0:
            return
        old1 = s.d1[aff].copy()
        if s.A is not None:                                             # drop stale pairs first, else [old1, nd1) duplicates them
            ar, ak, ad = s.A; m = ad < s.d1[ar]; s.A = (ar[m], ak[m], ad[m])
        act = np.flatnonzero(s.active[:s.n])
        oldc = act[s.kind[act] == 0]
        nd1 = np.full(len(aff), np.inf); nd2 = np.full(len(aff), np.inf)
        ns1 = np.full(len(aff), -1, np.int64); ns2 = np.full(len(aff), -1, np.int64)
        if len(oldc):
            Dm = DIST[aff][:, s.ref[oldc]].astype(float)
            o = np.argsort(Dm, 1)[:, :2]
            rr = np.arange(len(aff))
            nd1, ns1 = Dm[rr, o[:, 0]], oldc[o[:, 0]]
            if o.shape[1] > 1:
                nd2, ns2 = Dm[rr, o[:, 1]], oldc[o[:, 1]]
            ns1 = np.where(np.isfinite(nd1), ns1, -1); ns2 = np.where(np.isfinite(nd2), ns2, -1)
        addR, addK, addD = [], [], []
        bptr, bk, bd = DY["bptr"], DY["bk"], DY["bd"]
        for i, b in enumerate(aff):
            ks = np.asarray(bk[bptr[b]:bptr[b + 1]]); ds = np.asarray(bd[bptr[b]:bptr[b + 1]], float)
            sel = s.occn[ks] > 0
            for k_, d_ in zip(ks[sel], ds[sel]):
                for x in s.occ[k_]:
                    if d_ < nd1[i]:
                        nd2[i], ns2[i], nd1[i], ns1[i] = nd1[i], ns1[i], d_, x
                    elif d_ < nd2[i]:
                        nd2[i], ns2[i] = d_, x
            if s.A is not None:
                sel = (ds >= old1[i]) & (ds < nd1[i])
                if sel.any():
                    addR.append(np.full(sel.sum(), b, np.int32)); addK.append(ks[sel]); addD.append(ds[sel].astype(np.float32))
        s.d1[aff], s.s1[aff], s.d2[aff], s.s2[aff] = nd1, ns1, nd2, ns2
        if s.A is not None and addR:
            ar, ak, ad = s.A
            s.A = (np.r_[ar, np.concatenate(addR)], np.r_[ak, np.concatenate(addK)], np.r_[ad, np.concatenate(addD)])

    # ---- reporting ----
    def profit(s):
        out = {}
        for p, oi in enumerate(s.oi):
            sh = s.share(oi)[0]
            mine = s.active[:s.n] & (s.own[:s.n] == oi)
            out[p] = s.mm * (s.w @ sh) - s.cost[:s.n][mine].sum() - s.annv[:s.n][mine].sum()
        return out

    def counts(s):
        out = {}
        for p, oi in enumerate(s.oi):
            o = s.own[:s.n] == oi; a = s.active[:s.n]; old = s.kind[:s.n] == 0
            out[p] = dict(old_kept=int((o & a & old).sum()), old_closed=int((o & ~a & old).sum()),
                          new_active=int((o & a & ~old).sum()), new_closed=int((o & ~a & ~old).sum()))
        return out


def dyn_run(c, mdl, m_mult, ann, start, seed, keep_map=False, burn=None, win=None, trace=False, max_moves=MAX_MOVES):
    """one run of the dynamics. Random player order each round -> the dynamics is a Markov chain; best-reply cycles
    are the rule, a resting state the exception. Result = long-run behaviour: discard `burn` rounds, then average
    store counts over the next `win` rounds (as MCMC burn-in + averaging). Stops early only at a true steady state
    (a full round without moves). Returns summary dict (+ final store list if keep_map, + per-round trace if trace)."""
    burn = BURN_R if burn is None else burn; win = WIN_R if win is None else win
    t0 = time.time()
    s = Dyn(c, mdl, m_mult, ann, start)
    rng = np.random.default_rng(seed)
    nP, nO = len(s.oi), len(OWN[c])
    moves, rounds, conv, n_open, n_close = 0, 0, False, 0, 0
    H = []                                                              # per round: moves, per-player stores
    while rounds < burn + win and moves < max_moves:
        mv = 0
        for p in rng.permutation(nP):
            a, x, v = s.best(p)
            if v > EPS:
                if a == "open":
                    s.do_open(p, x); n_open += 1
                else:
                    s.do_close(x); n_close += 1
                mv += 1
        moves += mv; rounds += 1
        cnt = np.bincount(s.own[:s.n][s.active[:s.n]], minlength=nO)[s.oi]
        H.append([rounds, mv] + cnt.tolist())
        if mv == 0:
            conv = True
            break
    H = np.array(H, float)
    Wn = H[-1:] if conv else H[burn:]                                  # window (the steady state itself if one is reached)
    if len(Wn) == 0:
        Wn = H[-1:]
    tot = Wn[:, 2:].sum(1)
    # exact check: rebuild nearest stores from scratch, recompute every player's best move on all pairs
    d1_inc = s.d1.copy()
    s.rebuild()
    d1_gap = float(np.nanmax(np.abs(np.where(np.isfinite(d1_inc), d1_inc, 0) - np.where(np.isfinite(s.d1), s.d1, 0))))
    best_dev = max(s.best(p, exact=True)[2] for p in range(nP))
    pr, ct = s.profit(), s.counts()
    row = dict(seg=c, model=mdl, m_mult=m_mult, ann_key=ann.get("_key", ""), start=start, seed=seed, converged=conv,
               outcome="steady" if conv else ("window" if rounds >= burn + win else "cap"), rounds=rounds, moves=moves,
               burn=burn, win_rounds=len(Wn), win_moves_per_round=float(Wn[:, 1].mean()),
               total_mean=float(tot.mean()), total_sd=float(tot.std()), total_min=float(tot.min()), total_max=float(tot.max()),
               n_open=n_open, n_close=n_close, check_d1_gap_m=d1_gap, check_best_dev=best_dev,
               steady_ok=bool(conv and best_dev <= EPS), sec=time.time() - t0)
    for p, (o, f) in enumerate(PLAYERS[c]):
        row[f"{o}|mean"] = float(Wn[:, 2 + p].mean()); row[f"{o}|sd"] = float(Wn[:, 2 + p].std())
        row[f"{o}|stores"] = ct[p]["old_kept"] + ct[p]["new_active"]        # final state
        for k_, v_ in ct[p].items():
            row[f"{o}|{k_}"] = v_
        row[f"{o}|profit"] = pr[p]
    row["total_stores"] = int(s.active[:s.n].sum())
    mp = None
    if keep_map:
        a = np.flatnonzero(s.active[:s.n])
        mp = pd.DataFrame(dict(seg=c, model=mdl, m_mult=m_mult, start=start, seed=seed, kind=s.kind[a],
                               owner=[OWN[c][o] for o in s.own[a]],
                               store_id=[S.id[s.ref[x]] if s.kind[x] == 0 else "" for x in a],
                               node=[int(C.node[s.ref[x]]) if s.kind[x] == 1 else -1 for x in a],
                               district=[S.district[s.ref[x]] if s.kind[x] == 0 else C.district[s.ref[x]] for x in a]))
    if trace:
        tr = pd.DataFrame(H, columns=["round", "moves"] + [o for o, _ in PLAYERS[c]])
        tr.insert(0, "seg", c); tr.insert(1, "m_mult", m_mult); tr.insert(2, "start", start); tr.insert(3, "seed", seed)
        return row, mp, tr
    return row, mp
