# Helper module for model/19_exit_game.py (P7, exit as a strategy). Worker processes import it and load the data
# ONCE from disk (model/data/p7_exit_cache.npz written by 19_exit_game.py), so parallel tasks do not re-send arrays.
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


X = np.load(OUT + "p7_exit_cache.npz")
PR, PC, PD, CPTR = X["PR"], X["PC"], X["PD"], X["CPTR"]
SEGCOL = {c: np.flatnonzero(S.segment.values == c) for c in SEGS}
_AP, _SPT, _AF, _SR, _SK, _SD = X["APTR"], X["SPTR"], X["AFF"], X["SR"], X["SK"], X["SD"]   # read each array once
AFF, SP = {}, {}
for j in range(len(S)):
    a = slice(_AP[j], _AP[j + 1]); s_ = slice(_SPT[j], _SPT[j + 1])
    AFF[j] = _AF[a]; SP[j] = (_SR[s_], _SK[s_], _SD[s_])
OWNCOL = {(c, o): SEGCOL[c][S.owner_group.values[SEGCOL[c]] == o] for c in SEGS for o in OWN[c]}

# ---------- state after actions ----------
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
    gv = mu(mdl) * rho(mdl, c) * open_caps(ci, oi, s_) - RD * AREA[f]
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


BR0 = {}
def preempt_chunk(js, mdl):
    for c_ in SEGS:                                                             # rivals' best replies to the current map
        for q_ in range(len(PLAYERS[c_])):
            if (mdl, c_, q_) not in BR0:
                BR0[(mdl, c_, q_)] = best_reply(SEGS.index(c_), c_, q_, [], mdl)[0]
    out = []
    for j in js:
        c = S.segment[j]; ci = SEGS.index(c); o = S.owner_group[j]; oi = OWN[c].index(o)
        if len(AFF[j]) == 0:
            continue
        mm = mu(mdl) * rho(mdl, c)
        s0 = build(ci, c, [(oi, K + j)])
        passive = -mm * (W[ci] @ (WO[c][:, oi] - s0["Wo"][:, oi])) + S.F_month[j]
        worst, who, act = passive, "-", -1
        for q, (o2, f2) in enumerate(PLAYERS[c]):
            if o2 == o:
                continue
            qi = OWN[c].index(o2)
            bs, bv, _, _, _, _ = best_reply(ci, c, q, [(oi, K + j)], mdl)       # rival's reply to my exit
            b0 = BR0[(mdl, c, q)]                                               # rival's reply if I do NOT exit
            s1 = build(ci, c, [(oi, K + j), (qi, bs)])
            sb = build(ci, c, [(qi, b0)])
            # value of exiting when the rival replies, net of what the rival does anyway (difference in differences)
            v = -mm * (W[ci] @ (sb["Wo"][:, oi] - s1["Wo"][:, oi])) + S.F_month[j]
            if v < worst:
                worst, who, act = v, o2, bs
        out.append(dict(model=mdl, id=S.id[j], chain=S.chain[j], segment=c, owner=o, district=S.district[j],
                        F_month=S.F_month[j], exit_passive=passive, exit_with_reply=worst, preemption=passive - worst,
                        rival=who, rival_action=sname(act)))
    return out


def react_chunk(ci, c, p, q, choices, mdl):
    qi = OWN[c].index(PLAYERS[c][q][0])
    return [(y,) + best_reply(ci, c, p, [] if y == -1 else [(qi, y)], mdl)[:3] for y in choices]


def dynamics(ci, c, mdl, seed):
    rng = np.random.default_rng(seed)
    n = len(PLAYERS[c])
    prof = [int(rng.integers(-1, K)) for _ in range(n)]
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

