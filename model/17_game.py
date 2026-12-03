### .venv\Scripts\python.exe model\17_game.py
# P7 step 2. Entry payoffs, best responses over the feasible set, location games (pure Nash), new entrants.
# STATUS (owner 2026-11-29): part A (best responses, sensitivity) and part C (new entrants) are used in the paper.
# Part B (games on 6 pre-selected points, comparison with the teammates' etap4 tables; outputs p7_games.csv,
# p7_matrix_*.csv, p7_br_tm.csv, p7_decomp.csv) is a DISCARDED design: the game is played on the whole map in
# 17b_fullgame.py / 19_exit_game.py, and the paper does not compare with the teammates' drafts.
# Framework agreed with the owner 2026-11-29 (tasks/P7.md SCOPE):
#   network payoff of owner o opening format f at x:  dPi_o = MU * rho_c(o) * dQ_o - r_d(x) * S_f,
#   dQ_o = demand taken from OTHER owners (own capture = cannibalisation: no revenue, extra rent); incumbents' rent fixed;
#   capture = building strictly closer (walking graph) to the new store than to its current nearest type-c store (M0);
#   rho_c = revenue per buyer per month: M0 raw P_bar_c | C0 one scalar | DIAG lambda_c (BASE) | TM_RHO teammates'
#   chain-specific q_t * lambda_f (to separate geometry from level when comparing with etap4).
# In : model/data/p7_feasible.csv, p7_cand_tm.csv, p7_cand_our.csv, p7_cand_dist.npz, p7_graph.npz (16_candidates.py),
#      params.csv (P_bar_BASE), calib_c0_category.csv (lambda_c), stores.csv (format areas),
#      ARCH/результаты/лучший_ответ_*.csv, матрица_*.csv, равновесия.csv (etap4, for the comparison)
# Out: model/data/p7_br.csv (level 1: best point per player x model x feasible set), p7_br_top.csv (top-5, DIAG),
#      p7_br_S.csv (S sensitivity), p7_br_tm.csv (teammates' points, tables 7/8 analogue, ours vs theirs),
#      p7_games.csv (all equilibria), p7_matrix_<set>_<seg>.csv (duopoly payoff matrices), p7_entrant_join.csv,
#      p7_entrant_indep.csv, p7_game_log.txt
import itertools
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

OUT = "model/data/"
ARCH_RES = "New Documents/ДАННЫЕ И МОДЕЛЬ ДЛЯ РЕБЯТ/результаты/"
MU = 0.25                       # gross margin, owner Q8 2026-11-29
MU_VARS = [0.20, 0.30, 0.12, 0.08]   # REC2 G3: + IFRS margins 12 / 8 % (net of staff / all cash opex)
VAT = 1.10                      # model spending incl. VAT, reported revenue without (owner Q9)
C0_MULT = 0.501322              # C0_fit level multiplier on P_bar*Q/1.1 (calib_c0_log.txt, P5b-corrected level)
S_MULTS = [0.5, 0.75, 1.25, 1.5]
SPACING_M = 800.0
LIMIT_M = 3000.0
TOP = 5
SEGS = ["L", "M", "H"]
MODELS = ["DIAG", "C0", "M0", "FMT", "TM_RHO"]
SAME_POINT = "split"            # two new stores on one point share its capture equally (M0 rule for co-located stores);
                                # "exclude" = teammates' rule (profile dropped) — run on their points for comparability
PLAYERS = {"L": [("X5", "Пятёрочка"), ("Магнит", "Магнит")],
           "M": [("Магнолия", "Магнолия"), ("X5", "Перекрёсток"), ("Сладкая жизнь", "Eurospar"), ("Лента", "Супер Лента")],
           "H": [("ВкусВилл", "ВкусВилл"), ("Магнит", "Азбука вкуса")]}
FORMAT_ALT = [("L", "Магнит", "Дикси"), ("M", "Сладкая жизнь", "Eurospar Express"), ("H", "Магнит", "Азбука daily")]
TM_CODE = {"X5": "X5", "Магнит": "MAGNIT", "Магнолия": "MGN", "Сладкая жизнь": "SPAR", "Лента": "LENTA", "ВкусВилл": "VV"}
# teammates' revenue per buyer = q_t (40 % of income 100/150/300 k) x capture norm of the chain (параметры.py)
TM_Q = {"L": 40000.0, "M": 60000.0, "H": 120000.0}
TM_LAMBDA = {"Пятёрочка": .150, "Перекрёсток": .231, "Магнит": .110, "Дикси": .114, "Азбука вкуса": .073,
             "Азбука daily": .026, "Магнолия": .038, "Eurospar": .162, "Eurospar Express": .162, "Супер Лента": .201,
             "ВкусВилл": .019}

log = open(OUT + "p7_game_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

# ---------- inputs ----------
par = pd.read_csv(OUT + "params.csv")
PB = par[par.param == "P_bar_BASE"].set_index("variant").value.to_dict()
cat = pd.read_csv(OUT + "calib_c0_category.csv")
LAM = cat[(cat.variant == "VAT+MOSCOW") & (cat.scope == "all538")].set_index("segment").lambda_c.to_dict()
RHO = {"DIAG": {c: LAM[c] * PB[c] / VAT for c in SEGS}, "C0": {c: C0_MULT * PB[c] / VAT for c in SEGS},
       "M0": {c: PB[c] for c in SEGS}}
# FMT (sensitivity only): own multiplier per FORMAT = reported (P5b-corrected) / model revenue of the format
# (calib_c0.csv ratio_M0) — the non-circular analogue of the teammates' chain lambda; placeholders flagged there
cf = pd.read_csv(OUT + "calib_c0.csv")
LAMF = dict(zip(cf.format, cf.ratio_M0))        # ratio_M0 = reported / model revenue
def rho(model, c, f):
    if model == "TM_RHO":
        return TM_Q[c] * TM_LAMBDA[f]
    if model == "FMT":
        return LAMF[f] * PB[c] / VAT
    return RHO[model][c]
for m in ["DIAG", "C0", "M0"]:
    say(f"rho {m}: " + ", ".join(f"{c} {RHO[m][c]:,.0f}" for c in SEGS) + " ₽/buyer/month")
say("rho TM_RHO: " + ", ".join(f"{f} {TM_Q[c]*TM_LAMBDA[f]:,.0f}" for c, pl in PLAYERS.items() for _, f in pl))
say("rho FMT: " + ", ".join(f"{f} {rho('FMT', c, f):,.0f} (x{LAMF[f]:.2f})" for c, pl in PLAYERS.items() for _, f in pl))

st = pd.read_csv(OUT + "stores.csv", dtype={"id": str})
st["in_ttk"] = st.in_ttk.astype(str) == "True"
AREA = st.groupby("format").area_m2.agg(lambda s: s.mode().iloc[0]).to_dict()      # format anchor = variant A of S
say("S (format anchor, variant A): " + ", ".join(f"{k} {v:.0f}" for k, v in AREA.items()))
tin = st[st.in_ttk & st.segment.isin(SEGS)]
S_IND = tin.groupby("segment").area_m2.mean().to_dict()                             # independent entrant: segment mean
say("S independent entrant (store-weighted mean area in TTK): " + ", ".join(f"{c} {S_IND[c]:.0f}" for c in SEGS))

g = np.load(OUT + "p7_graph.npz")
N = int(g["N"])
G = csr_matrix((g["data"], g["indices"], g["indptr"]), shape=(N, N))
bn, bsd, DCUR, W = g["bn"], g["bsd"], g["dcur"], g["w"]
WO = {c: g[f"Wo_{c}"] for c in SEGS}
OWN = {c: list(g[f"own_{c}"]) for c in SEGS}
C = pd.read_csv(OUT + "p7_feasible.csv")
CS = C[C.strict].reset_index(drop=True)
z = np.load(OUT + "p7_cand_dist.npz")
TMC = pd.read_csv(OUT + "p7_cand_tm.csv")
OURC = pd.read_csv(OUT + "p7_cand_our.csv")
say(f"feasible: broad {len(C)}, strict {len(CS)}; buildings {len(bn)}")

def fwd(nodes, snaps):
    dd = dijkstra(G, directed=False, indices=np.asarray(nodes), limit=LIMIT_M)
    return dd[:, bn].T + np.asarray(snaps)[None, :] + bsd[:, None]

def gain(T, c, o, f, model, mu=MU, smult=1.0):
    return mu * rho(model, c, f) * (T[f"{c}_dQ"] - T[f"{c}_cap_{o}"]) - T.r_d * AREA[f] * smult

def spaced_top(T, score, k, spacing):
    idx = []
    for i in score.sort_values(ascending=False).index:
        if all(np.hypot(T.x[i] - T.x[j], T.y[i] - T.y[j]) >= spacing for j in idx):
            idx.append(i)
        if len(idx) >= k:
            break
    return idx

# ---------- A. level 1: best response of one player to the current map, over all feasible points ----------
say("\n=== A. best response to the current map over the feasible set (one entrant, nobody answers) ===")
rows, tops, srows = [], [], []
cases = [(c, o, f) for c in SEGS for o, f in PLAYERS[c]] + FORMAT_ALT
for model in MODELS:
    for c, o, f in cases:
        for lname, T in [("strict", CS), ("broad", C)]:
            gv = gain(T, c, o, f, model)
            i = gv.idxmax()
            dq, own = T[f"{c}_dQ"][i], T[f"{c}_cap_{o}"][i]
            rows.append(dict(model=model, seg=c, owner=o, format=f, S=AREA[f], L=lname, node=T.node[i],
                             district=T.district[i], lon=T.lon[i], lat=T.lat[i], dQ_new=dq, cannib=own,
                             cannib_share=own / max(dq, 1), dQ_owner=dq - own, rent=T.r_d[i] * AREA[f], gain=gv[i],
                             n_profitable=int((gv > 0).sum()), share_profitable=float((gv > 0).mean()),
                             breakeven_dQ=T.r_d[i] * AREA[f] / (MU * rho(model, c, f))))
            if model == "DIAG" and lname == "strict":
                for r, j in enumerate(spaced_top(T, gv, TOP, SPACING_M)):
                    tops.append(dict(seg=c, owner=o, format=f, rank=r + 1, node=T.node[j], district=T.district[j],
                                     lon=T.lon[j], lat=T.lat[j], dQ_new=T[f"{c}_dQ"][j], cannib=T[f"{c}_cap_{o}"][j],
                                     gain=gv[j], srcs=T.srcs[j]))
                for sm in S_MULTS:
                    gs = gain(T, c, o, f, model, smult=sm)
                    j = gs.idxmax()
                    srows.append(dict(seg=c, owner=o, format=f, S_mult=sm, node=T.node[j], district=T.district[j],
                                      same_as_base=bool(T.node[j] == T.node[i]),
                                      dist_from_base_m=float(np.hypot(T.x[j] - T.x[i], T.y[j] - T.y[i])),
                                      gain=gs[j], n_profitable=int((gs > 0).sum())))
                for mu in MU_VARS:
                    gm = gain(T, c, o, f, model, mu=mu)
                    j = gm.idxmax()
                    srows.append(dict(seg=c, owner=o, format=f, S_mult=1.0, mu=mu, node=T.node[j], district=T.district[j],
                                      same_as_base=bool(T.node[j] == T.node[i]),
                                      dist_from_base_m=float(np.hypot(T.x[j] - T.x[i], T.y[j] - T.y[i])),
                                      gain=gm[j], n_profitable=int((gm > 0).sum())))
BR = pd.DataFrame(rows)
BR.to_csv(OUT + "p7_br.csv", index=False)
pd.DataFrame(tops).to_csv(OUT + "p7_br_top.csv", index=False)
SR = pd.DataFrame(srows)
SR.to_csv(OUT + "p7_br_S.csv", index=False)
for model in MODELS:
    say(f"-- {model} (strict L):")
    for _, r in BR[(BR.model == model) & (BR.L == "strict")].iterrows():
        say(f"  {r.seg} {r.owner}/{r.format} S {r.S:.0f}: best {r.district} gain {r.gain/1e6:+.2f} M₽/mo, new demand "
            f"{r.dQ_new:,.0f}, cannib {r.cannib_share:.0%}, profitable points {r.n_profitable} ({r.share_profitable:.0%}), "
            f"break-even dQ {r.breakeven_dQ:,.0f}")
b2 = BR[BR.model == "DIAG"].pivot_table(index=["seg", "owner", "format"], columns="L", values="gain")
say("DIAG strict vs broad best gain (M₽): " + "; ".join(f"{k[2]} {v.strict/1e6:.2f}/{v.broad/1e6:.2f}" for k, v in b2.iterrows()))
SR0 = SR[SR.get("mu", pd.Series(np.nan, index=SR.index)).isna() | SR.mu.isin([0.20, 0.30])]   # S x0.5-1.5, mu 20/30 %
say("S / margin sensitivity (DIAG strict): best point unchanged in "
    f"{int(SR0.same_as_base.sum())}/{len(SR0)} cases; moved > 800 m in {int((SR0.dist_from_base_m > SPACING_M).sum())}")
for mu_ in [0.12, 0.08]:                                                                     # REC2 G3
    d_ = SR[SR.mu == mu_]
    say(f"REC2 G3 margin {mu_:.0%} (DIAG strict): best point unchanged in {int(d_.same_as_base.sum())}/{len(d_)} formats; "
        f"moved > 800 m in {int((d_.dist_from_base_m > SPACING_M).sum())}; max move {d_.dist_from_base_m.max():.0f} m; "
        f"formats with no profitable point {int((d_.n_profitable == 0).sum())}")
for _, r in SR[~SR.same_as_base].iterrows():
    say(f"  {r.seg} {r.format} S x{r.S_mult} mu {r.get('mu', MU)}: best -> {r.district} ({r.dist_from_base_m:.0f} m away)")

# ---------- B. games ----------
def solve(c, players, D, rd, codes, model, same=SAME_POINT):
    """payoff tensor over profiles (0 = do not open, k = candidate k), pure Nash equilibria"""
    n, K = len(players), D.shape[1]
    rel = (D < DCUR[SEGS.index(c)][:, None]).any(1)
    Dr, w, dc, Wo = D[rel], W[SEGS.index(c)][rel], DCUR[SEGS.index(c)][rel], WO[c][rel]
    oi = [OWN[c].index(o) for o, _ in players]
    P = np.full((n,) + (K + 1,) * n, np.nan)
    dQ = np.full((n,) + (K + 1,) * n, np.nan)
    maxsum = 0.0
    for prof in itertools.product(range(K + 1), repeat=n):
        ch = [(p, k - 1) for p, k in enumerate(prof) if k > 0]
        if same == "exclude" and len(set(k for _, k in ch)) < len(ch):
            continue
        q = np.zeros(len(OWN[c]))
        if ch:
            ks = sorted(set(k for _, k in ch))
            Dch = Dr[:, ks]
            win = Dch.min(1) < dc
            am = Dch.argmin(1)
            new = Wo.copy()
            new[win] = 0.0
            for u, k in enumerate(ks):
                at = [oi[p] for p, kk in ch if kk == k]          # owners of the new stores on this point
                rows = np.flatnonzero(win & (am == u))
                for o_ in at:
                    new[rows, o_] += 1.0 / len(at)
            q = w @ (new - Wo)
        maxsum = max(maxsum, abs(q.sum()))
        for p, (o, f) in enumerate(players):
            F = rd[prof[p] - 1] * AREA[f] if prof[p] > 0 else 0.0
            P[(p,) + prof] = MU * rho(model, c, f) * q[oi[p]] - F
            dQ[(p,) + prof] = q[oi[p]]
    ok = np.ones((K + 1,) * n, bool)
    for p in range(n):
        ok &= P[p] >= np.nanmax(P[p], axis=p, keepdims=True) - 1e-6
    ok &= ~np.isnan(P[0])
    eq = [tuple(int(v) for v in e) for e in np.argwhere(ok)]
    lab = ["—"] + list(codes)
    return P, dQ, eq, lab, maxsum

def game_set(name, c, D, rd, codes, model, write_matrix=False, same=SAME_POINT):
    players = PLAYERS[c]
    P, dQ, eq, lab, maxsum = solve(c, players, D, rd, codes, model, same)
    n = len(players)
    br0 = []
    for p in range(n):
        idx = [0] * n
        sl = tuple(slice(None) if q == p else 0 for q in range(n))
        k = int(np.nanargmax(P[p][sl]))
        br0.append((lab[k], P[p][sl][k]))
    out = []
    for e in eq:
        out.append(dict(set=name, model=model, same_point=same, seg=c, n_eq=len(eq),
                        profile=", ".join(f"{o}→{lab[k]}" for (o, _), k in zip(players, e)),
                        payoffs=", ".join(f"{o} {P[(p,) + e]/1e6:+.2f}" for p, (o, _) in enumerate(players)),
                        br_current=", ".join(f"{o}→{b[0]} {b[1]/1e6:+.2f}" for (o, _), b in zip(players, br0)),
                        max_abs_sum_dQ=maxsum))
    vals = sorted(set(tuple(round(P[(p,) + e] / 1e6, 2) for p in range(n)) for e in eq))
    say(f"  [{name} {model} {c} same-point={same}] equilibria {len(eq)}, distinct payoff vectors {len(vals)}; "
        f"BR to current: " + out[0]["br_current"] if out else f"  [{name} {model} {c}] NO pure equilibrium")
    for r in out[:6]:
        say(f"      {r['profile']}  |  M₽/mo: {r['payoffs']}")
    if len(out) > 6:
        say(f"      ... {len(out)-6} more")
    if write_matrix and n == 2:
        M = pd.DataFrame([[f"{P[0, a, b]/1e6:+.2f} ; {P[1, a, b]/1e6:+.2f}" if not np.isnan(P[0, a, b]) else "—"
                           for b in range(len(lab))] for a in range(len(lab))],
                         index=[f"{players[0][0]}: {l}" for l in lab], columns=[f"{players[1][0]}: {l}" for l in lab])
        M.to_csv(OUT + f"p7_matrix_{name}_{c}.csv")
    return out, P, lab

say("\n=== B. location games (pure Nash; all owners of a segment are players, so dQ sums to zero) ===")
games = []
# B1. teammates' 18 points, as given (graph distances, their district rent)
say("-- B1. teammates' candidates x1..x6 (as given)")
Ptm = {}
for c in SEGS:
    m = (TMC.seg == c).values
    D, rd, codes = z["tm"][:, m].astype(float), TMC.rent_m2_month.values[m], TMC["код"].values[m]
    for model in MODELS:
        out, P, lab = game_set("TM", c, D, rd, codes, model, write_matrix=(model == "DIAG"))
        games += out
        Ptm[(c, model)] = (P, lab)
    for model in ["DIAG", "TM_RHO"]:                 # teammates' rule: both on one point not allowed
        out, P, lab = game_set("TM", c, D, rd, codes, model, same="exclude")
        games += out
        Ptm[(c, model + "_excl")] = (P, lab)
# B2. teammates' points moved to the nearest STRICT feasible node
say("-- B2. teammates' candidates moved to the nearest strict feasible point")
near = CS.set_index("node")
for c in SEGS:
    m = (TMC.seg == c).values
    D, rd, codes = z["tm_near"][:, m].astype(float), near.loc[TMC.near_node.values[m], "r_d"].values, TMC["код"].values[m]
    for model in ["DIAG", "TM_RHO"]:
        games += game_set("TM_NEAR", c, D, rd, codes, model)[0]
# B3. our candidates: teammates' rule on strict L + each player's own best point (DIAG) if > 800 m from the six
say("-- B3. our candidates y1..y6 (teammates' rule on strict L) + players' own best points b_*")
ourset = {}
for c in SEGS:
    T6 = OURC[OURC.seg == c]
    D6 = z["our"][:, (OURC.seg == c).values].astype(float)
    nodes, snaps, rd, codes, xs, ys = [], [], list(T6.r_d), list(T6.code), list(T6.x), list(T6.y)
    for o, f in PLAYERS[c]:
        r = BR[(BR.model == "DIAG") & (BR.L == "strict") & (BR.seg == c) & (BR.owner == o) & (BR.format == f)].iloc[0]
        k = near.loc[r.node]
        if all(np.hypot(k.x - x, k.y - y) >= SPACING_M for x, y in zip(xs, ys)):
            nodes.append(r.node); snaps.append(k.snap_m); rd.append(k.r_d); codes.append(f"b_{TM_CODE[o]}")
            xs.append(k.x); ys.append(k.y)
    D = np.hstack([D6, fwd(nodes, snaps)]) if nodes else D6
    ourset[c] = (D, np.array(rd), codes)
    say(f"  {c}: {len(codes)} candidates: {', '.join(codes)}")
    for model in MODELS:
        games += game_set("OUR", c, D, np.array(rd), codes, model, write_matrix=(model == "DIAG"))[0]
G_ = pd.DataFrame(games)
G_.to_csv(OUT + "p7_games.csv", index=False)
say(f"max |sum of dQ over owners| in any profile: {G_.max_abs_sum_dQ.max():.6f} (0 = constant-sum demand)")

# B4. teammates' tables 7/8 (BR to the current map on their 6 points): ours vs theirs
say("\n-- B4. teammates' points, one entrant (etap4 tables 7, 8, BR files): ours (DIAG, TM_RHO) vs etap4")
brt = []
for c in SEGS:
    m = (TMC.seg == c).values
    D, rd, codes = z["tm"][:, m].astype(float), TMC.rent_m2_month.values[m], TMC["код"].values[m]
    ci = SEGS.index(c)
    for o, f in PLAYERS[c]:
        try:
            their = pd.read_csv(ARCH_RES + f"лучший_ответ_{c}_{TM_CODE[o]}.csv").set_index("код")
        except FileNotFoundError:
            their = None
        for k, code in enumerate(codes):
            cap = D[:, k] < DCUR[ci]
            new = W[ci] @ cap
            own = (W[ci] * WO[c][:, OWN[c].index(o)]) @ cap
            row = dict(seg=c, owner=o, format=f, code=code, new=new, cannib=own, dQ_owner=new - own,
                       rent=rd[k] * AREA[f],
                       gain_DIAG=MU * rho("DIAG", c, f) * (new - own) - rd[k] * AREA[f],
                       gain_TMRHO=MU * rho("TM_RHO", c, f) * (new - own) - rd[k] * AREA[f])
            if their is not None and code in their.index:
                t = their.loc[code]
                row.update(their_new=t["спрос_новой"], their_cannib=t["каннибализация"], their_gain=t["прибыль"])
            brt.append(row)
BRT = pd.DataFrame(brt)
BRT.to_csv(OUT + "p7_br_tm.csv", index=False)
for (c, o), d in BRT.groupby(["seg", "owner"], sort=False):
    rk = lambda s: list(d.code.values[np.argsort(-s.values)])
    say(f"  {c} {o}: rank by gain ours DIAG {rk(d.gain_DIAG)} | TM_RHO {rk(d.gain_TMRHO)} | etap4 {rk(d.their_gain)}; "
        f"new demand corr ours/etap4 {np.corrcoef(d.new, d.their_new)[0,1]:.2f}, sum {d.new.sum():,.0f} vs {d.their_new.sum():,.0f}")
    for _, r in d.iterrows():
        say(f"     {r.code}: new {r.new:,.0f} ({r.their_new:,.0f}), cannib {r.cannib:,.0f} ({r.their_cannib:,.0f}), "
            f"gain DIAG {r.gain_DIAG/1e6:+.2f}, TM_RHO {r.gain_TMRHO/1e6:+.2f}, etap4 {r.their_gain/1e6:+.2f} M₽")
# B5. where the difference with etap4 comes from, on their own points: (1) their building file (their shares, their
# distances euclid x 1.30) -> (2) our P2c shares + our stores, euclid x 1.30 -> (3) our shares + walking graph (BASE)
from scipy.spatial import cKDTree
from pyproj import Transformer
tmb = pd.read_csv(ARCH_RES + "здания_назначение.csv")
bb = pd.read_parquet(OUT + "buildings_ttk.parquet")
to_m = Transformer.from_crs(4326, 32637, always_xy=True)
tin_x, tin_y = to_m.transform(tin.lon.values, tin.lat.values)
dec = []
for c in SEGS:
    ci = SEGS.index(c)
    cd = pd.read_csv(ARCH_RES + f"кандидаты_{c}.csv")
    ms = (tin.segment == c).values
    de = cKDTree(np.c_[tin_x[ms], tin_y[ms]]).query(np.c_[bb.x, bb.y])[0] * 1.30
    cx, cy = to_m.transform(cd.lon.values, cd.lat.values)
    for k, r in cd.iterrows():
        q1 = tmb[f"D{c}"].values @ (np.hypot(tmb.x.values - r.x, tmb.y.values - r.y) * 1.30 < tmb[f"до_{c}"].values)
        q2 = W[ci] @ (np.hypot(bb.x.values - cx[k], bb.y.values - cy[k]) * 1.30 < de)
        kk = np.flatnonzero((TMC.seg.values == c) & (TMC["код"].values == r["код"]))[0]
        q3 = W[ci] @ (z["tm"][:, kk] < DCUR[ci])
        dec.append(dict(seg=c, code=r["код"], district=r["район"], etap4=q1, our_shares_euclid=q2, our_graph=q3))
DEC = pd.DataFrame(dec)
DEC.to_csv(OUT + "p7_decomp.csv", index=False)
say("\n-- B5. new-store demand on etap4 points: etap4 file -> our shares (euclid x1.3) -> our graph (BASE)")
for c, d in DEC.groupby("seg", sort=False):
    say(f"  {c}: totals {d.etap4.sum():,.0f} -> {d.our_shares_euclid.sum():,.0f} -> {d.our_graph.sum():,.0f}; "
        + "; ".join(f"{r.code} {r.etap4:,.0f}->{r.our_shares_euclid:,.0f}->{r.our_graph:,.0f}" for _, r in d.iterrows()))

# etap4 L matrix vs ours (same points, same orientation: rows X5, columns Магнит; teammates' exclusion rule)
for c in ["L", "H"]:
    P, lab = Ptm[(c, "TM_RHO_excl")]
    for p, (o, _) in enumerate(PLAYERS[c]):
        try:
            M = pd.read_csv(ARCH_RES + f"матрица_{c}_{TM_CODE[o]}.csv", index_col=0).values
        except FileNotFoundError:
            continue
        ours = P[p] / 1e6
        okm = ~np.isnan(M) & ~np.isnan(ours)
        say(f"  matrix {c} {o}: etap4 vs ours TM_RHO corr {np.corrcoef(M[okm], ours[okm])[0,1]:.2f}, "
            f"mean |diff| {np.abs(M[okm]-ours[okm]).mean():.2f} M₽; vs DIAG corr "
            f"{np.corrcoef(M[okm], (Ptm[(c,'DIAG_excl')][0][p]/1e6)[okm])[0,1]:.2f}")

# ---------- C. new entrants ----------
say("\n=== C. new entrants ===")
# C(a) a new store joins an existing chain: franchisee (point profit, counts own-chain capture) vs chain (network gain)
ja = []
for model in ["DIAG", "C0"]:
    for c, o, f in cases:
        fp = MU * rho(model, c, f) * CS[f"{c}_dQ"] - CS.r_d * AREA[f]
        ng = gain(CS, c, o, f, model)
        i, j = fp.idxmax(), ng.idxmax()
        ja.append(dict(model=model, seg=c, owner=o, format=f, S=AREA[f], franch_best_district=CS.district[i],
                       franch_point_profit=fp[i], franch_cannib_share=CS[f"{c}_cap_{o}"][i] / max(CS[f"{c}_dQ"][i], 1),
                       network_gain_at_franch_point=ng[i], chain_best_district=CS.district[j], chain_best_gain=ng[j],
                       same_point=bool(i == j),
                       share_pts_franch_yes_chain_no=float(((fp > 0) & (ng <= 0)).sum() / max((fp > 0).sum(), 1))))
JA = pd.DataFrame(ja)
JA.to_csv(OUT + "p7_entrant_join.csv", index=False)
for _, r in JA[JA.model == "DIAG"].iterrows():
    say(f"  (a) {r.seg} {r.format}: franchisee best {r.franch_best_district} {r.franch_point_profit/1e6:+.2f} M₽ "
        f"(cannib {r.franch_cannib_share:.0%}, chain gets {r.network_gain_at_franch_point/1e6:+.2f}); chain best "
        f"{r.chain_best_district} {r.chain_best_gain/1e6:+.2f}; of franchisee-profitable points chain says no: "
        f"{r.share_pts_franch_yes_chain_no:.0%}")
# C(b) independent entrant (no own network): choose type c and point x; S = segment mean area in TTK
jb = []
for model in ["DIAG", "C0", "M0"]:
    for c in SEGS:
        for Sname, S in [("segment_mean", S_IND[c]), ("small_200", 200.0)]:
            gv = MU * RHO[model][c] * CS[f"{c}_dQ"] - CS.r_d * S
            i = gv.idxmax()
            top = spaced_top(CS, gv, TOP, SPACING_M)
            jb.append(dict(model=model, seg=c, S_variant=Sname, S=S, best_district=CS.district[i], lon=CS.lon[i],
                           lat=CS.lat[i], dQ=CS[f"{c}_dQ"][i], gain=gv[i], n_profitable=int((gv > 0).sum()),
                           share_profitable=float((gv > 0).mean()),
                           top5=" | ".join(f"{CS.district[k]} {gv[k]/1e6:+.2f}" for k in top)))
JB = pd.DataFrame(jb)
JB.to_csv(OUT + "p7_entrant_indep.csv", index=False)
for model in ["DIAG", "C0", "M0"]:
    d = JB[(JB.model == model) & (JB.S_variant == "segment_mean")]
    best = d.loc[d.gain.idxmax()]
    say(f"  (b) {model}: " + "; ".join(f"{r.seg} S {r.S:.0f} best {r.best_district} {r.gain/1e6:+.2f} M₽, profitable "
        f"{r.share_profitable:.0%}" for _, r in d.iterrows()) + f"  => type {best.seg}")
say("\nwritten: p7_br.csv, p7_br_top.csv, p7_br_S.csv, p7_br_tm.csv, p7_games.csv, p7_matrix_*.csv, "
    "p7_entrant_join.csv, p7_entrant_indep.csv")
