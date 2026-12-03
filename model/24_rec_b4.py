### .venv\Scripts\python.exe model\24_rec_b4.py
# REC B4 (2026-12-03): why the exit / closures part of P7 runs on 536 stores, not 538.
# 19b_preempt.py -> p7_exitlib.preempt_chunk skips a store j when AFF[j] is empty, AFF[j] = buildings for which j is
# the nearest store of its segment (walking graph, tie 0.5 m, 19_exit_game.store_chunk). This script lists those stores,
# their nearest same-segment store and the buildings they would serve. Out: model/data/rec_b4_log.txt
import numpy as np
import pandas as pd

OUT = "model/data/"
SEGS = ["L", "M", "H"]
TIE_M = 0.5
log = open(OUT + "rec_b4_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); log.write(s + "\n"); log.flush()

st = pd.read_csv(OUT + "stores.csv", dtype={"id": str})
if "address" not in st.columns:        # REP 03.12: public repository has no addresses -> same text as the masked log
    st["address"] = "<адрес>"
z = np.load(OUT + "calib_dist.npz", allow_pickle=True)
DIST, ids = z["dist"], list(z["ids"])
S = pd.DataFrame({"id": ids}).merge(st, on="id", how="left")
g = np.load(OUT + "p7_graph.npz")
DCUR = g["dcur"]
say(f"stores in calib_dist: {len(S)}; buildings: {DIST.shape[0]}")

empty = []
for j in range(len(S)):
    ci = SEGS.index(S.segment[j])
    if not (DIST[:, j] <= DCUR[ci] + TIE_M).any():
        empty.append(j)
say(f"stores nearest to no building (skipped in closures): {len(empty)} -> closures run on {len(S) - len(empty)}")

lat0 = np.deg2rad(55.75)
for j in empty:
    r = S.loc[j]
    say(f"\n{r.id} | {r.chain} | {r.format} | seg {r.segment} | {r.owner_group} | {r.district} | {r.address} | "
        f"area {r.area_m2} | F_month {r.F_month:.0f}")
    seg = np.flatnonzero((S.segment.values == r.segment) & (np.arange(len(S)) != j))
    dx = (S.lon.values[seg] - r.lon) * 111320 * np.cos(lat0); dy = (S.lat.values[seg] - r.lat) * 110540
    d = np.hypot(dx, dy); o = np.argsort(d)[:3]
    for k in o:
        q = S.loc[seg[k]]
        say(f"   straight-line {d[k]:.0f} m: {q.id} | {q.chain} | {q.owner_group} | {q.address}")
    # buildings for which j is closest by its own walking distance vs the current nearest of the segment
    gap = DIST[:, j] - DCUR[SEGS.index(r.segment)]
    b = np.argsort(gap)[:5]
    say("   5 buildings where j comes closest to being nearest: walking dist to j, to current nearest, nearest store:")
    for i in b:
        cols = np.flatnonzero(S.segment.values == r.segment)
        k = cols[np.argmin(DIST[i, cols])]
        say(f"      bld {i}: {DIST[i, j]:.0f} m vs {DCUR[SEGS.index(r.segment)][i]:.0f} m -> {S.chain[k]} {S.id[k]} "
            f"({S.address[k]}), same owner: {S.owner_group[k] == r.owner_group}")
log.close()
