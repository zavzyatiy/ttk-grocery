### .venv\Scripts\python.exe model\24_rec_b12.py
# REC B12 (2026-12-03): "single peak" check. For every player of the one-move game (p7_exitlib.PLAYERS), base model
# DIAG (M3, margin 25 %), empty action set: gain of opening at each strict feasible point (gv = margin x rho x
# captured demand - rent, same as best_reply). Peak = best point. Compare its gain with the gains of the OTHER feasible
# points within 300 m (median, share > 0); also the best zone (max median gain within 300 m, the paper's rule).
# Out: model/data/rec_b12_log.txt, rec_b12_peaks.csv
import os
import sys
sys.path.insert(0, os.path.abspath("model"))
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import p7_exitlib as L_

OUT = "model/data/"
MDL = "DIAG"
R_M = 300.0
PEAK_RATIO = 0.5        # single peak if median of neighbours < 50 % of the peak gain
log = open(OUT + "rec_b12_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); log.write(s + "\n"); log.flush()

C = L_.C
XY = np.c_[C.x.values, C.y.values]
tree = cKDTree(XY)
NB = tree.query_ball_point(XY, R_M)
say(f"model {MDL}, strict feasible points {len(C)}, radius {R_M:.0f} m (x, y of p7_feasible.csv), "
    f"neighbours per point median {np.median([len(n) - 1 for n in NB]):.0f}")
out = []
for c in L_.SEGS:
    ci = L_.SEGS.index(c)
    for p, (o, f) in enumerate(L_.PLAYERS[c]):
        _, _, _, gv, _, _ = L_.best_reply(ci, c, p, [], MDL)
        b = int(np.argmax(gv))
        nb = [k for k in NB[b] if k != b]
        g_nb = gv[nb]
        zone = np.array([np.median(gv[n]) for n in NB])
        z = int(np.argmax(zone))
        o_ = dict(seg=c, owner=o, format=f, peak_gain=gv[b], peak_district=C.district[b], n_nb=len(nb),
                  nb_median=np.median(g_nb) if len(nb) else np.nan, nb_max=g_nb.max() if len(nb) else np.nan,
                  nb_share_pos=(g_nb > 0).mean() if len(nb) else np.nan,
                  zone_median=zone[z], zone_district=C.district[z], zone_dist_to_peak=float(np.hypot(*(XY[z] - XY[b]))))
        o_["ratio"] = o_["nb_median"] / o_["peak_gain"]
        o_["single_peak"] = bool(o_["ratio"] < PEAK_RATIO)
        out.append(o_)
        say(f"{c} {o} / {f}: peak {gv[b]/1e6:.2f} M/mo in {C.district[b]}; {len(nb)} points within 300 m: median "
            f"{o_['nb_median']/1e6:.2f}, max {o_['nb_max']/1e6:.2f}, profitable {o_['nb_share_pos']*100:.0f}%; "
            f"ratio {o_['ratio']:.2f} -> single peak {o_['single_peak']}; best zone {C.district[z]} median "
            f"{zone[z]/1e6:.2f} ({o_['zone_dist_to_peak']:.0f} m from peak)")
pd.DataFrame(out).to_csv(OUT + "rec_b12_peaks.csv", index=False)
log.close()
