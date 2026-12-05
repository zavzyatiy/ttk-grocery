### .venv\Scripts\python.exe model\21_timelapse.py
# Fun (owner 30.11): timelapse video of ONE dynamics path, segment M (4 owners), M3 (DIAG), base capex annuity.
# REP3 05.12 (owner): m = 0.75 (grid point nearest to m*_M = 0.81 after REC4; was 1.5 = near the old m*) and start from
# TODAY's map (was: empty map), so the store count stays near today's 154 and the layout starts from today's one (owner:
# "if the count is close to today's and the layout similar"). Today's stores are drawn as grey rings under the dots.
# seed 0 = the same path as run M_DIAG_m0.75_base_real_s0 of the 660-run grid (checked).
# Step 1: rerun the path with every open / close logged (Dyn.do_open / do_close wrapped). Step 2: draw frames, ffmpeg -> mp4.
# In : model/20_dynamics.py (section 1 only: WACC, capex annuity), model/p7_dynlib.py inputs, model/data/p7_dyn_runs.csv
# Out: model/data/p7_timelapse_moves.csv, paper/figures/video/p7d_timelapse_M.mp4 (30 fps) + p7d_timelapse_M_60s.mp4
# (12 fps, the site version). Rerun after any change of the M inputs: delete the moves csv first.
import os
import sys
import subprocess
import numpy as np
import pandas as pd

SEG, MDL, M_MULT, ANN_KEY, START, SEED = "M", "DIAG", 0.75, "base", "real", 0      # REP3 05.12: m 1.5 -> 0.75, empty -> real
FPS = 30
SLOW_R = 250                      # rounds 1..SLOW_R: one round per frame (the map fills up), then FAST_STEP rounds per frame
FAST_STEP = 4
HOLD_S = 3                        # still frames at the end, seconds
MOVES = "model/data/p7_timelapse_moves.csv"
FRAMES = "model/fig/_cache/timelapse/"
VIDEO = "paper/figures/video/p7d_timelapse_M.mp4"
VIDEO60, FPS60, HOLD60 = "paper/figures/video/p7d_timelapse_M_60s.mp4", 12, 4   # site version, ~1 min
SCRATCH_LOG = "model/fig/_cache/timelapse_wacc_log.txt"

sys.path.insert(0, "model")
import shutil; shutil.rmtree(FRAMES, ignore_errors=True)   # REP3: no stale frames
os.makedirs(FRAMES, exist_ok=True); os.makedirs(os.path.dirname(VIDEO), exist_ok=True)

# ---------- 1. rerun the path with a move log ----------
if not os.path.exists(MOVES):
    src = open("model/20_dynamics.py", encoding="utf-8").read()
    src = src[:src.index("# ---------- 2.")]                                   # WACC + annuity only, no grid
    src = src.replace('OUT + f"p7_dyn_log_{HOST}.txt"', repr(SCRATCH_LOG))        # do not touch the real log
    src = src.replace('WACC.to_csv(OUT + "p7_dyn_wacc.csv", index=False)', "pass")
    g = {"__name__": "dyn_setup"}
    exec(compile(src, "model/20_dynamics.py", "exec"), g)
    L_, ANN = g["L_"], g["ANN"]
    LOG = []
    _open, _close = L_.Dyn.do_open, L_.Dyn.do_close

    def do_open(s, p, k):
        sid = _open(s, p, k)
        LOG.append(("open", int(s.oi[p]), int(sid), 1, int(k)))
        return sid

    def do_close(s, sid):
        LOG.append(("close", int(s.own[sid]), int(sid), int(s.kind[sid]), int(s.ref[sid])))
        return _close(s, sid)
    L_.Dyn.do_open, L_.Dyn.do_close = do_open, do_close
    out = L_.dyn_run(SEG, MDL, M_MULT, ANN[ANN_KEY], START, SEED, trace=True)
    row, tr = out[0], out[-1]
    mv = tr.moves.values.astype(int); rnd = np.repeat(np.arange(1, len(mv) + 1), mv)
    assert len(rnd) == len(LOG), (len(rnd), len(LOG))
    D = pd.DataFrame(LOG, columns=["act", "own", "sid", "kind", "ref"]); D["round"] = rnd
    D["owner"] = [L_.OWN[SEG][o] for o in D.own]
    # today's stores of the segment = round 0 (sid j = column SEGCOL[j] of the distance matrix, kind 0)
    cols = L_.SEGCOL[SEG]
    D0 = pd.DataFrame({"act": "open", "own": [L_.OWN[SEG].index(o) for o in L_.S.owner_group.values[cols]],
                       "sid": np.arange(len(cols)), "kind": 0, "ref": cols, "round": 0})
    D = pd.concat([D0, D], ignore_index=True)
    D["owner"] = [L_.OWN[SEG][o] for o in D.own]
    from pyproj import Transformer
    st = pd.read_csv("model/data/stores.csv", dtype={"id": str}).set_index("id")   # ids as in p7_dynlib
    ll = st.loc[L_.S.id.values, ["lon", "lat"]].values                         # same order as the DIST columns
    sx, sy = Transformer.from_crs(4326, 32637, always_xy=True).transform(ll[:, 0], ll[:, 1])
    new = D.kind.values == 1
    D["x"] = np.where(new, L_.C.x.values[np.where(new, D.ref, 0)], sx[np.where(new, 0, D.ref)])
    D["y"] = np.where(new, L_.C.y.values[np.where(new, D.ref, 0)], sy[np.where(new, 0, D.ref)])
    D.to_csv(MOVES, index=False)
    R = pd.read_csv("model/data/p7_dyn_runs.csv")
    g0 = R[(R.seg == SEG) & (R.model == MDL) & (R.m_mult == M_MULT) & (R.ann_key == ANN_KEY) & (R.start == START) &
           (R.seed == SEED)].iloc[0]
    print(f"rerun: {len(LOG)} moves, {len(mv)} rounds, window mean {row['total_mean']:.3f} vs grid {g0.total_mean:.3f}")
D = pd.read_csv(MOVES)

# ---------- 2. frames ----------
sys.path.insert(0, "model/fig")
from f00_common import *                                              # noqa: E402  (map helpers, colours, fonts)
MV = pd.read_csv(MOVES)                                               # f00_common defines its own D
PLAYERS = {"Магнолия": "Магнолия", "X5": "Перекресток", "Сладкая жизнь": "Eurospar", "Лента": "Супер Лента"}
OWN_COL = {"X5": "#2370cd", "Магнолия": "#8e5bd0", "Лента": "#e8a317", "Сладкая жизнь": "#00a3a3"}   # = f04_p7.py
T = ttk(); segs = graph_segs()
last_r = int(MV["round"].max())
shots = list(range(1, min(SLOW_R, last_r) + 1)) + list(range(SLOW_R + FAST_STEP, last_r + 1, FAST_STEP))
if shots[-1] != last_r:
    shots.append(last_r)
fig, ax = plt.subplots(figsize=(7.2, 7.2), dpi=150)
base_map(ax, T, segs, lw=0.1, gcol="#e3e3e3")
fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.08)
M0 = MV[MV["round"] == 0]                                             # today's stores (REP3: start = today's map)
ax.scatter(M0.x, M0.y, s=70, facecolors="none", edgecolors="#9a9a9a", lw=0.8, zorder=4)
N0 = {o: int((M0.owner == o).sum()) for o in PLAYERS}
dots = {o: ax.scatter([], [], s=26, c=OWN_COL[o], edgecolors="white", lw=0.4, zorder=5) for o in PLAYERS}
flash_o = ax.scatter([], [], s=140, facecolors="none", edgecolors=INK, lw=1.2, zorder=6)
flash_c = ax.scatter([], [], s=60, marker="x", c="#d6453d", lw=1.6, zorder=6)
title = fig.text(0.02, 0.955, "", fontsize=13, color=INK, va="center")
sub = fig.text(0.02, 0.915, f"Супермаркеты (M), модель M3, прочие издержки m = {M_MULT:g}, старт с сегодняшней карты",
               fontsize=9.5, color=INK2, va="center")
spd = fig.text(0.98, 0.955, "", fontsize=10, color=INK2, ha="right", va="center")
cnt = {o: fig.text([0.02, 0.27, 0.54, 0.77][j], 0.055, "", fontsize=10, color=OWN_COL[o], va="center", fontweight="bold")
       for j, o in enumerate(PLAYERS)}
tot = fig.text(0.02, 0.02, "", fontsize=10.5, color=INK, va="center")
alive = {sid: (o, x, y) for sid, o, x, y in M0[["sid", "owner", "x", "y"]].itertuples(index=False)}   # sid -> (owner, x, y)
OLD = set(M0.sid)                                                     # sids of today's stores
i, n = len(M0), len(MV)                                               # round-0 rows are the start, not moves
for f_i, r in enumerate(shots):
    lo = i
    while i < n and MV["round"].iat[i] <= r:
        a, o, sid, x, y = MV.act.iat[i], MV.owner.iat[i], MV.sid.iat[i], MV.x.iat[i], MV.y.iat[i]
        if a == "open":
            alive[sid] = (o, x, y)
        else:
            alive.pop(sid, None)
        i += 1
    now = MV.iloc[lo:i]
    for o in PLAYERS:
        p = [(x, y) for oo, x, y in alive.values() if oo == o]
        dots[o].set_offsets(np.array(p) if p else np.empty((0, 2)))
    op, cl = now[now.act == "open"], now[now.act == "close"]
    flash_o.set_offsets(op[["x", "y"]].values if len(op) else np.empty((0, 2)))
    flash_c.set_offsets(cl[["x", "y"]].values if len(cl) else np.empty((0, 2)))
    spd.set_text("1 раунд = 1 кадр" if r <= SLOW_R else f"ускорение x{FAST_STEP}")
    title.set_text(f"Раунд {r} из {last_r}   ·   ходов {i - len(M0)}")
    for o in PLAYERS:
        cnt[o].set_text(f"{PLAYERS[o]} {sum(1 for v in alive.values() if v[0] == o)} ({N0[o]})")
    tot.set_text(f"всего {len(alive)} ({len(M0)}), на своих местах {len(OLD & alive.keys())}   ·   "
                 f"кольца и числа в скобках -- сегодня")
    fig.savefig(f"{FRAMES}f{f_i:05d}.png", facecolor="white")
plt.close(fig)
n_frames = len(shots)
print(f"{n_frames} frames -> {n_frames / FPS:.0f} s + {HOLD_S} s hold")

# ---------- 3. video ----------
cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", FRAMES + "f%05d.png",
       "-vf", f"tpad=stop_mode=clone:stop_duration={HOLD_S},scale=trunc(iw/2)*2:trunc(ih/2)*2",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", VIDEO]
subprocess.run(cmd, check=True)
print("video", VIDEO, f"{os.path.getsize(VIDEO) / 1e6:.1f} MB")
cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS60), "-i", FRAMES + "f%05d.png",
       "-vf", f"tpad=stop_mode=clone:stop_duration={HOLD60},scale=trunc(iw/2)*2:trunc(ih/2)*2",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", VIDEO60]
subprocess.run(cmd, check=True)
print("video", VIDEO60, f"{os.path.getsize(VIDEO60) / 1e6:.1f} MB")
