### .venv\Scripts\python.exe model\26_rec4_check.py
# REC4 (owner 05.12): one check that every model input agreed with the owner (MODEL §7, KNOWLEDGE up to REC4) is what
# the model files actually hold, and that every recalculated output is newer than the REC4 inputs.
# In : model/data/{level_coef.csv, stores.csv, km_small_formats.csv, calib_c0_fit.csv, rec3_state/stamps.json,
#      p7_dyn_queue/fp_manifest.json}, the scripts that carry C0_MULT / margins.
# Out: model/data/rec4_check_log.txt (OK / BAD per line, BAD count at the end)
import os
import re
import json
import time
import pandas as pd

D = "model/data/"
T0 = time.mktime(time.strptime("2026-12-05 00:24:00", "%Y-%m-%d %H:%M:%S"))   # REC4 chain start (01_stores rerun)
TOL = 0.006
# k: point, low, high (MODEL §7: KM 04.12, REC3.1 bounds, REC4 Super Lenta)
K = {"Пятёрочка": (1.67, 1.33, 1.90), "Магнит": (1.67, 1.33, 1.90), "Дикси": (1.335, 1.19, 1.43),
     "Перекрёсток": (1.42, 1.17, 1.73), "Перекрёсток Select": (1.42, 1.17, 1.73), "Eurospar": (1.38, 1.21, 1.38),
     "Eurospar Express": (1.38, 1.21, 1.38), "Супер Лента": (1.50, 1.29, 1.67), "Магнолия": (1.0, 1.0, 1.02),
     "ВкусВилл": (1.19, 1.11, 1.21), "Азбука вкуса": (1.09, 1.06, 1.12), "Азбука daily": (1.0, 1.0, 1.0)}
# model area of a format (mode over stores = what games / CIAN filter use), TOTAL m2 (REC4: one base)
AREA = {"Пятёрочка": 550, "Магнит": 480, "Дикси": 470, "Перекрёсток": 1550, "Перекрёсток Select": 300,
        "Eurospar": 1380, "Eurospar Express": 280, "Супер Лента": 1200, "Магнолия": 280, "ВкусВилл": 200,
        "Азбука вкуса": 720, "Азбука daily": 280}
# density-priced formats: Moscow revenue per store incl. k, mln rub / yr excl. VAT (KM K4/K5) = rev_year_mln x k
REV_K = {"Eurospar": 1142.6, "Eurospar Express": 228.5, "Азбука daily": 208.1, "Перекрёсток Select": 150.1}
C0_FILES = ["model/17_game.py", "model/17b_fullgame.py", "model/18_phantom_exit.py", "model/19_exit_game.py",
            "model/p7_dynlib.py", "model/p7_exitlib.py"]
HAND = ["model/24_rec_b12.py", "model/24_rec_b14.py", "model/10_type_mix.py", "model/15_alternatives.py", "model/13_e3_huff.py"]
HAND_OUT = ["rec_b12_log.txt", "rec_b12_peaks.csv", "rec_b14_log.txt",
            "calib_Amt.csv", "alt_log.txt", "calib_e3_log.txt"]   # REC4: 10_type_mix (areas) -> 15, 13 rerun by hand

out, bad = [], 0
def chk(ok, s):
    global bad
    bad += not ok
    out.append(("OK  " if ok else "BAD ") + s)

lc = pd.read_csv(D + "level_coef.csv")
kk = lc[lc.param.eq("k_moscow")].set_index("format")
for f, (v, lo, hi) in K.items():
    r = kk.loc[f]
    chk(abs(r.value - v) < TOL and abs(r.low - lo) < TOL and abs(r.high - hi) < TOL,
        f"k {f}: {r.value} ({r.low}-{r.high}) vs agreed {v} ({lo}-{hi})")
chk(set(kk.index) == set(K), f"k formats in level_coef.csv: {sorted(set(kk.index) ^ set(K)) or 'same set'}")
oth = lc[~lc.param.eq("k_moscow")].set_index("param")
chk(abs(oth.loc["vat", "value"] - 1.10) < 1e-9, f"VAT {oth.loc['vat', 'value']} vs 1.10")
chk(abs(oth.loc["kappa", "value"] - 0.30) < 1e-9, f"kappa {oth.loc['kappa', 'value']} vs 0.30")

s = pd.read_csv(D + "stores.csv")
t = s[s.in_ttk & s.segment.notna()]                      # Фасоль (10) has no segment, outside the model
chk(len(t) == 538, f"model stores inside TTK {len(t)} vs 538")
for f, a in AREA.items():
    m = t[t.format.eq(f)].area_m2
    chk(len(m) > 0 and float(m.mode().iloc[0]) == a, f"area {f}: mode {m.mode().iloc[0] if len(m) else 'none'} vs {a} "
        f"({len(m)} stores, min {m.min()}, max {m.max()})")
chk(not ((t.format.eq("Eurospar") & t.area_m2.eq(1000)) | (t.format.eq("Азбука daily") & t.area_m2.eq(200))).any(),
    "no Eurospar / Азбука daily store left on the selling anchor 1000 / 200")
chk(((t.F_month - t.area_m2 * t.r_d).abs() <= 1).all(), "F_month = area_m2 x r_d for all 538")
for f, rv in REV_K.items():
    x = t[t.format.eq(f)].rev_year_mln * K[f][0]
    chk(((x - rv).abs() < 0.2).all(), f"revenue {f} incl. k: {x.min():.1f}-{x.max():.1f} vs {rv} (density x SELLING area)")
vv = t[t.chain.eq("ВкусВилл")]
chk(vv.rev_src.str.contains("0.47").all(), "ВкусВилл revenue x offline 0.47")

c0 = round(float(pd.read_csv(D + "calib_c0_fit.csv").set_index("variant").loc["C0_fit", "lam"]), 6)
for f in C0_FILES:
    v = re.findall(r"C0_MULT = (?:0\.25, 1\.10, )?(0\.\d+)", open(f, encoding="utf-8").read())
    chk(len(v) == 1 and abs(float(v[0]) - c0) < 5e-7, f"C0_MULT {f}: {v} vs calib_c0_fit {c0}")
for f in ["model/17_game.py", "model/p7_dynlib.py", "model/p7_exitlib.py"]:
    tx = open(f, encoding="utf-8").read()
    chk(bool(re.search(r"MU, VAT, C0_MULT = 0\.25, 1\.10,|MU = 0\.25|0\.25", tx)), f"margin 0.25 present in {f}")

am = pd.read_csv(D + "calib_Amt.csv", dtype={"id": str}).query("variant == 'BASE'")[["id", "area_m2"]].merge(
    s[["id", "area_m2"]].astype({"id": str}), on="id", suffixes=("_amt", "_st"))
chk((am.area_m2_amt == am.area_m2_st).all() and len(am) == 538, f"calib_Amt.csv area = stores.csv area for {len(am)} stores "
    f"(differ {(am.area_m2_amt != am.area_m2_st).sum()})")

# freshness: every output of every chain step and of the hand-run scripts is newer than the REC4 start
st = json.load(open(D + "rec3_state/stamps.json", encoding="utf-8"))
old = []
for name, rec in st.items():
    if name == "QUEUE":
        continue
    tt = time.mktime(time.strptime(rec["t"], "%Y-%m-%d %H:%M:%S"))
    if tt < T0:
        old.append(f"{name} (stamp {rec['t']})")
    for p in rec.get("outputs", []):
        if os.path.exists(p) and os.path.getmtime(p) < T0 and not p.endswith((".py", ".npy", ".npz")) and "_stale_" not in p:   # graph caches; old runs set aside by the step
            old.append(f"{name}: {p} older than REC4")
chk(not old, "chain steps and outputs newer than REC4 start" + ("" if not old else ": " + "; ".join(old[:20])))
for f in HAND_OUT:
    chk(os.path.getmtime(D + f) > T0, f"{f} rerun after REC4 start")
for f in ["paper/final/floats", "paper/tables"]:
    o = [os.path.join(dp, x) for dp, _, fn in os.walk(f) for x in fn if os.path.getmtime(os.path.join(dp, x)) < T0]
    chk(not o, f"{f}: files older than REC4 {len(o)} {o[:8]}")

# dynamics queue: every job has a result with the fingerprint of the current inputs
Q = D + "p7_dyn_queue/"
man = json.load(open(Q + "fp_manifest.json", encoding="utf-8"))
nv = sum(os.path.exists(Q + f"results/{k}.csv") and open(Q + f"results/{k}.fp", encoding="utf-8").read().strip() == fp
         for k, fp in man.items() if os.path.exists(Q + f"results/{k}.fp"))
chk(nv == len(man) == 660, f"dynamics queue: {nv} of {len(man)} results valid for the current inputs")
chk(os.path.getmtime(Q + "fp_manifest.json") > T0, "fp_manifest.json written after REC4 start")

out.append(f"\nBAD {bad}")
print("\n".join(out))
open(D + "rec4_check_log.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
