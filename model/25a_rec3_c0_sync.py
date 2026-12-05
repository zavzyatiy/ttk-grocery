### .venv\Scripts\python.exe model\25a_rec3_c0_sync.py
# REC3 (owner 04.12: accept the new M2 scalar automatically, as in REC2): write the C0_fit level multiplier from
# model/data/calib_c0_fit.csv (11_c0.py) into the literal C0_MULT of the game / exit / dynamics scripts, so that M2
# (= C0) runs use the calibration on the current revenue and k. Prints old -> new; changes nothing if equal.
# In : model/data/calib_c0_fit.csv.  Out: model/{17_game,17b_fullgame,18_phantom_exit,19_exit_game,p7_dynlib,p7_exitlib}.py
#      (C0_MULT only), model/data/rec3_c0_sync_log.txt
import re
import pandas as pd

FILES = ["model/17_game.py", "model/17b_fullgame.py", "model/18_phantom_exit.py", "model/19_exit_game.py",
         "model/p7_dynlib.py", "model/p7_exitlib.py"]
F = pd.read_csv("model/data/calib_c0_fit.csv").set_index("variant")
new = round(float(F.loc["C0_fit", "lam"]), 6)
# "C0_MULT = 0.501322" or "MU, VAT, C0_MULT = 0.25, 1.10, 0.501322"
PAT = re.compile(r"^(C0_MULT = |MU, VAT, C0_MULT = 0\.25, 1\.10, )(0\.\d+)(.*)$", re.M)
log = []
for f in FILES:
    t = open(f, encoding="utf-8").read()
    m = PAT.findall(t)
    assert len(m) == 1, (f, m)
    old = float(m[0][1])
    if abs(old - new) < 5e-7:
        log.append(f"{f}: C0_MULT {old:.6f} unchanged")
        continue
    t = PAT.sub(lambda r: f"{r.group(1)}{new:.6f}  # REC3 KM k + density-priced formats (was {old:.6f})", t)
    open(f, "w", encoding="utf-8").write(t)
    log.append(f"{f}: C0_MULT {old:.6f} -> {new:.6f}")
print("\n".join(log))
open("model/data/rec3_c0_sync_log.txt", "w", encoding="utf-8").write("\n".join(log) + "\n")
