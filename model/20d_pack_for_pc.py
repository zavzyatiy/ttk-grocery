### .venv\Scripts\python.exe model\20d_pack_for_pc.py
# P7d: copy exactly the files the second PC needs for 20d_worker_pc.py into transfer_pc/ (code + inputs, ~0.4 GB).
# No secrets (.env, certs/) and no .venv are copied. On the PC: install Python 3.12, create .venv, pip install the
# versions in transfer_pc/requirements_dyn.txt, then run from the transfer_pc folder: .venv\Scripts\python.exe model\20d_worker_pc.py
import os
import shutil

DST = "transfer_pc"
FILES = ["model/20_dynamics.py", "model/20d_worker_pc.py", "model/20d_test_net.py", "model/20f_progress.py", "model/p7_dynlib.py",
         "model/data/calib_c0_category.csv", "model/data/calib_dist.npz", "model/data/p7_br.csv", "model/data/p7_exit.csv",
         "model/data/p7_feasible.csv", "model/data/p7_graph.npz", "model/data/params.csv", "model/data/stores.csv",
         "data/external/wacc/moex_zcyc_2026-11-27.json", "data/external/wacc/moex_tqob_2026-11-27.json",
         "data/financials/msfo_smartlab.csv"] + \
        [f"data/financials/raw/smartlab_{t}.html" for t in ["X5", "MGNT", "LENT"]] + \
        [f"model/data/p7_dyn_{k}.npy" for k in ["kptr", "kr", "kd", "kk", "bptr", "bk", "bd"]]
n = 0
for f in FILES:
    os.makedirs(os.path.join(DST, os.path.dirname(f)), exist_ok=True)
    shutil.copy2(f, os.path.join(DST, f)); n += os.path.getsize(f)
with open(os.path.join(DST, "requirements_dyn.txt"), "w") as fh:
    fh.write("numpy==2.5.5\npandas==3.1.1\nscipy==1.18.1\njoblib==1.6.0\n")
print(f"{len(FILES)} files, {n/1e6:.0f} MB -> {DST}/")
