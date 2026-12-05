### .venv\Scripts\python.exe model\20d_prepare.py
# REC3 (04.12): prepare the shared dynamics queue for the CURRENT inputs, no runs: results computed on other inputs
# (fingerprint in results/<key>.fp differs) are moved to p7_dyn_queue/stale_<time>/, fp_manifest.json and jobs.csv are
# written. After this the PC may join at any time (pc_run.bat); the laptop joins with 20d_worker_laptop.py.
MANAGER_SET = True
PREPARE_ONLY_SET = True
N_JOBS_SET = 10
exec(compile(open("model/20_dynamics.py", encoding="utf-8").read(), "model/20_dynamics.py", "exec"))
