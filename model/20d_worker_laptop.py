### .venv\Scripts\python.exe model\20d_worker_laptop.py
# P7d dynamics grid, worker on THIS laptop (main machine). Takes jobs from the shared queue model/data/p7_dyn_queue/
# (share this folder on the network so the PC can join with 20d_worker_pc.py). Restartable: rerun to continue; every
# finished run is a file in p7_dyn_queue/results/. When all jobs are done, the last machine writes the summary.
N_JOBS_SET = 10                                      # owner 30.11: 12 logical cores, leave 2 to the system
MANAGER_SET = True                                   # REC3: the laptop cleans stale results + writes fp_manifest.json
exec(compile(open("model/20_dynamics.py", encoding="utf-8").read(), "model/20_dynamics.py", "exec"))
