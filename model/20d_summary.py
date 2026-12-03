### .venv\Scripts\python.exe model\20d_summary.py
# P7d dynamics: merge the queue results (model/data/p7_dyn_queue/results, maps, traces) -> p7_dyn_runs.csv,
# p7_dyn_maps.csv, p7_dyn_traces.csv; write the summary and the implied costs (p7_dyn_implied.csv). No new runs.
# Needed only if the machine that finished last stopped before the summary (the workers write it themselves).
SUMMARY_ONLY = True
exec(compile(open("model/20_dynamics.py", encoding="utf-8").read(), "model/20_dynamics.py", "exec"))
