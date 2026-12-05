### .venv\Scripts\python.exe model\20d_fp_stamp.py
# REC3 (04.12), run ONCE before the REC3 inputs change: writes results/<key>.fp (input fingerprint) next to every
# existing queue result that has none, using the inputs on disk now (= the inputs the REC2 grid was computed on).
# Afterwards 20d_prepare.py keeps exactly the results whose inputs did not change (e.g. segment L, model M3).
FP_STAMP_SET = True
N_JOBS_SET = 10
exec(compile(open("model/20_dynamics.py", encoding="utf-8").read(), "model/20_dynamics.py", "exec"))
