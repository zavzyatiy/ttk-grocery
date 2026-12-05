### .venv\Scripts\python.exe model\25_rec3_chain.py
# REC3 (owner 04.12): the whole recalculation chain in one restartable runner. Run it again at any time: finished
# steps are skipped, a stopped step resumes from its last finished phase, the dynamics queue keeps every finished run.
# * Step cache: a step is skipped if its stamp (model/data/rec3_state/stamps.json) equals the hash of: the script and
#   the local modules it imports, every model/data file it references by name (except its own outputs), and the stamps
#   of declared upstream steps. Outputs = files written by the step (static scan of the code + files whose mtime
#   changed during the last run). A changed input reruns exactly the steps that read it.
# * Phase checkpoints: CKPT_DIR = rec3_state/ckpt/<step>/<key> is passed to the step (model/ckpt.py, used by the long
#   scripts 12_e1, 17b, 19_exit, 24_rec_b2); removed after the step succeeds.
# * Dynamics: the shared file queue model/data/p7_dyn_queue (results carry an input fingerprint, 20_dynamics.py).
#   20d_prepare runs as soon as its inputs are final, so the PC can join at any moment (pc_run.bat over the LAN cable);
#   the laptop joins (20d_worker_laptop) after its static steps and then waits for the PC's last runs.
# * Pause: create the file model/data/rec3_state/STOP -> the chain stops after the current step (the dynamics worker
#   is stopped at once; its unfinished runs are released and redone). Delete STOP and rerun to continue.
# Out: model/data/rec3_state/{stamps.json, chain_log.txt, stdout_<step>.txt}
import os
import re
import sys
import json
import time
import glob
import shutil
import hashlib
import subprocess

PY = sys.executable
ST = "model/data/rec3_state/"
F_STAMPS, F_HC, F_LOG, F_STOP, F_LOCK = ST + "stamps.json", ST + "hash_cache.json", ST + "chain_log.txt", ST + "STOP", ST + "runner.lock"
SCAN = ["model/data", "paper/figures", "paper/tables", "paper/final/floats"]
SCAN_SKIP = {"p7_dyn_queue", "rec3_state", "archive_P5_raw"}
QDIR = "model/data/p7_dyn_queue/"
EXT = r"(?:csv|npz|npy|parquet|json|txt|png|tex|pdf|svg)"
DRY = os.environ.get("REC3_DRY") == "1"   # inspection only: print code / inputs / outputs per step, run nothing
WAIT_S, WORKER_EVERY_S = 120, 900          # queue wait: poll every 2 min, restart the laptop worker every 15 min

# (step name, script, declared upstream steps that a pure file-hash check could miss)
STEPS = [
    ("01_stores", "model/01_stores.py", []),
    ("04_params", "model/04_params.py", []),
    ("14_level_coef", "model/14_level_coef.py", []),
    ("07_profit", "model/07_profit.py", []),
    ("10_type_mix", "model/10_type_mix.py", []),   # REC4 05.12: calib_Amt.csv carries area_m2 (read by 13_e3, 15_alternatives)
    ("11_c0", "model/11_c0.py", []),
    ("25a_rec3_c0_sync", "model/25a_rec3_c0_sync.py", []),
    ("17_game", "model/17_game.py", ["25a_rec3_c0_sync"]),
    ("18_phantom_exit", "model/18_phantom_exit.py", ["25a_rec3_c0_sync"]),
    ("20d_pack_for_pc", "model/20d_pack_for_pc.py", ["25a_rec3_c0_sync"]),
    ("20d_prepare", "model/20d_prepare.py", ["25a_rec3_c0_sync"]),          # PC may join from here on
    ("12_e1_optuna", "model/12_e1_optuna.py", []),
    ("15_alternatives", "model/15_alternatives.py", []),
    ("22_r2_checks", "model/22_r2_checks.py", []),
    ("17b_fullgame", "model/17b_fullgame.py", ["25a_rec3_c0_sync"]),
    ("19_exit_game", "model/19_exit_game.py", ["25a_rec3_c0_sync"]),
    ("19b_preempt", "model/19b_preempt.py", ["19_exit_game"]),
    ("19c_listings_game", "model/19c_listings_game.py", ["17_game", "17b_fullgame", "19_exit_game"]),
    ("23_eq_shares", "model/23_eq_shares.py", ["17b_fullgame"]),
    ("24_rec_b2", "model/24_rec_b2.py", []),
    ("24_rec_b7", "model/24_rec_b7.py", []),
    ("24_rec_b8", "model/24_rec_b8.py", []),
    ("24_rec_b2_dyn", "model/24_rec_b2_dyn.py", []),                      # upper-k dynamics M + H, on the laptop
    ("QUEUE", None, ["20d_prepare"]),                                       # dynamics grid, laptop + PC
    ("20d_summary", "model/20d_summary.py", ["QUEUE"]),
    ("24_rec_b2_dyn_final", "model/24_rec_b2_dyn.py", ["20d_summary"]),    # implied m* vs the new base m*
    ("24_rec_b3", "model/24_rec_b3.py", ["20d_summary"]),
    ("24_rec_b6", "model/24_rec_b6.py", ["20d_summary"]),
    ("f01_stage1", "model/fig/f01_stage1.py", []),
    ("f02_stage2", "model/fig/f02_stage2.py", []),
    ("f03_model", "model/fig/f03_model.py", []),
    ("f04_p7", "model/fig/f04_p7.py", []),
    ("f06_p7d", "model/fig/f06_p7d.py", ["20d_summary"]),
    ("f08_final", "model/fig/f08_final.py", ["f01_stage1", "f02_stage2", "f03_model", "f04_p7", "f06_p7d"]),
    ("f07_tables", "model/fig/f07_tables.py", ["f08_final"]),               # LAST float (FIG rule) -> text facts ready
    ("13_e3_huff", "model/13_e3_huff.py", ["12_e1_optuna"]),   # owner 04.12: at the very end (Huff, not used in results, ~1 h)
]

os.makedirs(ST, exist_ok=True)
def say(s):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {s}"
    print(line, flush=True)
    with open(F_LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
def jload(f, d):
    try:
        with open(f, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return d
def jsave(f, x):
    with open(f + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(x, fh, ensure_ascii=False, indent=1)
    os.replace(f + ".tmp", f)

# ---------- one runner at a time ----------
def alive(pid):
    r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True)
    return str(pid) in r.stdout
if os.path.exists(F_LOCK):
    pid = int(open(F_LOCK).read().strip() or 0)
    if pid and alive(pid):
        print(f"another runner is active (pid {pid}); exit"); sys.exit(0)
open(F_LOCK, "w").write(str(os.getpid()))

# ---------- file hashes (cached by size + mtime) ----------
HC = jload(F_HC, {})
def fhash(p):
    try:
        s = os.stat(p)
    except OSError:
        return None
    sig = f"{s.st_size}:{s.st_mtime_ns}"
    if HC.get(p, [None])[0] == sig:
        return HC[p][1]
    h = hashlib.sha1()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    HC[p] = [sig, h.hexdigest()]
    return HC[p][1]

# ---------- what a script references / writes ----------
def local_mods(path, seen=None):
    """the script + local modules it imports or exec's (model/*.py, model/fig/*.py), recursively"""
    seen = seen if seen is not None else []
    if path in seen or not os.path.exists(path):
        return seen
    seen.append(path)
    t = open(path, encoding="utf-8").read()
    for m in re.findall(r"^\s*(?:import|from)\s+(\w+)", t, re.M):
        for d in ["model/", "model/fig/"]:
            if os.path.exists(d + m + ".py"):
                local_mods(d + m + ".py", seen)
    for m in re.findall(r"open\(\"(model/[\w/]+\.py)\"", t):
        local_mods(m, seen)
    return seen
def tokens(text):
    return set(re.findall(r"([\w\-.]+\." + EXT + r")\b", text))
def referenced(mods):
    out = set()
    for p in mods:
        for tk in tokens(open(p, encoding="utf-8").read()):
            if os.path.exists("model/data/" + tk):
                out.add("model/data/" + tk)
    return out
WRITE = re.compile(r"to_csv|to_parquet|np\.save|savez|savefig|to_file|write_text|\.write\(|open\([^)]*[\"'][wa]b?[\"']|"
                   r"os\.replace|shutil\.copy|json\.dump")
def static_outputs(mods):
    out = set()
    for p in mods:
        lines = open(p, encoding="utf-8").read().splitlines()
        var = {}
        for ln in lines:
            m = re.match(r"\s*([A-Za-z_]\w*)\s*=\s*(?:\w+\s*\+\s*)?f?[\"']([^\"']*?([\w\-.]+\." + EXT + r"))[\"']\s*(?:#.*)?$", ln)
            if m:
                var.setdefault(m.group(1), set()).add(m.group(3))
        for ln in lines:
            if WRITE.search(ln):
                tk = tokens(ln)
                for v, names in var.items():
                    if re.search(r"\b" + v + r"\b", ln):
                        tk |= names
                out |= {"model/data/" + x for x in tk}
    return out

def scan():
    snap = {}
    for root in SCAN:
        for dp, dn, fn in os.walk(root):
            dn[:] = [d for d in dn if d not in SCAN_SKIP]
            for f in fn:
                p = os.path.join(dp, f).replace("\\", "/")
                try:
                    s = os.stat(p); snap[p] = (s.st_size, s.st_mtime_ns)
                except OSError:
                    pass
    return snap

STAMPS = jload(F_STAMPS, {})
def key_of(name, mods, outs, deps):
    ref = sorted(referenced(mods) - set(outs))
    d = dict(code={p: fhash(p) for p in mods}, inputs={p: fhash(p) for p in ref},
             deps={x: STAMPS.get(x, {}).get("key") for x in deps})
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]

def stop_requested():
    return os.path.exists(F_STOP)

def run_script(name, script, env_extra=None, log_name=None):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", **(env_extra or {}))
    with open(ST + f"stdout_{log_name or name}.txt", "a", encoding="utf-8") as fh:
        fh.write(f"\n##### {time.strftime('%Y-%m-%d %H:%M:%S')} {script} #####\n"); fh.flush()
        p = subprocess.Popen([PY, script.replace("/", os.sep)], stdout=fh, stderr=subprocess.STDOUT, env=env)
        while p.poll() is None:
            time.sleep(2)
            if name == "QUEUE" and stop_requested():          # pause: stop the worker now, its runs are redone later
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
                p.wait(); return -9
        return p.returncode

# ---------- the dynamics queue ----------
def queue_valid():
    man = jload(QDIR + "fp_manifest.json", {})
    n = 0
    for k, fp in man.items():
        try:
            with open(QDIR + f"results/{k}.fp", encoding="utf-8") as fh:
                ok = fh.read().strip() == fp
        except OSError:
            ok = False
        n += ok and os.path.exists(QDIR + f"results/{k}.csv")
    return n, len(man), hashlib.sha1(json.dumps(man, sort_keys=True).encode()).hexdigest()[:16]
def hosts_running():
    out = {}
    for f in glob.glob(QDIR + "claims/*"):
        k = os.path.basename(f)
        if not os.path.exists(QDIR + f"results/{k}.csv"):
            try:
                h = open(f, encoding="utf-8").read().split(" ")[0]
            except OSError:
                continue
            out[h] = out.get(h, 0) + 1
    return out
def queue_step():
    n, N, key = queue_valid()
    if N and n == N and STAMPS.get("QUEUE", {}).get("key") == key:
        say(f"SKIP QUEUE (all {N} runs valid)"); return True
    t0, last_worker = time.time(), 0.0
    while True:
        if stop_requested():
            say("STOP file found -> pause in QUEUE"); return False
        n, N, key = queue_valid()
        if N and n == N:
            break
        if time.time() - last_worker > WORKER_EVERY_S:
            say(f"QUEUE: {n}/{N} valid; laptop worker starts (PC claims now: {hosts_running()})")
            rc = run_script("QUEUE", "model/20d_worker_laptop.py")
            last_worker = time.time()
            if rc == -9:
                say("STOP file found -> laptop worker killed, pause"); return False
            n, N, key = queue_valid()
            say(f"QUEUE: laptop worker exited rc={rc}; {n}/{N} valid; still running elsewhere: {hosts_running()}")
            continue
        time.sleep(WAIT_S)
    STAMPS["QUEUE"] = dict(key=key, t=time.strftime("%Y-%m-%d %H:%M:%S"), sec=round(time.time() - t0))
    jsave(F_STAMPS, STAMPS)
    say(f"DONE QUEUE: {N} runs valid ({(time.time()-t0)/60:.0f} min)")
    return True

# ---------- main loop ----------
if DRY:
    for name, script, deps in STEPS:
        if script:
            mods = local_mods(script); outs = static_outputs(mods)
            print(f"{name}: code {[os.path.basename(m) for m in mods]}")
            print(f"   in  {sorted(os.path.basename(x) for x in referenced(mods) - outs)}")
            print(f"   out {sorted(os.path.basename(x) for x in outs)}")
    os.remove(F_LOCK); sys.exit(0)
say(f"===== runner start, pid {os.getpid()} =====")
try:
    for name, script, deps in STEPS:
        if stop_requested():
            say(f"STOP file found -> pause before {name}"); break
        if script is None:
            if not queue_step():
                break
            continue
        mods = local_mods(script)
        rec = STAMPS.get(name, {})
        outs = static_outputs(mods) | set(rec.get("outputs", []))
        key = key_of(name, mods, outs, deps)
        if rec.get("key") == key and all(os.path.exists(p) for p in rec.get("outputs", [])):
            say(f"SKIP {name}"); continue
        ck = ST + f"ckpt/{name}/{key}"
        say(f"RUN  {name} (key {key}{', resumes from ' + str(len(os.listdir(ck))) + ' phases' if os.path.isdir(ck) else ''})")
        before, t0 = scan(), time.time()
        rc = run_script(name, script, dict(CKPT_DIR=os.path.abspath(ck)))
        if rc != 0:
            say(f"FAIL {name} rc={rc} after {time.time()-t0:.0f} s -> see {ST}stdout_{name}.txt; chain stopped"); break
        after = scan()
        changed = {p for p, v in after.items() if before.get(p) != v}
        outs = sorted((static_outputs(mods) | changed) & set(after) | {p for p in changed if p.startswith("model/data/")})
        key2 = key_of(name, mods, set(outs), deps)
        STAMPS[name] = dict(key=key2, outputs=sorted(set(outs)), t=time.strftime("%Y-%m-%d %H:%M:%S"),
                            sec=round(time.time() - t0))
        jsave(F_STAMPS, STAMPS); jsave(F_HC, HC)
        shutil.rmtree(ST + f"ckpt/{name}", ignore_errors=True)
        say(f"DONE {name} {time.time()-t0:.0f} s, {len(changed)} files written")
    else:
        say("ALLDONE")
finally:
    jsave(F_HC, HC)
    if os.path.exists(F_LOCK) and open(F_LOCK).read().strip() == str(os.getpid()):
        os.remove(F_LOCK)
