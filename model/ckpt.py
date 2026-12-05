### helper module (REC3), imported by long scripts: from ckpt import ck
# Phase checkpoints inside long scripts. Active only when the step runner model/25_rec3_chain.py sets the environment
# variable CKPT_DIR (one folder per step AND per hash of the step's script + inputs), so a step stopped half-way resumes
# from its last finished phase and a changed input never reuses an old phase. Without CKPT_DIR: a plain call.
import os
import pickle

D = os.environ.get("CKPT_DIR")


def ck(name, fn):
    """result of fn() for phase `name`: loaded from CKPT_DIR/<name>.pkl if present, else computed and saved"""
    if not D:
        return fn()
    p = os.path.join(D, name + ".pkl")
    if os.path.exists(p):
        with open(p, "rb") as fh:
            return pickle.load(fh)
    r = fn()
    os.makedirs(D, exist_ok=True)
    with open(p + ".tmp", "wb") as fh:
        pickle.dump(r, fh)
    os.replace(p + ".tmp", p)
    return r
