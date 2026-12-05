### .venv\Scripts\python.exe online_appendix\site_build\04_export.py
# Code and DERIVED data for the public repository (online_appendix/ = repository root). Paths mirror the working project,
# so a script reads model/data/... from the repository root as it does in the project.
# Not exported (owner 01.12, tasks/R6.md): raw 2ГИС / ЦИАН / ГИС ЖКХ data and their point-level copies (store names and
# addresses, listing ids, listing coordinates, building-level flat prices), teammates' inputs (New Documents/), copyrighted
# report PDFs, Rosstat archives, binary caches and multi-MB traces, LAN / proxy tooling, .env, certs/.
# In : *.py (project root), model/*.py, model/fig/*.py, model/data/*, data/financials/*, data/external/*, data/*.csv
# Out: online_appendix/{code copies, model/data, data/...}, online_appendix/site_build/_work/export_log.txt
import os, re, glob, shutil
import pandas as pd

OUT = "online_appendix"
LOG = []

# ---------------------------------------------------------------- code
ROOT_SKIP = {"08_cian_scrape.py", "17_cian_commercial.py"}          # Cian scrapers with proxy rotation: not published
# REP3: 20d_pack_for_pc.py and 20d_worker_laptop.py are published (model/25_rec3_chain.py runs them)
MODEL_SKIP = {"20d_worker_pc.py", "20d_test_net.py",
              "20d_test_compare.py", "20f_progress.py",
              "20d_worker_laptop_side.py"}                          # LAN tooling of the two-machine run (P7e; REP3: + side worker)
code = [f for f in glob.glob("[0-9][0-9]*_*.py") if f not in ROOT_SKIP] + ["config.py"]
code += [f.replace("\\", "/") for f in glob.glob("model/*.py") if os.path.basename(f) not in MODEL_SKIP]
code += [f.replace("\\", "/") for f in glob.glob("model/fig/*.py")]
for f in code:
    os.makedirs(os.path.dirname(f"{OUT}/{f}") or OUT, exist_ok=True)
    shutil.copy(f, f"{OUT}/{f}")
LOG.append(f"code: {len(code)} files; skipped {sorted(ROOT_SKIP | MODEL_SKIP)} + cian_proxy_pool.py, model/p7e_lan/, "
           f"notebooks, teammates' drafts")

# ---------------------------------------------------------------- derived data
DROP_COLS = {"address", "name", "Адрес", "listing_id", "street_listing_id", "dgis_orgs", "dgis_purpose",
             "cian_n_sale", "cian_n_rent", "cian_sale_m2_med"}
# REP 03.12: "flags" kept (codes rev_placeholder_magnit, segment_NA_fasol, kiosk_format; REP3: rev_same_as_azbuka gone since REC3,
# osm_contour_no_name; read by 07, 11, 12, 13, 24_rec_b8, f03 -> dropping it broke the replication of 24_rec_b8)
DATA_SKIP = {
    "p7_listings.csv": "ЦИАН: объявления по одному",
    "p7_dyn_pts_lst_all.csv": "ЦИАН: координаты помещений", "p7_dyn_pts_lst_street.csv": "ЦИАН: координаты помещений",
    "stores_reconcile_563.csv": "сверка с названиями и адресами 2ГИС",
    "p7_dyn_traces.csv": "68 МБ, трассы прогонов",
    # OLD (REP3, 03.12): "p7_dyn_traces_diag.csv": "5 МБ, трассы прогонов" -- now published: 20e_dyn_diag_plots.py reads it

    "p7_dyn_maps_rep3.csv": "повтор карт прогонов", "p7_full_react_L.csv": "матрица реакций, 2 МБ",
    "p7_full_react_H.csv": "матрица реакций, 2 МБ", "building_cost.parquet": "ЦИАН: цена жилья по зданиям",
    "building_cost_full.parquet": "ЦИАН: цена жилья по зданиям", "p7_dyn_log_Roman.txt": "служебный журнал",
    "p7_dyn_log_Roman-side.txt": "служебный журнал",                  # REP3: log of the side worker
}
os.makedirs(f"{OUT}/model/data", exist_ok=True)
ADDR = sorted({a for a in pd.read_csv("model/data/stores.csv").address.dropna().astype(str) if len(a) > 5}, key=len,
              reverse=True)                                            # longest first: no partial masking
n_in = n_out = 0
for f in sorted(glob.glob("model/data/*.*")):
    b = os.path.basename(f); ext = os.path.splitext(b)[1]
    if ext not in (".csv", ".parquet", ".txt"):
        continue                                                       # .npz / .npy caches
    n_in += 1
    if b in DATA_SKIP:
        LOG.append(f"  skip model/data/{b}: {DATA_SKIP[b]}"); continue
    if ext == ".txt":                                                  # logs: store addresses masked
        t = open(f, encoding="utf-8", errors="replace").read()
        k = sum(t.count(a) for a in ADDR)
        for a in ADDR:
            t = t.replace(a, "<адрес>")
        t = re.sub(r"@ [^;\n]+", "@ <адрес>", t)                        # dropped non-stores: "name @ address"
        t, kp = re.subn(r"(?i)[a-z]:[\\/]+Users[\\/]+[^\\/\s]+[\\/]+Desktop[\\/]+micro_project[\\/]+", "<project>/", t)
        if kp:                                                         # REP3: local paths in stack traces / warnings
            LOG.append(f"  model/data/{b}: {kp} local paths masked")
        open(f"{OUT}/model/data/{b}", "w", encoding="utf-8").write(t); n_out += 1
        if k:
            LOG.append(f"  model/data/{b}: {k} store addresses masked")
        continue
    cols = pd.read_parquet(f).columns if ext == ".parquet" else pd.read_csv(f, nrows=0).columns
    if not any(c in DROP_COLS for c in cols) and b != "buildings_ttk.parquet":
        shutil.copy(f, f"{OUT}/model/data/{b}"); n_out += 1; continue           # byte copy: numbers stay exactly as is
    d = pd.read_parquet(f) if ext == ".parquet" else pd.read_csv(f, low_memory=False)
    drop = [c for c in d.columns if c in DROP_COLS]
    if b == "buildings_ttk.parquet":
        drop += [c for c in ["src", "R_rosstat", "R_strict", "W_upper", "oktmo", "res_source", "office_src", "gkh_nonres"]
                 if c in d.columns]
    d = d.drop(columns=drop)
    if ext == ".parquet":
        d.to_parquet(f"{OUT}/model/data/{b}", index=False)
    else:
        d.to_csv(f"{OUT}/model/data/{b}", index=False)
    n_out += 1
    if drop:
        LOG.append(f"  model/data/{b}: {len(d)} rows, dropped columns {drop}")
LOG.append(f"model/data: {n_in} csv/parquet/txt in -> {n_out} out")

extra = {"data/financials": ["concentration_shares.csv", "concentration_summary.csv", "msfo_smartlab.csv",
                             "rev_per_store_params.csv", "rsbu_bo_nalog.csv", "stores_rev_estimate.csv",
                             "table_all.csv", "table_ttk.csv", "README.md",
                             "smartlab_ifrs_fields.csv"],             # REP: parsed smart-lab rows for 24_rec_b3
         "data/external/moscow_coef": ["inputs.csv", "NOTES.md"],
         # REP3: inputs of the KM k estimates (14b..14f_km_*.py); report PDFs and saved retail.ru / vkusvill pages not published
         "data/external/moscow_coef/km": ["README.md", "inputs_km.csv", "osm_brand_counts.json"],
         "data/external/wacc": ["moex_tqob_2026-11-27.json", "moex_zcyc_2026-11-27.json"],
         "data": ["district_calibration.csv", "district_census_vs_2025.csv"],
         "data/final": ["district_summary.csv"]}
for d_, files in extra.items():
    os.makedirs(f"{OUT}/{d_}", exist_ok=True)
    for b in files:
        f = f"{d_}/{b}"
        if b.endswith(".csv") and any(c in DROP_COLS - {"name"} for c in pd.read_csv(f, nrows=0).columns):
            t = pd.read_csv(f, low_memory=False)
            drop = [c for c in t.columns if c in DROP_COLS - {"name"}]
            t.drop(columns=drop).to_csv(f"{OUT}/{f}", index=False)
            LOG.append(f"  {f}: dropped {drop}")
        else:
            shutil.copy(f, f"{OUT}/{f}")
LOG.append("data: " + ", ".join(f"{k}/ ({len(v)})" for k, v in extra.items()))

# ---------------------------------------------------------------- walking graph + distance caches (owner 03.12, REP)
# OSM walking graph (teammates' export of OpenStreetMap, ODbL) at its project path, so 13 / 16 / 19c / f00 read it as is.
# Caches: byte copies, except p7_exit_cache.npz (109 MB > GitHub's 100 MB) re-saved with savez_compressed (same arrays,
# np.load reads both). Not published: p7_dyn_*.npy (365 MB, rebuilt by 20_dynamics.py) and p7_dyn_cache_lst_*.npz
# (distances to Cian listing points, useless without the unpublished points).
import numpy as np
os.makedirs(f"{OUT}/New Documents", exist_ok=True)
shutil.copy("New Documents/lines.ttk.csv", f"{OUT}/New Documents/lines.ttk.csv")
CACHES = ["calib_dist.npz", "p7_graph.npz", "p7_cand_dist.npz"]
for b in CACHES:
    shutil.copy(f"model/data/{b}", f"{OUT}/model/data/{b}")
z = np.load("model/data/p7_exit_cache.npz")
arr = {k: z[k] for k in z.files}
np.savez_compressed(f"{OUT}/model/data/p7_exit_cache.npz", **arr)
z2 = np.load(f"{OUT}/model/data/p7_exit_cache.npz")
assert all(np.array_equal(arr[k], z2[k]) for k in arr)
LOG.append(f"graph: New Documents/lines.ttk.csv; caches {CACHES} + p7_exit_cache.npz (compressed "
           f"{os.path.getsize(OUT + '/model/data/p7_exit_cache.npz') / 1e6:.1f} MB, arrays identical)")

# ---------------------------------------------------------------- check: nothing secret, nothing raw
bad = [p for p in glob.glob(f"{OUT}/**/*", recursive=True)
       if os.path.basename(p) in (".env", "config.local.py") or "certs" in p.split(os.sep) or p.endswith((".key", ".pem"))]
assert not bad, bad
size = sum(os.path.getsize(p) for p in glob.glob(f"{OUT}/**/*", recursive=True) if os.path.isfile(p)
           and "_work" not in p)
LOG.append(f"repository size without site_build/_work: {size / 1e6:.1f} MB")
os.makedirs(f"{OUT}/site_build/_work", exist_ok=True)
open(f"{OUT}/site_build/_work/export_log.txt", "w", encoding="utf-8").write("\n".join(LOG) + "\n")
print("\n".join(LOG))
