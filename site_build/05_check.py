### .venv\Scripts\python.exe online_appendix\site_build\05_check.py
# Checks of the built site and export: every internal link and anchor resolves, every image / video exists, the anchor
# list (paper/review/appendix_anchors.md) points to existing ids, no secrets / raw-data files in the repository folder.
# In : online_appendix/docs/*.html, paper/review/appendix_anchors.md, online_appendix/**
# Out: printout (OK / problems)
import os, re, glob

DOCS = "online_appendix/docs"
ANCH = "paper/review/appendix_anchors.md"
pages = {os.path.basename(p): open(p, encoding="utf-8").read() for p in glob.glob(f"{DOCS}/*.html")}
ids = {p: set(re.findall(r'\bid="([^"]+)"', h)) for p, h in pages.items()}
A8_KEYS = set(re.findall(r'add\("([^"]+)"', pages.get("a8.html", ""))) | {"time-L", "time-M", "time-H", "dyn-L", "dyn-M",
                                                                       "dyn-H", "stores-L", "stores-M", "stores-H"}
bad = []
for p, h in pages.items():
    for href in re.findall(r'href="([^"]+)"', h):
        if href.startswith(("http", "mailto")):
            continue
        f, _, a = href.partition("#")
        f = f or p
        if f.endswith(".html"):
            if f not in pages:
                bad.append((p, href, "no page"))
            elif a and f != "a8.html" and a not in ids[f]:
                bad.append((p, href, "no anchor"))
        elif not os.path.exists(f"{DOCS}/{f}"):
            bad.append((p, href, "no file"))
    for src in re.findall(r'src="([^"]+)"', h):
        if not src.startswith("http") and not os.path.exists(f"{DOCS}/{src}"):
            bad.append((p, src, "no media"))
for line in open(ANCH, encoding="utf-8"):
    m = re.match(r"\| `([a-z0-9]+\.html)#([^`]+)`", line)
    if m:
        f, a = m.groups()
        ok = a in A8_KEYS if f == "a8.html" else a in ids.get(f, set())
        if not ok:
            bad.append((ANCH, f + "#" + a, "anchor missing"))
text = " ".join(re.sub(r"<[^>]+>", " ", h) for p, h in pages.items() if p != "a8.html")
for w in ["TODO", "ё", "РИСУНКА ЕЩЕ НЕТ", "??"]:
    n = text.count(w)
    if n:
        bad.append(("site text", w, f"{n} times"))
tables = " ".join(re.findall(r"<table.*?</table>", " ".join(pages.values()), re.S))
if "Фасол" in tables:                                               # owner 02.12: Фасоль out of all TABLES (the text
    bad.append(("site tables", "Фасол", f"{tables.count('Фасол')} times"))   # sentence on why it is excluded stays)
files = [p for p in glob.glob("online_appendix/**/*", recursive=True) if os.path.isfile(p) and "_work" not in p]
for p in files:
    b = os.path.basename(p).lower()
    if b in ("calib_dist.npz", "p7_graph.npz", "p7_cand_dist.npz", "p7_exit_cache.npz"):   # owner 03.12 (REP)
        if os.path.getsize(p) > 95e6:
            bad.append((p, "", "over GitHub 100 MB file limit"))
        continue
    if b == ".env" or b.endswith((".pem", ".key", ".ps1", ".jsonl", ".gpkg", ".npz", ".npy", ".pdf", ".tex")) \
            or "cian_proxy" in b:
        bad.append((p, "", "forbidden file type"))                  # .pdf / .tex: owner 03.12, no paper text files
for p, h in pages.items():                                          # REP: no PDF links, no stale REC numbers
    for w in ["long_version", "akgrnm", "0.8-1.5", "2.7~млн", "2.7 млн"]:
        if w in h:
            bad.append((p, w, "stale / PDF"))
    for href in re.findall(r'href="(?!http)([^"]*\.pdf)', h):        # external report PDFs (x5.ru etc.) are fine
        bad.append((p, href, "local PDF link"))
print(f"pages {len(pages)}, ids {sum(map(len, ids.values()))}, repository files {len(files)}, "
      f"{sum(map(os.path.getsize, files)) / 1e6:.1f} MB")
print("\n".join(map(str, bad)) if bad else "OK: links, anchors, media, anchor list, no forbidden files")
