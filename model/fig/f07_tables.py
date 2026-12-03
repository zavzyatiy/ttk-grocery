### .venv\Scripts\python.exe model\fig\f07_tables.py
# Column widths of ALL paper tables (owner 30.11, FIG round 4): no hand-made breaks, headers wrap by themselves,
# columns neither too wide nor too narrow. Runs LAST, after f01..f06 (they rewrite paper/tables/*.tex).
# Method (the automatic table layout of HTML/CSS, widths measured by LaTeX itself in the paper's fonts):
#   for every column j:  min_j = the widest word that must not be broken (header words, body words; a numeric
#                        or short body cell is one unbreakable piece), max_j = preferred width = the widest
#                        body cell in one line, or half of the header (header may take two lines), not < min_j.
#   A = table width (\textwidth, \textheight for sideways) minus the column gaps.
#   sum max <= A : w = max + slack shared in proportion to max (all fits, table still fills the line);
#   sum min <  A : w = min + (A - sum min) * (max - min) / sum(max - min) (each column gets what it lacks
#                  in proportion to how much it lacks);
#   sum hard < A : header words may be hyphenated by TeX (down to HEAD_SOFT of the word), body cells never break;
#   otherwise    : overflow is reported (needs a shorter header or a sideways table).
#   Result: tabularx with every column X and its \hsize factor, factors sum to the number of columns.
# Files: paper/tables/**/*.tex (FULL floats) and the inline tables of paper/draft/sections/*.tex, rewritten in
# place (idempotent: the alignment of each column is read back from the current spec).
import os
import re
import glob
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8")
DRAFT = "paper/draft"
FILES = sorted(glob.glob("paper/tables/*.tex") + glob.glob("paper/tables/appendix/*.tex")
               + glob.glob(DRAFT + "/sections/*.tex") + glob.glob("paper/final/floats/tab_*.tex"))   # R3: final floats
CACHE = "model/fig/_cache/colw"
PAD = 3.0                       # pt of safety on every measured width (factor rounding, glue)
SEP_TIGHT = 4.0                 # pt, column gap for tables that do not fit with the default 6 pt
TIGHT_MARK = "% colw: tight"
NAME_MAX = 0.25                 # a body cell up to this share of \textwidth is a name: kept on one line if possible
HEAD_SOFT = 0.6                 # only if a table cannot fit: a header word may be hyphenated down to 60% of it
HEAD_LINES = 2                  # a header may take this many lines before its column is widened for it
BS = chr(92)
os.makedirs(CACHE, exist_ok=True)


# ---------- small LaTeX parsing helpers ----------
def group(s, i):
    """s[i] == '{' -> (content, index after the closing brace)."""
    d = 0
    for j in range(i, len(s)):
        if s[j] == "{" and (j == 0 or s[j - 1] != BS):
            d += 1
        elif s[j] == "}" and s[j - 1] != BS:
            d -= 1
            if d == 0:
                return s[i + 1:j], j + 1
    raise ValueError("unbalanced braces")


def split_top(s, sep):
    """Split on sep at brace depth 0 (and outside $...$); '\\&' is not a separator."""
    out, d, m, cur, i = [], 0, False, "", 0
    while i < len(s):
        ch = s[i]
        if ch == BS and i + 1 < len(s) and s[i + 1] in "&{}$%":
            cur += s[i:i + 2]; i += 2; continue
        if ch == "{":
            d += 1
        elif ch == "}":
            d -= 1
        elif ch == "$":
            m = not m
        if d == 0 and not m and s.startswith(sep, i):
            out.append(cur); cur = ""; i += len(sep); continue
        cur += ch; i += 1
    out.append(cur)
    return out


def parse_spec(spec):
    """Column spec -> list of alignments 'l' / 'c' / 'r' (one per column)."""
    al, i, pre = [], 0, ""
    while i < len(spec):
        ch = spec[i]
        if ch in " |":
            i += 1
        elif ch in ">@<":
            g, i = group(spec, i + 1)
            if ch == ">":
                pre += g
        elif ch in "lcrXpmb":
            if ch in "pmb":
                _, i = group(spec, i + 1)
            else:
                i += 1
            if "centering" in pre:
                al.append("c")
            elif "raggedleft" in pre:
                al.append("r")
            elif "raggedright" in pre or ch in "Xpmb":
                al.append("l")
            else:
                al.append(ch)
            pre = ""
        else:
            raise ValueError("spec token " + ch + " in " + spec)
    return al


RULE = re.compile(r"^\s*(\\(toprule|midrule|bottomrule|hline)|\\cmidrule(\([a-z]*\))?\{[^}]*\}|"
                  r"\\addlinespace(\[[^\]]*\])?)\s*")


def rows_of(body):
    """Tabular body -> (header rows, body rows); a row = list of cells (str); multicolumn cells kept raw."""
    head, rows, seen_mid = [], [], False
    for r in split_top(body, BS + BS):
        r = r.strip()
        while True:
            m = RULE.match(r)
            if not m:
                break
            if m.group(2) == "midrule":                  # not \cmidrule
                seen_mid = True
            r = r[m.end():]
        r = re.sub(r"^\[[^\]]*\]", "", r).strip()          # \\[2pt] leftovers
        if not r:
            continue
        cells = [c.strip() for c in split_top(r, "&")]
        (rows if seen_mid else head).append(cells)
    return head, rows


MC = re.compile(r"^\\multicolumn\{(\d+)\}")


def expand(row):
    """Row -> list of (first column, span, text)."""
    out, j = [], 0
    for c in row:
        m = MC.match(c)
        if m:
            k = int(m.group(1)); i = m.end()
            _, i = group(c, i)                   # its alignment
            txt, _ = group(c, i)
            out.append((j, k, txt)); j += k
        else:
            out.append((j, 1, c)); j += 1
    return out


def lines_of(cell):
    """Forced lines of a cell: \\newline and \\makecell{a \\\\ b}."""
    m = re.match(r"^\\makecell(\[[^\]]*\])?\{", cell)
    if m:
        cell, _ = group(cell, m.end() - 1)
        return [x.strip() for x in split_top(cell, BS + BS)]
    return [x.strip() for x in cell.split(BS + "newline")]


def words(line):
    return [w for w in split_top(line.replace("~", BS + "nobreakspace{}"), " ") if w.strip()]


NUMERIC = re.compile(r"[A-Za-zА-Яа-я]{3,}")
def numeric(line):
    """Numbers, signs, short codes (no word of 3+ letters)."""
    plain = re.sub(r"\\[A-Za-z]+", "", re.sub(r"\$[^$]*\$", "", line))
    return not NUMERIC.search(plain)


def unbreakable(line):
    """Numbers, signs, short codes, one- and two-word names: one piece (never wrapped or hyphenated)."""
    plain = re.sub(r"\$[^$]*\$", "", line)
    plain = re.sub(r"\\[A-Za-z]+", "", plain)
    return not NUMERIC.search(plain) or len(words(line)) <= 2      # names like "Азбука вкуса", "Сегмент L"


# ---------- collect tables ----------
TABLE_ENV = re.compile(r"\\begin\{(table|sidewaystable)\}(.*?)\\end\{\1\}", re.S)
TAB_BEGIN = re.compile(r"\\begin\{(tabularx|tabular)\}")
jobs = []                                   # (file, float start, float end, info)
for f in FILES:
    src = open(f, encoding="utf-8").read()
    for m in TABLE_ENV.finditer(src):
        fl = m.group(0)
        t = TAB_BEGIN.search(fl)
        if not t:
            continue
        env = t.group(1); i = t.end()
        width = None
        if env == "tabularx":
            width, i = group(fl, i)
        spec, i = group(fl, i)
        j = fl.index(BS + "end{" + env + "}", i)
        size = re.search(r"\\(scriptsize|footnotesize|small|normalsize)\b", fl[:t.start()])
        lab = re.search(r"\\label\{([^}]*)\}", fl)
        jobs.append(dict(file=f, a=m.start(), b=m.end(), tab_a=t.start(), spec_b=i, body_a=i, body_b=j,
                         end_b=j + len(BS + "end{" + env + "}"), env=env, spec=spec, body=fl[i:j],
                         side=m.group(1) == "sidewaystable", size=size.group(1) if size else "normalsize",
                         label=lab.group(1) if lab else f))
print("tables:", len(jobs))

# ---------- measure every piece with LaTeX (paper preamble, table font size) ----------
pieces = {}
def piece(size, text):
    k = (size, text)
    if k not in pieces:
        pieces[k] = len(pieces)
    return pieces[k]

for jb in jobs:
    head, rows = rows_of(jb["body"])
    jb["al"] = parse_spec(jb["spec"])
    n = len(jb["al"])
    jb["cells"] = []                         # (col, span, is_head, [lines])
    for ish, rr in ((True, head), (False, rows)):
        for r in rr:
            for c0, k, txt in expand(r):
                jb["cells"].append((c0, k, ish, lines_of(txt)))
    for c0, k, ish, ls in jb["cells"]:
        for ln in ls:
            piece(jb["size"], ln)
            for w in words(ln):
                piece(jb["size"], w)
    if max((c0 + k for c0, k, _, _ in jb["cells"]), default=0) != n:
        print("  WARNING column count", jb["label"], n)

pre = open(DRAFT + "/main.tex", encoding="utf-8").read().split(BS + "begin{document}")[0]
doc = [pre, BS + "begin{document}", BS + "newbox" + BS + "mbox",
       BS + "typeout{TW:" + BS + "the" + BS + "textwidth}" + BS + "typeout{TH:" + BS + "the" + BS + "textheight}"
       + BS + "typeout{SEP:" + BS + "the" + BS + "tabcolsep}"]
for (size, text), i in pieces.items():
    doc.append(BS + "sbox" + BS + "mbox{" + BS + size + " " + text + "}" + BS + "typeout{W:" + str(i) + ":"
               + BS + "the" + BS + "wd" + BS + "mbox}")
doc.append(BS + "end{document}")
tex = os.path.abspath(CACHE + "/colw.tex")
open(tex, "w", encoding="utf-8").write("\n".join(doc) + "\n")
p = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-output-directory=" + os.path.abspath(CACHE), tex],
                   cwd=DRAFT, capture_output=True)
log = open(CACHE + "/colw.log", encoding="utf-8", errors="replace").read()
W = {int(a): float(b) for a, b in re.findall(r"W:(\d+):([\d.]+)pt", log)}
TW = float(re.search(r"TW:([\d.]+)pt", log).group(1)); TH = float(re.search(r"TH:([\d.]+)pt", log).group(1))
SEP = float(re.search(r"SEP:([\d.]+)pt", log).group(1))
print(f"measured {len(W)} of {len(pieces)} pieces; textwidth {TW} pt, textheight {TH} pt, tabcolsep {SEP} pt")
assert len(W) == len(pieces), "LaTeX measurement failed: see " + CACHE + "/colw.log"
wd = lambda size, text: W[pieces[(size, text)]]


# ---------- widths ----------
def layout(jb, SEP):
    n, sz = len(jb["al"]), jb["size"]
    # three levels of minimum width, from strict to loose; the loosest level that still fits is used
    #   mn   : nothing is broken except text at spaces (header words whole, names whole)
    #   hard : long header words may get real TeX hyphens (down to HEAD_SOFT of the word)
    #   soft : also two-word names in the body may wrap at the space (numbers still never break)
    mn, mx, hard, soft, names = [0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n   # names: short cells whole
    spans = []
    for c0, k, ish, ls in jb["cells"]:
        if not "".join(ls).strip():
            continue
        if k == n and not ish:
            continue                                     # full-width group subheading
        nat = max(wd(sz, ln) for ln in ls)
        longest = max(wd(sz, w) for ln in ls for w in words(ln))
        if ish:
            wmin = longest; pref = max(wmin, nat / HEAD_LINES); wh = ws = HEAD_SOFT * wmin
        else:
            wmin = max((wd(sz, ln) if unbreakable(ln) else max(wd(sz, w) for w in words(ln))) for ln in ls)
            wname = max((wd(sz, ln) if wd(sz, ln) <= NAME_MAX * TW else 0.0) for ln in ls)
            pref = nat; wh = wmin
            ws = max((wd(sz, ln) if numeric(ln) else max(wd(sz, w) for w in words(ln))) for ln in ls)
        if k > 1:
            spans.append((c0, k, wmin, pref)); continue
        mn[c0] = max(mn[c0], wmin); mx[c0] = max(mx[c0], pref); names[c0] = max(names[c0], wmin, 0 if ish else wname)
        hard[c0] = max(hard[c0], wh); soft[c0] = max(soft[c0], ws)
    for c0, k, wmin, pref in spans:                      # a spanning header needs room across its columns
        have = sum(mn[c0:c0 + k]) + 2 * SEP * (k - 1)
        if have < wmin:
            for j in range(c0, c0 + k):
                mn[j] += (wmin - have) / k
    names = [max(a, b) for a, b in zip(names, mn)]
    mn, hard, soft, names = ([x + PAD for x in v] for v in (mn, hard, soft, names))   # rounding must never cut a measured word
    hard = [min(a, b) for a, b in zip(hard, mn)]; soft = [min(a, b) for a, b in zip(soft, hard)]
    mx = [max(a, b + PAD) for a, b in zip(names, mx)]
    A = (TH if jb["side"] else TW) - 2 * SEP * n
    levels = [("fits", mx), ("shared", names), ("short cells wrap", mn), ("hyphen", hard), ("wrap names", soft)]
    if sum(mx) <= A:
        w = [m + (A - sum(mx)) * m / sum(mx) for m in mx]; mode = "fits"
    else:
        w, mode = soft[:], f"OVERFLOW by {sum(soft) - A:.0f} pt"
        for (_, hi), (name, lo) in zip(levels[:-1], levels[1:]):
            if sum(lo) < A:     # each column gets its lower level plus a share of what it lacks to the upper one
                w = [l + (A - sum(lo)) * (h - l) / (sum(hi) - sum(lo)) for l, h in zip(lo, hi)]; mode = name
                break
    f = [round(x * n / sum(w), 3) for x in w]
    f[-1] = round(n - sum(f[:-1]), 3)
    return f, mode, mn, mx, A, w


ALIGN = {"l": BS + "raggedright", "c": BS + "centering", "r": BS + "raggedleft"}
def colspec(al, f):
    return "".join(">{" + BS + "hsize=" + f"{x:.3f}" + BS + "hsize" + BS + "linewidth=" + BS + "hsize"
                   + ALIGN[a] + BS + "arraybackslash" + BS + "hspace{0pt}}X" for a, x in zip(al, f))


def clean_body(body):
    """\\makecell{a \\\\ b} -> 'a b' (hand-made breaks are replaced by normal wrapping)."""
    while True:
        m = re.search(r"\\makecell(\[[^\]]*\])?\{", body)
        if not m:
            return body
        g, e = group(body, m.end() - 1)
        body = body[:m.start()] + " ".join(x.strip() for x in split_top(g, BS + BS)) + body[e:]


by_file = {}
for jb in jobs:
    by_file.setdefault(jb["file"], []).append(jb)
for f, js in by_file.items():
    src = open(f, encoding="utf-8").read()
    for jb in sorted(js, key=lambda x: -x["a"]):                     # from the end: offsets stay valid
        fac, mode, mn, mx, A, w = layout(jb, SEP)
        tight = ""
        if mode not in ("fits", "shared", "short cells wrap"):          # before breaking words: narrower gaps between columns
            r = layout(jb, SEP_TIGHT)
            if True:                                # tight gaps always leave more room than breaking words
                fac, mode, mn, mx, A, w = r
                mode += " tight"
                tight = BS + "setlength{" + BS + "tabcolsep}{" + str(SEP_TIGHT) + "pt}" + TIGHT_MARK + "\n"
        width = BS + ("textheight" if jb["side"] else "textwidth")
        new = (BS + "begin{tabularx}{" + width + "}{" + colspec(jb["al"], fac) + "}" + clean_body(jb["body"])
               + BS + "end{tabularx}")
        a, b = jb["a"] + jb["tab_a"], jb["a"] + jb["end_b"]
        pre_tab = src[:a]
        if pre_tab.endswith(TIGHT_MARK + "\n"):     # remove the mark of an earlier run (idempotent)
            pre_tab = pre_tab[:pre_tab.rindex(BS + "setlength{" + BS + "tabcolsep}")]
        src = pre_tab + tight + new + src[b:]
        print(f"  {jb['label']:22s} {len(jb['al'])} col, {mode:8s} min {sum(mn):5.0f} / pref {sum(mx):5.0f} / "
              f"avail {A:5.0f} pt; factors " + " ".join(f"{x:.2f}" for x in fac))
    open(f, "w", encoding="utf-8").write(src)
print("done")
