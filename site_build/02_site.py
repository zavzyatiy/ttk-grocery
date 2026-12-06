### .venv\Scripts\python.exe online_appendix\site_build\02_site.py
# Site of the online appendix (GitHub Pages from docs/): pages A1-A7 and A9 = text of the frozen long draft
# (paper/draft/sections) converted by pandoc, red draft notes removed, numbers of sections / figures / tables taken from the
# fresh work build of 01_long_pdf.py (_work/draft/main.aux). A8 = interactive map (03_map.py).
# Owner 03.12 (REP): no PDF of the paper in the public repository -> no PDF links, the long text lives only as A1-A7.
# Anchors are stable: page "a3.html", object "a3.html#a3-vcurve" (list -> paper/review/appendix_anchors.md).
# In : paper/draft/sections/*.tex, paper/tables/**/*.tex, paper/figures/**/*.png, paper/figures/video/*.mp4,
#      online_appendix/site_build/_work/draft/{main.aux, ref.bib}
# Out: online_appendix/docs/{index,a1..a7,a9}.html, style.css, figures/, video/; paper/review/appendix_anchors.md
import os, re, shutil, html
import pypandoc

SITE = "https://zavzyatiy.github.io/ttk-grocery/"    # owner's README line 5 (REP 03.12)
SEC = "online_appendix/site_build/_work/draft/sections"   # work copy of the draft, patched by 01_long_pdf.py (R7b)
TAB = "online_appendix/site_build/_work/tables"       # work copy of paper/tables, patched by 01_long_pdf.py (REP)
FIG = "paper/figures"
WORK = "online_appendix/site_build/_work/draft"
DOCS = "online_appendix/docs"
ANCH = "paper/review/appendix_anchors.md"

PAGES = {   # id: (title, short description for the index)
    "a1": ("Данные", "рынок, территория, игроки, сбор и чистка данных 2ГИС, ГИС ЖКХ, OSM, ЦИАН, спрос по зданиям"),
    "a2": ("Структура рынка и формы конкуренции", "концентрация, локальные монополии, цены, ассортимент, сервисы, спрос"),
    "a3": ("Модель", "выводы из описания рынка для модели, обзор теории, модель, параметры, равновесия и размещение"),
    "a4": ("Калибровка и альтернативные модели", "уровень выручки, лестница поправок, модели M1-M3, Хафф, Сейм"),
    "a5": ("Игра размещения", "постановка и метод, выбор игрока, проблемы стратегии, меры, ожидаемый эффект"),
    "a6": ("Проверка на помещениях ЦИАН", "устойчивость рекомендаций, свободные помещения, ограничения"),
    "a7": ("Динамика входа и выхода", "к чему сходится конкуренция, прочие издержки m*, перестановки магазинов, видео"),
    "a8": ("Интерактивная карта", "магазины, спрос по зданиям, время до магазина, выигрыш открытия, равновесия"),
    "a9": ("Код и воспроизводимость", "порядок запуска скриптов, данные в репозитории и что не публикуется"),
}
# draft subsection label (or appendix title) -> page; order inside a page = order in the draft
CHUNK_PAGE = {
    "sec:s1:industry": "a1", "sec:s1:territory": "a1", "sec:s1:players": "a1", "sec:s1:data": "a1",
    "sec:s1:spatial": "a1", "app:Данные": "a1",
    "sec:s2:conc": "a2", "sec:s2:local": "a2", "sec:s2:price": "a2", "sec:s2:assort": "a2", "sec:s2:demand": "a2",
    "sec:s2:forms": "a2", "app:Конкуренция": "a2",
    "sec:m:facts": "a3", "sec:m:theory0": "a3", "sec:m:model": "a3", "sec:m:params": "a3", "sec:m:eq": "a3",
    "app:Доли типов покупателей": "a3",
    "sec:m:calib": "a4", "sec:m:alt": "a4", "sec:m:theory": "a4", "app:Калибровка": "a4",
    "sec:reco:method": "a5", "sec:reco:player": "a5", "sec:reco:quo": "a5", "sec:reco:measures": "a5",
    "sec:reco:effect": "a5",
    "sec:reco:robust": "a6", "app:Игра размещения": "a6",
    "sec:reco:dyn": "a7", "app:Динамика": "a7",
    "app:Воспроизводимость": "a9",
}
# figures not used in the long draft: (file, page, caption)
EXTRA = [
    ("appendix/a3_sorting.png", "a3", "Сортировка Сейма: доля жителей типа против доли магазинов сегмента по районам, "
     "$\\rho$ -- ранговая корреляция Спирмена"),
    # OLD (REP3, 03.12): "... против 2000 случайных " (f03 now draws 20 000 permutations, REC B11)
    ("appendix/a3_spacing_perm.png", "a3", "Расстояния до ближайшего магазина своего сегмента против 20 000 случайных "
     "перестановок меток сегмента по тем же 538 адресам: L и M размещены как случайно, H разнесены дальше случайного"),
    ("appendix/a3_level_ladder.png", "a4", "Лестница поправок: завышение выручки в модели M1 по сегментам без поправок, "
     "с НДС, с московским коэффициентом и с весом работника 0.1"),
    ("appendix/a3_e1_profile.png", "a4", "Профили ошибки матрицы выбора формата: кривые почти плоские, поэтому "
     "матрица не идентифицируется"),
    ("appendix/a7_scheme.png", "a5", "Схема поиска равновесий игры размещения"),
    ("appendix/a7_feasible.png", "a5", "Допустимые места для нового магазина: строгое и широкое множество"),
    ("appendix/a7_gain_hist.png", "a5", "Распределение выигрыша открытия по допустимым точкам при марже 25, 12 и 8\\%"),
    ("appendix/a7_reaction.png", "a5", "На сколько ходов соперника каждая точка является лучшим ответом: ответ почти "
     "не зависит от соперника"),
    ("p7_threshold.png", "a5", "Порог статус-кво $y^*/y$ по сетям: во сколько раз должна упасть выручка с покупателя, "
     "чтобы ни одна точка не окупалась"),
    ("p7_eq_payoffs.png", "a5", "Выигрыши сетей в равновесии по моделям и маржам"),
    ("p7_phantom.png", "a5", "Фантомная проверка: магазин убирают с карты и считают, какая доля точек лучше его "
     "реального адреса (медиана 31\\% против 50\\% у случайной точки)"),
    ("appendix/a7_franchise.png", "a5", "Прибыль точки для франчайзи против выигрыша сети: красное -- франчайзи "
     "открыл бы, сети невыгодно"),
    ("appendix/a7_capacity.png", "a5", "Выручка нового магазина в лучшей точке против средней по сети"),
    # OLD (REP3, 03.12): "(233 из 536)" at margin 25 %; REC2 / p30: 231 of 536
    # OLD (REP3, 05.12): "(231 из 536)" (REC2); REC4 / p30 4.3: 257 of 536
    ("appendix/a7_exit_map.png", "a5", "Магазины, закрытие которых окупается (257 из 536)"),
    ("p7d_listings_map.png", "a6", "Свободные помещения ЦИАН внутри ТТК по площади и сдвиг лучшей точки при открытии "
     "только в свободном помещении нужной площади"),
]
VIDEO = "p7d_timelapse_M_60s.mp4"


def braced(s, i):
    """s[i] == '{' -> index after the matching '}'"""
    d = 0
    for j in range(i, len(s)):
        if s[j] == "{" and s[j - 1] != "\\":
            d += 1
        elif s[j] == "}" and s[j - 1] != "\\":
            d -= 1
            if d == 0:
                return j + 1
    raise ValueError(s[i:i + 80])


def drop_cmd(s, cmd):
    """remove \\cmd{...} with balanced braces"""
    out, k = [], 0
    while True:
        i = s.find(cmd + "{", k)
        if i < 0:
            return "".join(out) + s[k:]
        out.append(s[k:i]); k = braced(s, i + len(cmd))


def map_cmd(s, cmd, f):
    """replace \\cmd{arg} by f(arg)"""
    out, k = [], 0
    while True:
        i = s.find(cmd + "{", k)
        if i < 0:
            return "".join(out) + s[k:]
        j = braced(s, i + len(cmd))
        out.append(s[k:i]); out.append(f(s[i + len(cmd) + 1:j - 1])); k = j


# ---------------------------------------------------------------- labels from the fresh build
aux = open(f"{WORK}/main.aux", encoding="utf-8").read()
LAB = {}
for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}\{(\d+)\}", aux):
    LAB[m.group(1)] = (m.group(2), int(m.group(3)))
print("labels", len(LAB))

# ---------------------------------------------------------------- chunks of the draft
chunks = []   # (key, tex)
for f in ["01_stage1", "02_stage2", "03_model", "04_reco", "99_appendix"]:
    t = open(f"{SEC}/{f}.tex", encoding="utf-8").read()
    t = re.sub(r"\\input\{\.\./tables/([^}]*)\}",
               lambda m: open(f"{TAB}/{m.group(1)}.tex", encoding="utf-8").read(), t)
    t = drop_cmd(drop_cmd(t, "\\note"), "\\todo")
    t = re.sub(r"(?m)^%.*\n", "", t)
    t = re.sub(r"(?m)^Фасоль &.*\n", "", t)            # owner 02.12: Фасоль out of all tables (a2_services still has it)
    parts = re.split(r"(?=\\subsection\*?\{)", t)
    for p in parts[1:]:
        m = re.match(r"\\subsection\*\{([^}]*)\}", p)
        if m:
            key = "app:" + m.group(1)
            p = p[m.end():]                     # appendix headings are replaced by the page structure
            if key == "app:Игра размещения":
                a = p.index("Многоходовая динамика")
                chunks.append((key, p[:a])); chunks.append(("app:Динамика", p[a:])); continue
        else:
            key = re.search(r"\\label\{([^}]*)\}", p).group(1)
        chunks.append((key, p))
missing = [k for k, _ in chunks if k not in CHUNK_PAGE]
assert not missing, missing
print("chunks", len(chunks), "->", {pg: sum(CHUNK_PAGE[k] == pg for k, _ in chunks) for pg in PAGES})

# ---------------------------------------------------------------- stable anchors
PAGE_OF = {}      # label -> page
for k, t in chunks:
    for lab in re.findall(r"\\label\{([^}]*)\}", t):
        PAGE_OF[lab] = CHUNK_PAGE[k]
ANCHOR = {}
NUM = {}      # online-only figure -> number A5.k
for lab, pg in PAGE_OF.items():
    kind, *rest = lab.split(":")
    short = rest[-1]
    a = f"{pg}-{short}"
    if kind == "tab" and f"fig:{':'.join(rest)}" in PAGE_OF:
        a += "-tab"
    if kind in ("eq", "sec"):
        a = f"{pg}-{kind}-{short}"
    ANCHOR[lab] = a.lower()
dup = [a for a in set(ANCHOR.values()) if list(ANCHOR.values()).count(a) > 1]
print("duplicate anchors", dup, [l for l in ANCHOR if ANCHOR[l] in dup])
assert len(set(ANCHOR.values())) == len(ANCHOR), "anchor collision"


def ref(lab, paren=False):
    num = LAB[lab][0] if lab in LAB else "?"
    txt = f"({num})" if paren else num
    if lab in PAGE_OF:
        return f"@@A{PAGE_OF[lab]}.html#{ANCHOR[lab]}@@{txt}@@E"
    return txt                                   # intro / conclusion: not on the site


# ---------------------------------------------------------------- LaTeX -> pandoc-friendly LaTeX
def tabularx(t):
    out, k = [], 0
    while True:
        i = t.find("\\begin{tabularx}", k)
        if i < 0:
            out.append(t[k:]); break
        j = braced(t, i + len("\\begin{tabularx}"))       # width
        j2 = braced(t, j)                                   # column spec
        e = t.index("\\end{tabularx}", j2)
        body = t[j2:e]
        n = max(r.count("&") for r in body.split("\\\\")) + 1
        out.append(t[k:i] + "\\begin{tabular}{" + "l" * n + "}" + body + "\\end{tabular}")
        k = e + len("\\end{tabularx}")
    return "".join(out)


EQN = [0]                     # running equation counter of the PDF (chunks are numbered in draft order below)


def equations(t):
    """equation -> equation* with \\tag{N} = number of the PDF, plus an anchor token when it has \\label{eq:x}"""
    def f(m):
        body = m.group(1)
        lab = re.search(r"\\label\{([^}]*)\}", body)
        if not lab:
            EQN[0] += 1
            return "\\begin{equation*}" + body + f"\\tag{{{EQN[0]}}}\\end{{equation*}}"
        lab = lab.group(1)
        EQN[0] = int(LAB[lab][0])
        body = body.replace("\\label{" + lab + "}", f"\\tag{{{EQN[0]}}}")
        return "@@EQ" + lab + "@@\n\\begin{equation*}" + body + "\\end{equation*}"
    return re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", f, t, flags=re.S)


chunks = [(k, equations(t)) for k, t in chunks]           # draft order = order of the PDF counter
print("equations numbered", EQN[0])


def prep(t):
    t = drop_cmd(drop_cmd(t, "\\note"), "\\todo")
    t = re.sub(r"\\figplan\{([^}]*)\}\{[^}]*\}", lambda m: "\\includegraphics{figures/" + m.group(1) + "}", t)
    t = re.sub(r"\\includegraphics(\[[^]]*\])?\{\.\./figures/([^}]*)\}",
               lambda m: "\\includegraphics{figures/" + m.group(2) + "}", t)
    t = re.sub(r"\\citepp\{([^}]*)\}\{([^}]*)\}", lambda m: "\\citep{" + m.group(1) + "," + m.group(2) + "}", t)
    t = t.replace("sidewaystable", "table")
    t = tabularx(t)
    t = map_cmd(t, "\\source", lambda a: "\n\n\\emph{Источник: " + a + "}\n\n")
    t = t.replace("\\cmark", "✓").replace("\\xmark", "✗").replace("\\Nmark", "№ ")
    t = t.replace("\\argmin", "\\operatorname*{arg\\,min}")
    t = re.sub(r"\\par\\vspace\{[^}]*\}\\raggedright\\footnotesize", "\n\n", t)
    for c in ["\\centering", "\\raggedright", "\\raggedleft", "\\small", "\\footnotesize", "\\addlinespace"]:
        t = re.sub(re.escape(c) + r"(?![a-zA-Z])", "", t)
    t = re.sub(r"\\renewcommand\{\\arraystretch\}\{[^}]*\}", "", t)
    t = re.sub(r"\\setlength\{\\tabcolsep\}\{[^}]*\}", "", t)
    t = re.sub(r"\\vspace\{[^}]*\}", "", t)
    t = re.sub(r"\\cmidrule(\([^)]*\))?\{[^}]*\}", "", t)
    t = t.replace("\"'", "“").replace("''", "”")          # babel-russian quotes "'...'' as in the PDF
    t = re.sub(r"\\eqref\{([^}]*)\}", lambda m: ref(m.group(1), True), t)
    t = re.sub(r"\\ref\{([^}]*)\}", lambda m: ref(m.group(1)), t)
    t = re.sub(r"\\subsection\{([^}]*)\}\s*\\label\{([^}]*)\}",
               lambda m: "\\subsection{" + LAB[m.group(2)][0] + " " + m.group(1) + "}\\label{" + m.group(2) + "}", t)
    return t


# ---------------------------------------------------------------- HTML post-processing
def post(h, pg):
    h = re.sub(r"@@A([^@]*)@@(.*?)@@E", lambda m: f'<a href="{m.group(1).replace(pg + ".html", "")}">{m.group(2)}</a>', h)

    def fig(m):
        lab = m.group(1)
        if lab not in ANCHOR:
            return m.group(0)
        return f'<figure id="{ANCHOR[lab]}"'
    h = re.sub(r'<figure id="([^"]*)"', fig, h)
    h = re.sub(r'<div id="(tab:[^"]*)"', lambda m: f'<div class="tbl" id="{ANCHOR.get(m.group(1), m.group(1))}"', h)
    h = re.sub(r'<h(\d) id="([^"]*)"', lambda m: f'<h{m.group(1)} id="{ANCHOR.get(m.group(2), m.group(2))}"', h)
    h = re.sub(r"@@EQ([^@]*)@@", lambda m: f'<span id="{ANCHOR.get(m.group(1), m.group(1))}"></span>', h)
    return h


def png_anchor(pid, f):
    return f"{pid}-" + os.path.splitext(os.path.basename(f))[0].split("_", 1)[1].replace("_", "-")


def number_captions(h, pid):
    """prefix captions with Рисунок / Таблица N (number of the PDF), online-only figures: Рисунок A5.k"""
    def unl(m):                        # figures of the draft without a label: anchor from the file name
        f = re.search(r'src="figures/([^"]*)"', m.group(0)).group(1)
        ANCHOR["png:" + f] = png_anchor(pid, f); PAGE_OF["png:" + f] = pid
        return m.group(0).replace("<figure", f'<figure id="{ANCHOR["png:" + f]}"', 1)
    h = re.sub(r'<figure data-latex-placement="H">\s*<img[^>]*>', unl, h)
    inv = {a: l for l, a in ANCHOR.items()}
    k = [0]

    def f(m):
        lab = inv.get(m.group(2))
        if lab and lab in LAB:
            w = "Рисунок" if lab.startswith("fig") else "Таблица"
            num = f"{w} {LAB[lab][0]}."
        elif lab and lab.startswith("png:"):
            k[0] += 1
            num = f"Рисунок {pid.upper()}.{k[0]}."
            NUM[lab] = f"{pid.upper()}.{k[0]}"
        else:
            return m.group(0)
        return m.group(0)[:-len(m.group(3))] + m.group(3) + f"<b>{num}</b> "
    h = re.sub(r'(<figure id="([^"]*)"(?:(?!<figure).)*?(<figcaption>))', f, h, flags=re.S)
    h = re.sub(r'(<div class="tbl" id="([^"]*)"(?:(?!<div class="tbl").)*?(<caption>))', f, h, flags=re.S)
    h = h.replace('<h1 class="unnumbered" id="bibliography">', '<h2 class="unnumbered" id="bibliography">')
    return h.replace("Литература</h1>", "Литература</h2>")


CSS = """:root{--bg:#fff;--fg:#1d1d1f;--mut:#6b6b70;--line:#e2e2e6;--acc:#1f5fbf;--soft:#f5f6f8}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--fg:#e8e8ea;--mut:#a0a0a8;--line:#2c2c31;--acc:#7fb0ff;--soft:#1d1d21}
 img{background:#fff}}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:17px/1.6 "PT Serif",Georgia,"Times New Roman",serif;font-variant-numeric:lining-nums}
header{border-bottom:1px solid var(--line);background:var(--soft);font:14px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header .in{max-width:960px;margin:0 auto;padding:10px 16px;display:flex;flex-wrap:wrap;gap:6px 14px;align-items:baseline}
header a{color:var(--acc);text-decoration:none}header a.cur{color:var(--fg);font-weight:600}
header .home{font-weight:600;color:var(--fg);margin-right:8px}
main{max-width:960px;margin:0 auto;padding:8px 16px 64px}
h1{font:600 28px/1.25 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;margin:28px 0 6px}
h2{font:600 21px/1.3 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;margin:36px 0 8px;padding-top:8px;border-top:1px solid var(--line)}
h3,h4,h5{font:600 17px/1.35 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;margin:22px 0 6px}
a{color:var(--acc)}p{margin:0 0 12px}.lead{color:var(--mut);font-size:15px}
figure{margin:26px 0;padding:0}figure img,figure video{max-width:100%;height:auto;display:block;margin:0 auto}
figcaption,caption{font:14px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--fg);text-align:left;margin:8px 0}
.tbl,table{max-width:100%}.tbl{overflow-x:auto;margin:22px 0;font:13.5px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
table{border-collapse:collapse;margin:8px 0}caption{caption-side:top}
td,th{border-bottom:1px solid var(--line);padding:4px 8px;vertical-align:top;text-align:left}
thead th,thead td{border-bottom:2px solid var(--fg)}
.footnotes{font-size:14px;color:var(--mut)}.toc li{margin:4px 0}
.card{border:1px solid var(--line);border-radius:8px;padding:12px 16px;margin:10px 0;background:var(--soft)}
.card b a{text-decoration:none}code{font-size:14px}
@media (max-width:600px){body{font-size:16px}h1{font-size:23px}}
"""
MATHJAX = ('<script>window.MathJax={tex:{inlineMath:[["\\\\(","\\\\)"]]}};</script>\n'
           '<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script>')


def nav(cur):
    items = [f'<a class="home" href="index.html">Онлайн-приложение</a>']
    for p, (t, _) in PAGES.items():
        items.append(f'<a{" class=cur" if p == cur else ""} href="{p}.html" title="{html.escape(t)}">{p.upper()}</a>')
    return '<header><div class="in">' + " ".join(items) + "</div></header>"


def page(pid, title, body, extra_head=""):
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><link rel="stylesheet" href="style.css">{extra_head}
{MATHJAX}</head><body>{nav(pid)}<main>{body}</main></body></html>
"""


# REP4 (06.12, teammate: literature in APA as in the paper): citeproc with the official APA 7 CSL
# (site_build/apa.csl = github.com/citation-style-language/styles apa.csl), English titles in sentence case
# (as biblatex-apa does in the paper; braced words such as {Canada} keep their case) -> _work/draft/ref_apa.bib
CSL = "online_appendix/site_build/apa.csl"


def sentence_case(title):
    out, depth, first, after_colon = [], 0, True, False
    for tok in re.findall(r"\{|\}|[^\s{}]+|\s+", title):
        if tok == "{":
            depth += 1
        elif tok == "}":
            depth -= 1
        elif depth == 0 and not tok.isspace():
            if not (first or after_colon):
                tok = tok.lower()
            else:                                         # "Markov-Perfect" -> "Markov-perfect"
                tok = tok.split("-")[0] + "".join("-" + x.lower() for x in tok.split("-")[1:])
            after_colon = tok.endswith(":")
            first = False
        elif depth > 0 and not tok.isspace():
            after_colon, first = tok.endswith(":"), False
        out.append(tok)
    return "".join(out)


bib = open(f"{WORK}/ref.bib", encoding="utf-8").read()
bib = re.sub(r"(?m)^(\s*title\s*=\s*\{)(.*)(\},?\s*)$",
             lambda m: m.group(1) + (m.group(2) if re.search("[А-Яа-я]", m.group(2)) else sentence_case(m.group(2)))
             + m.group(3), bib)
open(f"{WORK}/ref_apa.bib", "w", encoding="utf-8").write(bib)


def pandoc(tex):
    h = pypandoc.convert_text(tex, "html5", format="latex", extra_args=[
        "--mathjax", "--citeproc", f"--bibliography={WORK}/ref_apa.bib", f"--csl={CSL}", "--wrap=none",
        "-M", "lang=ru-RU", "-M", "link-citations=true", "-M", "reference-section-title=Литература"])
    # APA: "&" inside parentheses and in the list, "and" (here "и") in narrative citations: Bresnahan и Reiss (1991)
    return re.sub(r'(<span class="citation"[^>]*>)(?!\()(.*?)(</span>)',
                  lambda m: m.group(1) + m.group(2).replace(" &amp; ", " и ") + m.group(3), h)




# ---------------------------------------------------------------- build
REPO = SITE.replace("https://", "").replace(".github.io/", "/").rstrip("/")        # OWNER/ttk-grocery
REPO_URL = f"https://github.com/{REPO}"
# R7b (owner 03.12): the 'main text wins' disclaimer removed, the long version now has the new concentration
os.makedirs(DOCS, exist_ok=True)
os.makedirs(f"{DOCS}/video", exist_ok=True)
shutil.copy(f"{FIG}/video/{VIDEO}", f"{DOCS}/video/{VIDEO}")
open(f"{DOCS}/style.css", "w", encoding="utf-8").write(CSS)
open(f"{DOCS}/.nojekyll", "w").close()
FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" '
         'crossorigin><link href="https://fonts.googleapis.com/css2?family=PT+Serif:ital,wght@0,400;0,700;1,400&display=swap" '
         'rel="stylesheet">')

pdf_pages = {}
for k, t in chunks:
    pg = CHUNK_PAGE[k]
    for lab in re.findall(r"\\label\{([^}]*)\}", t):
        if lab in LAB:
            pdf_pages.setdefault(pg, []).append(LAB[lab][1])

used_png = set()
for pid, (title, desc) in PAGES.items():
    if pid in ("a8", "a9"):
        continue
    tex = "\n\n".join(prep(t) for k, t in chunks if CHUNK_PAGE[k] == pid)
    for f, p, cap in EXTRA:
        if p == pid:
            ANCHOR["png:" + f] = png_anchor(pid, f); PAGE_OF["png:" + f] = pid
            tex += f"\n\n\\begin{{figure}}\n\\includegraphics{{figures/{f}}}\n\\caption{{{cap}}}\\label{{png:{f}}}\n\\end{{figure}}\n"
    if pid == "a7":
        tex = "@@VIDEO@@\n\n" + tex
    h = number_captions(post(pandoc(tex), pid), pid)
    h = h.replace("<p>@@VIDEO@@</p>", f"""<figure id="a7-video"><video controls preload="metadata" src="video/{VIDEO}"></video>
<figcaption><b>Видео.</b> Один прогон динамики входа и выхода: сегмент M (четыре холдинга), старт с сегодняшней карты
(154 магазина, серые кольца), модель M3, прочие издержки m = 0.75 аренды (точка сетки рядом с m* = 0.81 сегмента M),
2000 раундов: первые 250 -- по одному раунду на кадр, дальше по четыре. Сети по очереди открывают и закрывают магазины.
Число магазинов остается около сегодняшнего (в конце 156), на своих местах остаются 87 из 154, но мелкий формат
("Магнолия") вытесняет крупные ("Перекресток", Eurospar). 1 мин.</figcaption></figure>""")
    # OLD (REP3, 05.12): "m = 1.5 аренды, 2000 раундов (один кадр -- один раунд)" -- video redone by model/21_timelapse.py
    ANCHOR["video"] = "a7-video"; PAGE_OF["video"] = "a7"
    used_png |= set(re.findall(r'src="figures/([^"]*)"', h))
    pp = sorted(pdf_pages.get(pid, []))
    head = f"<h1>{pid.upper()}. {html.escape(title)}</h1>\n"
    if pp:
        head += (f'<p class="lead">Текст длинной версии работы, номера разделов, рисунков и таблиц -- по ней. '
                 f"Рисунки с номером {pid.upper()}.k есть только здесь.</p>\n")
    open(f"{DOCS}/{pid}.html", "w", encoding="utf-8").write(page(pid, f"{pid.upper()}. {title}", head + h, FONTS))
    left = re.findall(r"@@|\\(?:ref|cite|note|todo|input|source)\{", h)
    print(f"{pid}: {len(h) // 1000} KB html, figures {h.count('<figure')}, tables {h.count('<table')}, leftovers {left[:5]}")

# A9: README of the repository + the reproducibility paragraph of the draft
readme = open("online_appendix/README.md", encoding="utf-8").read()
readme = re.sub(r"\]\((?!http)([^)]*)\)", lambda m: f"]({REPO_URL}/blob/main/{m.group(1)})", readme)
readme = readme.split("\n", 1)[1]                                                      # drop the H1 of the README
h9 = pypandoc.convert_text(readme, "html5", format="gfm", extra_args=["--wrap=none"])
h9 = h9.replace("<h2", "<h2").replace('id="', 'id="a9-')
tex9 = "\n\n".join(prep(t) for k, t in chunks if CHUNK_PAGE[k] == "a9")
h9 += "<h2 id=\"a9-reproduce\">Воспроизводимость (из длинной версии)</h2>\n" + post(pandoc(tex9), "a9")
h9 = (f"<h1>A9. Код и воспроизводимость</h1>\n<p class=\"lead\">Репозиторий: <a href=\"{REPO_URL}\">{REPO_URL}</a>. "
      f"Ниже -- его README.</p>\n" + h9)
open(f"{DOCS}/a9.html", "w", encoding="utf-8").write(page("a9", "A9. Код и воспроизводимость", h9, FONTS))
ANCHOR["a9-reproduce"] = "a9-reproduce"; PAGE_OF["a9-reproduce"] = "a9"

# index
cards = "\n".join(f'<div class="card"><b><a href="{p}.html">{p.upper()}. {html.escape(t)}</a></b><br>{d}</div>'
                  for p, (t, d) in PAGES.items())
idx = f"""<h1>Пространственная конкуренция продуктовых сетей внутри ТТК</h1>
<p class="lead">Онлайн-приложение к командному проекту по курсу “Микроэкономика-2” (РЭШ, 2026), команда “Товароведы”.</p>
<p>Здесь то, что не вошло в основной текст: подробное описание данных, модели и расчетов, все рисунки и таблицы,
интерактивная карта, видео динамики, код и данные. Разделы A1-A7 -- текст длинной версии работы по частям.</p>
{cards}
<p>Код и производные данные: <a href="{REPO_URL}">{REPO_URL}</a>.</p>"""
open(f"{DOCS}/index.html", "w", encoding="utf-8").write(page("index", "Онлайн-приложение: конкуренция сетей в ТТК", idx, FONTS))

# figures: only the used ones, downscaled for the web (PDF keeps the full resolution)
from PIL import Image
if os.path.exists(f"{DOCS}/figures"):
    shutil.rmtree(f"{DOCS}/figures")
n0 = n1 = 0
for f in sorted(used_png):
    os.makedirs(os.path.dirname(f"{DOCS}/figures/{f}"), exist_ok=True)
    im = Image.open(f"{FIG}/{f}").convert("RGB")
    n0 += os.path.getsize(f"{FIG}/{f}")
    if im.width > 1600:
        im = im.resize((1600, round(im.height * 1600 / im.width)), Image.LANCZOS)
    im.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(f"{DOCS}/figures/{f}", optimize=True)
    if os.path.getsize(f"{DOCS}/figures/{f}") > os.path.getsize(f"{FIG}/{f}"):
        shutil.copy(f"{FIG}/{f}", f"{DOCS}/figures/{f}")
    n1 += os.path.getsize(f"{DOCS}/figures/{f}")
print(f"figures: {len(used_png)} used, {n0 / 1e6:.1f} -> {n1 / 1e6:.1f} MB")

# anchor list for the main text (R7 / R8 / P9)
A8 = [("a8.html", "карта, по умолчанию -- магазины трех сегментов"), ("a8.html#demand", "спрос по зданиям"),
      ("a8.html#districts", "районы, доля дорогого жилья"), ("a8.html#time-L", "время пешком до магазина L (также #time-M, #time-H)"),
      ("a8.html#gain", "выигрыш открытия по холдингам, M3 (холдинг выбирается в легенде)"),
      ("a8.html#eq", "равновесие игры размещения, M3"), ("a8.html#cian", "проверка ЦИАН: лучшая точка и лучшее помещение"),
      ("a8.html#dyn-L", "один прогон динамики, L (также #dyn-M, #dyn-H)")]
rows = []
for lab, a in sorted(ANCHOR.items(), key=lambda x: (PAGE_OF[x[0]], x[1])):
    if lab.startswith("eq:"):
        continue
    pg = PAGE_OF[lab]
    num = LAB[lab][0] if lab in LAB else NUM.get(lab, "")
    kind = {"sec": "раздел", "fig": "рисунок", "tab": "таблица", "png": "рисунок, номер сайта"}.get(lab.split(":")[0],
                                                                                                      "видео" if lab == "video" else "")
    rows.append(f"| `{pg}.html#{a}` | {kind} {num} | `{lab}` |")
md = f"""# Online appendix anchors (R6, built by online_appendix/site_build/02_site.py)

Site root: `{SITE}`. Repository: `{REPO_URL}`.
Pages: index.html, {", ".join(f"{p}.html ({t})" for p, (t, _) in PAGES.items())}.
Numbers = numbers of the long draft (work build _work/draft/main.aux, not published since REP 03.12); figures without a PDF number get a site number A3.1, A3.2 ... (A1.1-A1.2 are in the PDF appendix unnumbered, the rest only online)
LaTeX in the main text: `\\href{{{SITE}a5.html\\#a5-feasible}}{{онлайн-приложение, рисунок A5.2}}` (escape # as \\#).
Anchors are stable as long as draft labels and the EXTRA list in 02_site.py do not change.

## Interactive map A8 (layer opened by the address)
| URL | What |
|---|---|
""" + "\n".join(f"| `{u}` | {w} |" for u, w in A8) + """

## Sections, figures, tables (page#anchor | object, number in the long PDF | draft label)
| Anchor | Object | Label |
|---|---|---|
""" + "\n".join(rows) + "\n"
open(ANCH, "w", encoding="utf-8").write(md)
print("anchors", len(rows), "->", ANCH)
