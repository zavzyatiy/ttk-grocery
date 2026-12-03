### .venv\Scripts\python.exe online_appendix\site_build\01_long_pdf.py
# Work build of the long draft for the site: rebuilds the frozen long draft (paper/draft) in a work copy with the
# draft-only marks switched off (\note, \todo, the "Черновик" box) and current numbers patched in (R7b, REP).
# paper/draft itself is never touched. Owner 03.12 (REP): the PDF is NOT published, it stays in _work (git-ignored);
# the build is needed only for the section / figure / table numbers (main.aux) and the patched sections of 02_site.py.
# In : paper/draft/{main.tex,TitulBak.tex,mmcs_article1.cls,aea.bst,ref.bib,sections/}, paper/figures, paper/tables
# Out: online_appendix/site_build/_work/draft/{main.pdf, main.aux, sections/} (inputs of 02_site.py)
import os, re, glob, shutil, subprocess

SRC = "paper"
WORK = "online_appendix/site_build/_work"
OUT = f"{WORK}/draft/main.pdf"                       # not copied to docs/ (owner 03.12: no paper text as PDF)

if os.path.exists(WORK):
    shutil.rmtree(WORK)
os.makedirs(WORK + "/draft")
for f in ["main.tex", "TitulBak.tex", "mmcs_article1.cls", "aea.bst", "ref.bib"]:
    shutil.copy(f"{SRC}/draft/{f}", f"{WORK}/draft/{f}")
shutil.copytree(f"{SRC}/draft/sections", f"{WORK}/draft/sections")
# REP3 03.12: the rebuilt tables (m_params) cite bohannon_2011, which the frozen ref.bib lacks -> work copy takes paper/final/ref.bib
# (superset: the 19 keys of the frozen draft + 4 added in R7)
shutil.copy(f"{SRC}/final/ref.bib", f"{WORK}/draft/ref.bib")
shutil.copytree(f"{SRC}/figures", f"{WORK}/figures", ignore=shutil.ignore_patterns("video"))
shutil.copytree(f"{SRC}/tables", f"{WORK}/tables")
# owner 02.12: Фасоль out of all tables; a2_services.tex still has its row -> dropped in the work copy only
p = f"{WORK}/tables/appendix/a2_services.tex"
t = open(p, encoding="utf-8").read()
t2 = "".join(l for l in t.splitlines(keepends=True) if not l.startswith("Фасоль &"))
print("a2_services: Фасоль rows dropped", t.count("\n") - t2.count("\n"))
open(p, "w", encoding="utf-8").write(t2)

# owner 03.12 (R7b): concentration only on k-corrected revenue, stated once (as in p30 2.1, numbers = tab_conc / f02);
# the frozen draft still has the old 7-group numbers (Фасоль, no k) -> replaced in the work copy only.
# 02_site.py reads the sections from this work copy.
p = f"{WORK}/draft/sections/02_stage2.tex"
t = open(p, encoding="utf-8").read()
CONC = [
    (r"(\\ref\{tab:s1:players\})\)\. ",
     r"\1) и на московский коэффициент формата $k$ (раздел \\ref{sec:m:calib}). Во всех расчетах мы используем "
     r"выручку с этой поправкой, поэтому и концентрацию считаем по ней. "),
    (r"Три крупнейшие группы контролируют 79\\% выручки и\s+77\\% магазинов, индекс HHI равен 0\.245 по выручке и "
     r"0\.221 по числу магазинов, то есть рынок концентрирован так\s+же, как рынок из четырех-пяти равных групп, хотя "
     r"групп семь \(при равных долях было бы 0\.143\)\.",
     # OLD (REP3, 03.12): 83.0\% выручки, HHI 0.261 по выручке, из 3.8 равных групп (before REC2; now = p30 tab:conc)
     r"Три крупнейшие группы получают 83.8\\% выручки и держат 78.4\\% магазинов, индекс HHI равен 0.254 по выручке "
     r"и 0.229 по числу магазинов, то есть рынок концентрирован так же, как рынок из 3.9 равных групп, хотя групп "
     r"шесть (при равных долях было бы 0.167)."),
    (r"По выручке с большим отрывом лидирует группа \"'Магнит''\s+\(36\.5\\%\), у которой много дорогих магазинов "
     r"\"'Азбуки''\. По числу магазинов три крупнейшие группы почти равны:\s+\"'Магнит'' -- 142 магазина \(25\.9\\%\), "
     r"X5 -- 141 \(25\.7\\%\), \"'ВкусВилл'' -- 139 \(25\.4\\%\)\.",
     # OLD (REP3, 03.12): X5 (34.0\%), Магнит (32.9\%), Сладкая жизнь (16.1\%)
     r"По выручке лидирует X5 (32.3\\%), следом \"'Магнит'' (31.3\\%) и \"'Сладкая жизнь'' (20.2\\%). По числу "
     r"магазинов три крупнейшие группы почти равны: \"'Магнит'' -- 142 магазина (26.4\\%), X5 -- 141 (26.2\\%), "
     r"\"'ВкусВилл'' -- 139 (25.8\\%)."),
    (r"(чем магазин у дома\.)",
     r"\1 Лидер по выручке зависит от коэффициента $k$: на нижней границе его диапазона лидирует \"'Магнит'' "
     # OLD (REP3, 03.12): (33.8\% против 31.6\%), на верхней -- X5 (39.8\%), HHI 0.255-0.283
     r"(33.1\\% против 31.0\\%), на верхней -- X5 (37.5\\%), а HHI остается в пределах 0.252-0.271."),
    (r"В L доли почти равны \(HHI 0\.51\s+при минимуме 0\.5\), в H по выручке заметно доминирует \"'Азбука'' \(0\.66\)\. "
     r"Среди супермаркетов четыре владельца, но HHI\s+0\.32-0\.36",
     r"В L у X5 62.0\\% выручки (HHI 0.53 при минимуме 0.5), в H по выручке заметно доминирует \"'Азбука'' "
     # OLD (REP3, 03.12): "HHI 0.33-0.36" for supermarkets
     r"(77.9\\%, HHI 0.66). Среди супермаркетов четыре владельца, но HHI 0.345 по выручке и 0.356 по числу магазинов"),
    (r"Доля крупнейшей группы по выручке, 36\.5\\%, формально попадает во второй интервал, но эта оценка\s+завышена: "
     r"выручка Азбуки daily взята по Азбуке вкуса\.",
     # OLD (REP3, 03.12): X5 34.0\%, на верхней границе k 39.8\%
     r"Доля крупнейшей группы по выручке, X5, равна 32.3\\% и лежит ниже этого интервала, хотя на верхней границе "
     r"$k$ достигает 37.5\\%."),
]
for old, new in CONC:
    t, n = re.subn(old, new.replace(chr(92) + chr(34), chr(34)), t, count=1)     # r"..." escapes: drop the backslash before a quote
    assert n == 1, old[:60]
assert "36.5" not in t and "0.245" not in t
open(p, "w", encoding="utf-8").write(t)
print("02_stage2: concentration passage replaced,", len(CONC), "patches")

# REP 03.12: numbers changed by REC (paper/review/REC_results.md B3, B15, B14; owner answers Q1 03.12), work copy only.
# The old text stays in the work copy as a "% OLD (REP, 2026-12-03)" comment line (owner rollback rule).
def rep_patch(path, pattern, new, must=("",)):
    t = open(path, encoding="utf-8").read()
    m = re.search(pattern, t, flags=re.S)
    assert m and all(s in m.group(0) for s in must), (path, pattern[:50])
    old = " ".join(m.group(0).split())
    t = t[:m.start()] + new + "\n% OLD (REP, 2026-12-03): " + old + "\n" + t[m.end():]
    open(path, "w", encoding="utf-8").write(t)

S = f"{WORK}/draft/sections/"
# B3: cash opex without D&A (IFRS 16 puts most of the rent into D&A), m range 0.6-1.3; Q1: "сеть X5", M above the range.
# Wording = p30 4.6 as rewritten by the text owner 03.12 (paper/final/p30/sections/04_reco.tex, line after "% OLD (REC").
rep_patch(S + "04_reco.tex", r"Сравним с отчетностью: прочие операционные.*?однократной игре \(раздел \\ref\{sec:reco:quo\}\)\.",
          r"""Сравним с отчетностью: прочие операционные расходы на магазин без амортизации, в которую по МСФО 16 входит
основная часть аренды, в среднем по стране у X5 2.16~млн руб. в месяц, у "'Магнита'' 1.35~млн, у "'Ленты'' 2.23~млн
(МСФО за 2025 г., та же сводка smart-lab.ru). Аренда типового магазина внутри ТТК -- 2.31~млн у "'Пятерочки'' и
2.10~млн у "'Магнита''. Для магазина у дома это дает $m$ от 0.64 до 1.29, и мы принимаем за правдоподобный диапазон
0.6-1.3. Средняя зарплата в Москве в 2024 г. в 1.8 раза выше средней по России (162.6 против 89.1 тыс. руб. в
месяц)\footnote{Росстат, "'Регионы России. Социально-экономические показатели. 2025'', табл.~1.1.}, поэтому для
магазинов внутри кольца этот диапазон скорее нижняя оценка. Премиальные сети попадают в него ($m^* = 0.99$),
супермаркетам нужны издержки немного выше отчетных ($m^* = 1.50$), что объяснимо более высокими московскими
зарплатами, а сети X5 -- заметно ниже: в сегменте L $m^* = 0.17$ для X5 против 0.94-1.29 по ее отчетности, у
"'Магнита'' 0.78 -- в пределах его отчетных 0.64-0.89. При $m = 1$ в сегменте L держится 137 магазинов против
сегодняшних 182, из них 65 "'Пятерочек'' против 103. Иначе говоря, сеть X5 плотнее, чем оправдывают издержки, и это
тот же диагноз, к которому привели закрытия в однократной игре (раздел \ref{sec:reco:quo}).""",
          must=("2.7~млн", "0.8-1.5"))
# B15: fig:dyn and the chains figure redrawn by f06_p7d.py with the band 0.6-1.3, no light band "up to 3"
rep_patch(S + "04_reco.tex", r"Темная\s+серая\s+полоса -- \$m\$ по отчетности сетей \(0\.8-1\.5\), светлая -- до 3 с учетом"
          r"\s+московских\s+зарплат\.",
          "Серая полоса -- $m$ по отчетности сетей за 2025 г. (0.6-1.3): операционные расходы на магазин без амортизации,\n"
          "деленные на аренду типового магазина в ТТК.")
rep_patch(S + "99_appendix.tex", r"серая\s+полоса -- \$m\$ по отчетности сетей \(0\.8-1\.5\)\.",
          "серая полоса -- $m$ по отчетности сетей за 2025 г. (0.6-1.3).")
# B14: rent source named as in the final floats
n_ak = 0
for f in glob.glob(S + "*.tex") + glob.glob(f"{WORK}/tables/**/*.tex", recursive=True):
    t = open(f, encoding="utf-8").read()
    if "akgrnm.ru" in t:
        n_ak += t.count("akgrnm.ru")
        open(f, "w", encoding="utf-8").write(t.replace("akgrnm.ru", "АКГ \"'Реноме''"))
# Sources as in p30 (text owner 03.12): trips per month = T-Data payments, 18k = Т-Ж readers' survey 2025
rep_patch(S + "02_stage2.tex", r"по данным исследования Т-Банка о покупках продуктов\s+\(2023\)",
          "по данным о платежах клиентов Т-Банка (T-Data, 2023)")
rep_patch(S + "03_model.tex", r"опрос Т-Банка \(около 18 тыс\.\)",
          r"опрос читателей Т-Ж 2025 г. (почти 18 тыс.)\footnote{Источник: \url{https://t-j.ru/opros-pro-traty-na-producty-rez/}.}")
# Owner Q2 (REC, 03.12): no closure advice, closures only as a model diagnosis (wording of p30 4.4, 4.5, conclusion)
rep_patch(S + "04_reco.tex", r"куда расти и что сокращать\.", "куда расти и где сеть слишком плотная.")
rep_patch(S + "04_reco.tex", r"Общий вывод для X5: сеть\s+\"'Пятерочек'' внутри кольца по модели слишком плотная, и при "
          r"реалистичных издержках выгоднее сокращать дорогие точки с\s+перекрывающимися зонами, чем открывать новые\.",
          r"""Но эти равновесия неустойчивы к уровню выручки: коэффициент $k$ переносит выручку на средний московский, а не на
центральный уровень, и при верхней границе $k$ в сегменте L при марже 8\% чистого равновесия нет, а закрытие в
Пресненском остается равновесным только при марже 8\%. Поэтому из модели мы делаем диагноз, а не рекомендацию: сеть
"'Пятерочек'' внутри кольца по модели слишком плотная, но решение о конкретной точке требует ее фактической выручки,
и закрывать магазины мы не советуем.""")
rep_patch(S + "04_reco.tex", r"Конкурентное положение\s+X5 при этом определяется уже не открытием, а сокращением: закрытие "
          r"дорогого магазина в Беговом или Пресненском экономит\s+больше, чем теряется покупателей\.",
          "По модели закрытие дорогого магазина в Беговом или Пресненском экономит больше, чем теряется покупателей, но\n"
          "при верхней границе $k$ эти равновесия исчезают, поэтому эффект для X5 при реалистичной марже мы не оцениваем.")
rep_patch(S + "04_reco.tex", r"чем сейчас, и\s+сокращать дорогие точки с перекрывающимися зонами выгоднее, чем расширяться\.",
          "чем сейчас. Это\nдиагноз модели, а не рекомендация закрывать магазины.")
rep_patch(S + "05_conclusion.tex", r"При\s+реалистичной марже устойчивой расстановки нет, а самые плотные сети выгоднее сокращать, "
          r"чем расширять\. Для X5 это\s+означает открытие \"'Пятерочки'' в Красносельском районе при валовой марже и закрытие "
          r"дорогих магазинов в Беговом и\s+Пресненском районах при марже за вычетом персонала и прочих расходов\.",
          r"""При реалистичной марже устойчивой расстановки нет. Для X5 это означает открытие "'Пятерочки'' в Красносельском
районе при валовой марже. По модели часть магазинов X5 не окупается при пассивных соперниках (73-86 из 140), но
равновесные закрытия неустойчивы к уровню выручки в центре, поэтому закрывать магазины мы не советуем.""")
# ---- REP round 3 (03.12 night): numbers changed by REC2 / TXT / FACT / FIG2 (paper/review/FACT_decisions.md "Для REP")
# territory area: 83.3 was the area of the calculation grid, the TTK area is 83.4 (FACT A1)
for f in ["00_intro.tex", "01_stage1.tex"]:
    rep_patch(S + f, r"83\.3~км\$\^2\$", "83.4~км$^2$")
# FACT A12: revenue overstatement on the new place (REC2): 1.3 (Азбука вкуса) ... 10.9 (Магнолия), Eurospar 0.9
rep_patch(S + "04_reco.tex", r"По другим форматам завышение от 1\.3\s+раза у Eurospar и \"'Азбуки вкуса'' до 9\.8 раза у \"'Магнолии''\.",
          "По другим форматам завышение от 1.3 раза у \"'Азбуки вкуса'' до 10.9 раза у \"'Магнолии'', а у Eurospar завышения нет (0.9).")
rep_patch(S + "04_reco.tex", r"выигрыши в незанятых местах завышены в 1\.3-9\.8 раза\.", "выигрыши в незанятых местах завышены в 1.3-10.9 раза.")
# FACT A15, A16: CIAN premises share, dynamics wording
rep_patch(S + "04_reco.tex", r"составляет от 26 до 91\\% выигрыша", "составляет от 27 до 91\\% выигрыша")
rep_patch(S + "04_reco.tex", r"Число\s+магазинов колеблется в пределах двух, но в каждом раунде",
          "В половине прогонов число магазинов колеблется в пределах двух, обычно не больше чем на четыре, и в каждом раунде")
# FACT A7: район yield changes the shares by 0.12 (0.13 was the old base)
rep_patch(S + "03_model.tex", r"доли меняются в среднем на 0\.13\.", "доли меняются в среднем на 0.12.")
# FACT A4: 20 000 permutations (REC B11): VkusVill 583 vs 506
rep_patch(S + "03_model.tex", r"\(583 против 507~м,\s+\$p < 0\.001\$\)", "(583 против 506~м, $p < 0.001$)")
# FACT A13 / R4: basic VAT rate is 22 % from 01.01.2026 (Tax Code art. 164)
rep_patch(S + "03_model.tex", r"облагается\s+по 20\\%\.", "облагается\nпо 22\\% (основная ставка с 2026 г.).")
# TXT: price basket base = Пятерочка WITH discounts (1209 rub = 100); table s2_price is already rebuilt
rep_patch(S + "02_stage2.tex", r"по ценам без скидок \(1237 руб\. = 100\), так что цены со скидками и без них стоят на одной базе\.",
          "по ценам со скидками (1209 руб. = 100), так что цены со скидками и без них стоят на одной базе.")
rep_patch(S + "02_stage2.tex", r"\\caption\{Стоимость корзины по сетям, \"'Пятерочка'' без скидок = 100\}",
          "\\caption{Стоимость корзины по сетям, \"'Пятерочка'' со скидками = 100}")
rep_patch(S + "02_stage2.tex", r"относительно корзины \"'Пятерочки'' без скидок \(1237 руб\. = 100\)",
          "относительно корзины \"'Пятерочки'' со скидками (1209 руб. = 100)")
rep_patch(S + "02_stage2.tex", r"Внутри магазинов у\s+дома корзина со скидками стоит почти одинаково \(PI от 96\.9 до 98\.5, разброс 1\.6\\%\), "
          r"супермаркеты дороже на 3-10\\%\s+\(PI от 100\.5 до 107\.0, разброс внутри сегмента 6\.5\\%\), а премиальные сети -- на "
          r"35-74\\% \(131\.6 и 170\.1\)\.",
          "Внутри магазинов у дома корзина со скидками стоит почти одинаково (PI от 99.2 до 100.7, разброс 1.5\\%), "
          "супермаркеты дороже на 3-10\\% (PI от 102.9 до 109.5, разброс внутри сегмента 6.6\\%), а премиальные сети -- на "
          "35-74\\% (134.6 и 174.0).")
rep_patch(S + "02_stage2.tex", r"без скидок корзина Eurospar\s+стоит 115\.3, а со скидками -- 100\.5, то есть",
          "без скидок корзина Eurospar стоит 117.9, а со скидками -- 102.9, то есть")
rep_patch(S + "03_model.tex", r"Здесь база -- корзина \"'Пятерочки'' со скидками, а не без скидок, как в разделе\s+\\ref\{sec:s2:price\}\. "
          r"Смена базы умножает все \$\\bar P_c\$ на одно число 0\.977, и его поглощает калибровка уровня\s+"
          r"\(раздел \\ref\{sec:m:calib\}\), поэтому результаты от выбора базы не зависят\.",
          "База -- та же корзина \"'Пятерочки'' со скидками, что и в разделе \\ref{sec:s2:price}.")
# REC2 / FACT A14: closures (rent saved > margin lost), M3: 231 of 536 (was 233), 351 (355), 408 (412); 69 % stays in the chain
# for these stores (45 % over all 538); X5 85 of 140; with rival reply 225 (227)
rep_patch(S + "04_reco.tex", r"Таких магазинов в M3\s+233 из 536, при марже 12\\% -- 355, при 8\\% -- 412\. Причина в том, что при закрытии в среднем 53\\% покупателей магазина\s+остаются в своей сети, переходя в соседний свой магазин\. Больше всего таких магазинов у X5 \(86\)",
          "Таких магазинов в M3 231 из 536, при марже 12\\% -- 351, при 8\\% -- 408. Причина в том, что при закрытии в среднем 69\\% "
          "покупателей этих магазинов (в среднем по всем магазинам -- 45\\%) остаются в своей сети, переходя в соседний свой магазин. "
          "Больше всего таких магазинов у X5 (85 из 140)")
rep_patch(S + "04_reco.tex", r"\(227 магазинов из 536\)", "(225 магазинов из 536)")
# REC B11: spacing test with 20 000 permutations
rep_patch(S + "03_model.tex", r"при 2000\s+случайных перестановках меток типа", "при 20 000 случайных перестановках меток типа")
# MORNING 03.12 (owner, COH C1-6): the 20.8 m2 per worker derivation left p30 1.4 and lives in A1 (wording = old p30 text)
rep_patch(S + "01_stage1.tex", r"из расчета 20\.8~м\$\^2\$\s+на человека\.",
          r"""из расчета 20.8~м$^2$ общей площади на человека. Мы полагаем, что одно рабочее место занимает 12~м$^2$
полезной площади. Это больше нормативного минимума, 4~м$^2$ на работника управления\footnote{СП 44.13330.2011
"'Административные и бытовые здания'', п.~6.2. Источник: \url{https://meganorm.ru/Data2/1/4293811/4293811491.htm}.}, и
немного меньше 13.45~м$^2$ на сотрудника у компаний с самыми просторными офисами в Москве по исследованию CBRE и Pridex за
2015-2016 гг.\footnote{Источник: \url{https://realty.rbc.ru/news/57dfa0689a7947c48aae32e8}.}. Доля полезной площади в
общей равна 0.8, заполненность помещений 0.9, а присутствие работников на месте в будний день 0.8 (эти три числа -- наши
допущения), откуда и получаются 20.8~м$^2$ общей площади на работника: $12 / (0.8 \cdot 0.9 \cdot 0.8) = 20.8$.""")
left =[f for f in glob.glob(S + "*.tex") if re.search(r"^[^%\n]*(0\.8-1\.5|akgrnm|выгоднее сокращать|сокращать дорогие|"
                                                      r"опрос Т-Банка|исследования Т-Банка о покупках)",
                                                      open(f, encoding="utf-8").read(), re.M)]
assert not left, left
print("REP: 04_reco m paragraph + 2 captions, 2 sources, 5 closure passages patched, akgrnm.ru -> АКГ Реноме:", n_ak)

tex = open(f"{WORK}/draft/main.tex", encoding="utf-8").read()
n0 = len(tex)
tex = tex.replace(r"\newcommand{\note}[1]{{\color{notes_red}\textbf{[#1]}}}", r"\newcommand{\note}[1]{}")
tex = tex.replace(r"\newcommand{\todo}[1]{{\color{notes_blue}\textit{[TODO: #1]}}}", r"\newcommand{\todo}[1]{}")
i = tex.index("Черновик (P8")
a = tex.rindex(r"\begin{center}", 0, i)
b = tex.index(r"\end{center}", i) + len(r"\end{center}")
tex = tex[:a] + tex[b:]
assert r"\newcommand{\note}[1]{}" in tex and r"\newcommand{\todo}[1]{}" in tex and "Черновик (P8" not in tex
open(f"{WORK}/draft/main.tex", "w", encoding="utf-8").write(tex)
print(f"main.tex patched: {n0} -> {len(tex)} chars")

def run(cmd):
    r = subprocess.run(cmd, cwd=f"{WORK}/draft", capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(" ".join(cmd), "->", r.returncode)

PDF = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
run(PDF); run(["bibtex", "main"]); run(PDF); run(PDF)
log = open(f"{WORK}/draft/main.log", encoding="utf-8", errors="replace").read()
pages = re.findall(r"Output written on main.pdf \((\d+) pages", log)
print("pages", pages, "undefined refs", len(re.findall("undefined", log)), "->", OUT, os.path.getsize(OUT) // 1000, "KB")
