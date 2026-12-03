# P5b — Moscow coefficient and level corrections: sources (collected 2026-11-29)

Typed numbers: `inputs.csv` (key, region, year, value, source). Computation: `model/14_level_coef.py` -> `model/data/level_coef.csv`.
Russian sites fetched through an agent-launched Yandex Browser (`--no-proxy-server`, CDP; fetch() inside the page).

## Used
| # | Source | URL | What it measures | Number |
|---|---|---|---|---|
| 1 | X5 Retail Group AR2017, «Geography of operations», p.47 (`x5_ar2017_geography.pdf`) | https://ar2017.x5.ru/pdf/ar/en/strategic-report_strategy_geography-of-operations.pdf | stores by federal district, eop 2017, per format | Pyaterochka CFD 4 607 / VFD 3 038 / NWFD 1 333 / UFD 951 / SFD 841 / SibFD 277 / NCFD 178 (sum 11 225 = format total); Perekrestok 389/107/65/40/28/0/9 |
| 2 | X5 AR2017, Pyaterochka review (`x5_ar2017_pyaterochka.pdf`) | https://ar2017.x5.ru/pdf/ar/en/strategic-report_review-by-format_pyaterochka.pdf | net retail sales by FD, % (2016, 2017) | 2017: CFD 51.9, VFD 20.1, NWFD 14.7, UFD 6.8, SFD 4.9, NCFD 0.9, SibFD 0.7 |
| 3 | X5 AR2017, Perekrestok review (`x5_ar2017_perekrestok.pdf`) | https://ar2017.x5.ru/pdf/ar/en/strategic-report_review-by-format_perekrestok.pdf | same for Perekrestok | 2017: CFD 72.2, NWFD 10.5, VFD 9.9, SFD 3.5, UFD 3.2, NCFD 0.7 |
| 4 | Rosstat «Регионы России 2025», t.16.3 (turnover pc), t.16.9 (food share) | data/external/rosstat/Region_Pokaz_2025.rar (R_16.docx) | food retail turnover per capita = 16.3 x 16.9 | Moscow / RF: 2015 2.05, 2017 1.99 (interp.), 2020 1.92, 2024 1.55; Moscow 2024 280 664 ₽/yr pc |
| 5 | Yu. Semenov (Дикси) interview, retail.ru 2025 | https://www.retail.ru/interviews/yuriy-semenov-diksi-2025-god-stal-dlya-nas-rekordnym-po-mnogim-klyuchevym-pokazatelyam/ | store geography of Дикси (search snippet) | 80 % of stores in Moscow, MO, SPb, LO; 2 700 stores |
| 6 | X5 AR2018 Pyaterochka page | https://ar2018.x5.ru/en/strategic-report/review-format/pyaterochka | sales by FD 2018 (no store split on page) | CFD 49.7 % — check only |

Method and result (see 14_level_coef.py): s_f = sales share / store share; WLS ln s = a + b ln(y_f / y_RF):
Pyaterochka b 1.43 (se 0.44), Perekrestok b 1.50 (se 0.46). Moscow k (base: fitted b, 2024 ratio): Pyaterochka 1.67
(1.41-2.38), Perekrestok 1.53 (1.31-2.23). ASSUMPTIONS (no data): Magnit = Pyaterochka (high 3.19); Дикси, Супер Лента =
midpoint of 1 and X5 k; ВкусВилл, Азбука, Магнолия, Eurospar = 1 (chain average already Moscow-region).

## Searched, NOT found (record)
* Revenue / sales per m² / ticket for Moscow vs Russia from X5, Magnit, Lenta, Дикси (X5 Q4 2025 presentation and Magnit
  AR2025 «Обзор деятельности» PDFs: Cyrillic not extractable; Magnit AR2021 chapter: fetch failed). Magnit stores by FD — not found.
* INFOLine / RRG grocery space per 1000 residents, Moscow vs Russia, same year: only Moscow 2019 (RRG: hypermarkets 50 +
  other FMCG 99 m²/1000, retail.ru 27.08.2019) and Russia top-200 FMCG space 39.6 M m² 2024 (INFOLine) — not comparable.
* INFOLine (old, 2010s): chains in Moscow and SPb ~9.5 k$/m²/yr, lowest region < 5 k$ — max/min, not vs average.
* Moscow average grocery ticket vs Russia (СберИндекс, Ромир, T-Data): not found (only Russia 570 ₽ H1 2025, СберАналитика).
* Franchise sites (Pyaterochka): 0.5 vs 11 M₽/month — inconsistent, not used.
* Moscow e-grocery share: not found. Indirect: ~40 % of e-grocery clients in Moscow & MO (T-Bank Research 2023,
  https://www.tbank.ru/about/news/14062023-tinkoff-research-how-e-grocery-market-has-changed-over-the-past-three-years ,
  search snippet), Russia online share 5.3 % (INFOLine Q2 2025) / 5.6 % (Data Insight Q1 2025).
* Share of 20 % VAT goods in grocery chain revenue: not found -> /1.10 stays a lower bound.
* Worker weight kappa: no survey splitting grocery purchases home vs work; no card-data study of weekday grocery
  spending in Moscow business districts (Mastercard «Clicks and commutes» 2024 — timing only, US). Internal check instead:
  calib_kappa_profile.csv (fit improves slightly with kappa; 0.1 not supported).
