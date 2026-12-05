# KM — Moscow k for all chains: sources (task .claude/prompts/tasks/KM.md). Typed numbers: inputs_km.csv.

## K1 (2026-12-04): annual reports with a regional split
| File | URL (fetched 2026-12-04, direct, trust_env=False) | What is inside |
|---|---|---|
| magnit_ar2025.pdf | https://www.magnit.com/upload/iblock/a4f/620cn46rip8z4j48xpwoh7s3kedp5lau/MAGNIT_AR_2025.pdf | Text extractable. p.9 «География присутствия Группы «Магнит»»: STORES by FD per format (Магнит у дома, супермаркеты, дрогери, ДИКСИ CFD 2 110 / NWFD 558, Азбука вкуса CFD 165 / NWFD 11). NO revenue or area by region. Format pages: «плотность продаж» тыс. руб./кв. м в год = net retail revenue / avg selling area — Магнит у дома 324 (p.33), ДИКСИ 457 (p.35), Магнит Семейный 301; ДИКСИ 876 тыс. м2, Азбука вкуса 104 тыс. м2 / 176 stores (p.42, density not published). Magnit bought 81.55 % of ООО «Городской супермаркет» (Азбука вкуса) in May 2025 (p.42). |
| x5_ar2024_en.pdf | https://esg.x5.ru/media/files/x5-ar24-en.pdf | p.17 stores by format x 8 FD eop 2024; p.36 Pyaterochka and p.44 Perekrestok «Net retail sales by region, %» 2023 and 2024 (pie charts: numbers from labels, FD from colour legend, checked on a 200 dpi crop); retail space and net sales per format 2020-2024. |
| x5_facts_q4_2025.pdf | https://mediahub.x5.ru/back/api/content_media/file/Факты и цифры Х5 4 квартал 25 г.pdf | totals only (no region split). |

Searched, NOT found: X5 AR2025 (esg.x5.ru x5-ar25-en/ru.pdf -> 404; not in search); Lenta AR 2024/2025 with a regional
split (search: only totals 6 760 stores, 3 043 ths m2, revenue 1 103.7 bn 2025); ВкусВилл bond prospectus / regional
revenue (only RAS revenue 358.6 bn 2025, akm.ru; delivery ~50 % of turnover 2024, retail.ru). Moscow is NOT split out
in any report found (X5 and Magnit stop at federal district).

Computation: model/14b_km_x5_2024.py -> model/data/level_coef_KM_k1_log.txt (14_level_coef.py method on 2024 data).

## K2 (2026-12-04): footprints (where the chains' stores are)
* 2GIS key rejected ("Authorization error, incorrect key", 04.12) -> 2GIS not used. av.ru (Азбука), dixy.ru, magnolia,
  lenta.com: anti-bot / captcha / connection refused (also via Yandex Browser CDP for av.ru).
* ВкусВилл: own site, exact lists with coordinates. `vkusvill/vv_msk.html` (https://vkusvill.ru/shops/, "Москва и
  область", 1 681 points parsed of 1 683 data-id) + 32 city subdomains `vkusvill/vv_<sub>.html` (https://<sub>.vkusvill.ru/shops/,
  incl. spb 312). Split Moscow / MO and SPb / LO by OSM boundaries `moscow_boundary_osm.geojson` (relation 102269),
  `spb_boundary_osm.geojson` (337422) from nominatim.openstreetmap.org. Result: Moscow 1 098, MO 583, SPb 271, LO 41,
  other cities 180 seen; 14 subdomains blocked (403) + Астрахань, Нальчик without subdomain -> rest 180..372 (0-12 each).
* Other chains: OpenStreetMap shop counts by brand (name for Супер Лента), Overpass mirror maps.mail.ru, 04.12.2026,
  areas Moscow / MO (51490) / SPb / LO (176095) / Russia (60189): `osm_brand_counts.json`. OSM is incomplete
  (ВкусВилл OSM/site: Moscow .68, MO .50, SPb .76, LO .93, rest .23-.48; Пятёрочка 15 529 of 25 533; Дикси 2 266 of 2 668),
  so only shares are used, raw and corrected by the ВкусВилл completeness.
Computation: model/14c_km_footprint.py -> model/data/level_coef_KM_k2.csv + level_coef_KM_k2_log.txt.

## K3 (2026-12-04): SKIPPED by owner (time). Downloaded only: k3/torgov_2025.pdf (Rosstat «Торговля в России 2025»,
Web Archive 20260520160905 of https://rosstat.gov.ru/storage/mediabank/Torgov_2025.pdf; direct download fails on the
Russian root certificate). Table 4.5 p.86 «Обеспеченность населения торговой площадью на 1000 человек» -- unused.

## K4 (2026-12-04): selling areas of small formats (pages saved in k4/, fetched direct from retail.ru)
| format | quote | file |
|---|---|---|
| Перекрёсток Select | "Магазин «Select Перекрёсток» занимает до 400 квадратных метров — в 3 раза меньше обычных «Перекрёстков»" (source X5 Group, 04.08.2025) | select_first_moscow_retailru.html |
| Перекрёсток Select | "в разных локациях селекты могут занимать 300, 200 и даже 100–150 кв. м" | select_photoreport_retailru.html |
| Перекрёсток Select | "Площадь магазина составляет 170 кв. м" | select_card_retailru.html |
| Азбука daily | "Торговая площадь круглосуточного минимаркета — 201 кв. м" (ЖК Павелецкая Сити) | daily_paveletskaya_retailru.html |
| Азбука daily | "Торговая площадь минимаркета составляет 103 кв. м" (Москва) | daily_new_moscow_retailru.html |
| Азбука daily | "Торговая площадь магазина составляет 240 кв. м" (Смоленская-Сенная пл., 08.09.2016) | daily_10th_retailru.html |
| Eurospar Express | SPAR International: SPAR Express 100-300 m2 sales area (already in model/01_stores.py) | -- |
Computation: model/14e_km_small_formats.py -> model/data/km_small_formats.csv.
