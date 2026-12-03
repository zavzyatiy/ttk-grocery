### .venv\Scripts\python.exe model\24_rec_b10.py
# REC B10 (2026-12-03): narrow outside share = markets & fairs (upper bound, share of Moscow food turnover 2024, as in
# 04_params.py) + e-grocery share of Russian food turnover (INFOLine via retail.ru, 2026-03: 2025 5.5 %, +0.6 pp
# -> 2024 4.9 %). 04_params.py used 4.8 % (INFOLine 9M2024) -> params.csv narrow 0.129. Not used by the base model
# (M2 'external' uses the broad 0.508); only the text "вилка от 13 %" depends on it.
# Out: model/data/rec_b10_log.txt
OUT = "model/data/"
TURN_2024 = 7_506_355e6        # 04_params.py: Region_Pokaz tab 16.1, Moscow retail turnover, rub/yr
SH_TURN_FOOD_2024 = 0.494      # tab 16.9
MARKETS_2024 = 299_894e6       # tab 16.7
ONLINE = {"9M2024 (04_params.py)": 0.048, "2024 (INFOLine 2026, 5.5 - 0.6)": 0.049, "2025 (INFOLine 2026)": 0.055}
ONLINE_URL = "https://www.retail.ru/news/infoline-onlayn-prodazhi-produktov-pitaniya-zamedlilis-do-27-4-marta-2026-275194/"
log = open(OUT + "rec_b10_log.txt", "w", encoding="utf-8")
mk = MARKETS_2024 / (TURN_2024 * SH_TURN_FOOD_2024)
log.write(f"markets & fairs, upper bound share of Moscow food turnover 2024: {mk:.4f}\n")
for k, v in ONLINE.items():
    log.write(f"narrow outside share with online {k} {v:.3f}: {mk + v:.4f} ({(mk + v)*100:.1f} %)\n")
log.write(f"online source: {ONLINE_URL}\n")
log.close()
