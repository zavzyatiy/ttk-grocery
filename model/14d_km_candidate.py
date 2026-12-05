### .venv\Scripts\python.exe model\14d_km_candidate.py
# KM: candidate Moscow k table (owner decision 04.12.2026, MODEL §7). Changed: Перекрёсток + Перекрёсток Select,
# Азбука вкуса (NOT daily), ВкусВилл, Eurospar. All other k stay as in level_coef.csv: their new data-based estimates
# (K1/K2) lie inside the old intervals, the note column says so. Input level_coef.csv is NOT modified; REC3 swaps files.
import pandas as pd

SRC = "model/data/level_coef.csv"
OUT = "model/data/level_coef_KM.csv"
K1 = "KM K1: X5 AR2024 sales % + stores by 8 FD, Rosstat food turnover pc 2024 (model/14b_km_x5_2024.py)"
K2 = "KM K2: store footprint Moscow/MO/SPb/LO/rest x Rosstat food turnover pc 2024, k = 1/sum w_r (y_r/y_Msk)^b (model/14c_km_footprint.py)"

NEW = {  # format: (value, low, high, source)
    "Перекрёсток": (1.42, 1.17, 1.73, f"{K1}; Perekrestok WLS b 1.02 (se .45); range b +-1 se"),
    "Перекрёсток Select": (1.42, 1.17, 1.73, "k as Перекрёсток (KM K1); revenue = Perekrestok density x k x 220 selling m2, area 1 550 -> 300 total (km_small_formats.csv, owner 04.12)"),
    "Eurospar": (1.38, 1.21, 1.38, "operator footprint ~50 of 135 own stores in Moscow (ES), rest Volga FD; Perekrestok 2024 "
                 "slope 1.02 (KM K1); range: rest = Нижегородская обл., w_M 56/135, b = 1 (model/14b_km_x5_2024.py)"),
    "ВкусВилл": (1.19, 1.11, 1.21, f"{K2}; vkusvill.ru shop list: Moscow 1098, MO 583, SPb 271, LO 41, rest 180-372; "
                 "convenience -> Pyaterochka slope 1.21; range over rest count, b, SPb turnover variant"),
    "Азбука вкуса": (1.09, 1.06, 1.12, f"{K2}; OSM shares corrected for OSM completeness, rest = reported 176 stores "
                     "(Magnit AR2025); supermarket -> Perekrestok slope 1.02; range over variants"),
}
KEPT = {  # format: note on the new estimate (value kept)
    "Пятёрочка": "KM K1 re-fit on 2024: 1.65 (1.33-1.90), inside the old interval -> value kept",
    "Магнит": "KM: Magnit AR2025 stores by FD vs Pyaterochka -> 1.68-1.69 (lower bound), ~ old value -> kept",
    "Дикси": "KM K2 OSM footprint (Moscow 21 %, MO 38 %, SPb+LO 21 %, rest 20 %): 1.28-1.33 (1.19-1.43) -> kept",
    "Супер Лента": "KM K2: OSM (98 objects by name, SPb-heavy) ~1.50 (1.29-1.67), too weak -> assumption kept",
    "Магнолия": "KM K2 OSM: 170 of 174 objects in Moscow -> 1.01-1.02 -> kept",
    "Азбука daily": "KM K2 OSM: all 56 objects in Moscow -> 1.00 -> kept; revenue = Азбука density x 200 m2 (km_small_formats.csv)",
    "Eurospar Express": "value unused after REC3: revenue = Spar density x 0.92 x k Eurospar 1.38 x 200 m2 (km_small_formats.csv, owner 04.12)",
}

L = pd.read_csv(SRC)
L["km_note"] = ""
for i, r in L[L.param == "k_moscow"].iterrows():
    if r.format in NEW:
        val, lo, hi, src = NEW[r.format]
        L.loc[i, ["value", "low", "high", "source"]] = [val, lo, hi, src]
        L.loc[i, "km_note"] = f"CHANGED (owner 04.12.2026): was {r.value} ({r.low}-{r.high})"
    else:
        L.loc[i, "km_note"] = KEPT.get(r.format, "kept")
L.to_csv(OUT, index=False)
print(L[L.param == "k_moscow"][["segment", "format", "value", "low", "high", "km_note"]].to_string(index=False))
