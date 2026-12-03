"""Дазиметрическая оценка жителей по зданиям.
Итог района (Росстат, численность постоянного населения на 1.01.2025 по муниципальным образованиям,
бюллетень «Сhisl_MO_01-01-2025.xlsx»; файл исчез с rosstat.gov.ru, взят из Wayback, снимок 2026-10-31)
распределяется по жилым зданиям пропорционально числу квартир:
    k_район = население района / квартир в районе;  жители здания = квартиры здания * k_район.
k неявно учитывает пустующие квартиры, размер домохозяйств и вторые квартиры.
Квартиры домов ГИС ЖКХ без пары в OSM (data/gisgkh_unmatched.parquet) входят в знаменатель k, чтобы не
завысить жителей остальных домов; сами эти дома пока без координат.
Вариант без «жилых только по тегу OSM» зданий (часто апартаменты без прописки) — колонка pop_est_strict.
Выход: data/buildings_pop.gpkg (жилые здания), data/district_calibration.csv."""
import geopandas as gpd
import numpy as np
import pandas as pd

from config import DATA

ROSSTAT = DATA / "raw" / "rosstat" / "Chisl_MO_01-01-2025.xlsx"
MOBILE_CENTER = 1.69 / 1.71        # Бабкин 2020, табл.: центр и субцентр Москвы, операторы / Росстат
MOBILE_SLEEPING = 9.51 / 10.52     # спальные районы Старой Москвы


def rosstat_moscow():
    df = pd.read_excel(ROSSTAT, sheet_name="Численность_по_МО", header=None, dtype={0: str})
    df = df[df[0].astype(str).str.match(r"^45\d{8}$") & df[1].astype(str).str.contains("муниципальный округ")]
    return pd.DataFrame({"oktmo": df[0].str[:8], "mo_name": df[1].str.replace("муниципальный округ ", "").str.strip(),
                         "pop_2025": pd.to_numeric(df[2], errors="coerce")})


def main():
    b = gpd.read_file(DATA / "buildings.gpkg", layer="buildings")
    h = pd.read_parquet(DATA / "houses_matched.parquet")
    un = pd.read_parquet(DATA / "gisgkh_unmatched.parquet")
    okt = (h.dropna(subset=["district_by_oktmo"]).drop_duplicates("oktmo")
             .set_index("district_by_oktmo")["oktmo"])                       # район OSM -> ОКТМО (1:1)
    rs = rosstat_moscow()

    r = b[b["is_res"]].copy()
    r["oktmo"] = r["district"].map(okt)
    flats = r.groupby("oktmo")["flats_est"].sum()
    flats_strict = r[r["res_source"] != "osm_tag"].groupby("oktmo")["flats_est"].sum()
    flats_un = un.groupby("oktmo")["n_Жилое"].sum()

    cal = rs.set_index("oktmo").join(pd.DataFrame({
        "district": pd.Series(okt.index, index=okt.values),
        "flats_buildings": flats, "flats_unmatched": flats_un, "flats_strict": flats_strict}), how="inner")
    cal["flats_unmatched"] = cal["flats_unmatched"].fillna(0)
    cal["k"] = cal["pop_2025"] / (cal["flats_buildings"] + cal["flats_unmatched"])
    cal["k_strict"] = cal["pop_2025"] / (cal["flats_strict"] + cal["flats_unmatched"])
    cal.to_csv(DATA / "district_calibration.csv", encoding="utf-8-sig")

    r["k"] = r["oktmo"].map(cal["k"])
    r["pop_est"] = (r["flats_est"] * r["k"]).round(1)
    r["pop_est_strict"] = np.where(r["res_source"] == "osm_tag", 0,
                                   r["flats_est"] * r["oktmo"].map(cal["k_strict"])).round(1)
    # Вариант с поправкой на фактическое ночное население (Бабкин Р.А., Вестник МГУ. Сер. 5. 2020. №4,
    # данные 4 операторов, будние ночи октября 2018 vs Росстат 1.01.2019): центр и субцентр 1,69/1,71 млн,
    # спальные районы Старой Москвы 9,51/10,52 млн. Центр+субцентр ~ наши районы, пересекающие ТТК.
    touches = r["district_touches_ttk"].astype(str).str.lower().isin(["true", "1"])
    r["mobile_factor"] = np.where(touches, MOBILE_CENTER, MOBILE_SLEEPING)
    r["pop_est_mobile"] = (r["pop_est"] * r["mobile_factor"]).round(1)
    for col in r.columns:
        if r[col].dtype == object and col != "geometry":
            r[col] = r[col].astype("string")
    r.to_file(DATA / "buildings_pop.gpkg", layer="buildings_pop")

    names_ok = (cal["district"].str.replace(r"^район |\s*район$", "", regex=True).str.replace("ё", "е")
                == cal["mo_name"].str.replace("ё", "е"))
    print(f"районов сведено: {len(cal)} из 60; названия OSM и Росстата совпали у {names_ok.sum()}")
    if (~names_ok).any():
        print(cal.loc[~names_ok, ["district", "mo_name"]].to_string())
    print(f"население зоны (Росстат): {cal.pop_2025.sum():,.0f}; распределено по зданиям: {r.pop_est.sum():,.0f} "
          f"(остаток — дома без координат: {(cal.flats_unmatched * cal.k).sum():,.0f})")
    print(f"жителей на квартиру k: медиана {cal.k.median():.2f}, мин {cal.k.min():.2f} ({cal.k.idxmin()}), "
          f"макс {cal.k.max():.2f}")
    print(f"внутри ТТК: {r.loc[r.in_ttk, 'pop_est'].sum():,.0f} жителей "
          f"(строгий вариант без «жилых только по тегу»: {r.loc[r.in_ttk, 'pop_est_strict'].sum():,.0f}; "
          f"с поправкой по мобильным данным: {r.loc[r.in_ttk, 'pop_est_mobile'].sum():,.0f})")
    print(f"вся зона: основной {r.pop_est.sum():,.0f}, с поправкой по мобильным данным {r.pop_est_mobile.sum():,.0f}")
    print(cal.sort_values("k")[["district", "pop_2025", "flats_buildings", "flats_unmatched", "k"]]
          .round(2).to_string())


if __name__ == "__main__":
    main()
