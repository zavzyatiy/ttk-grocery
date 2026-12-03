"""Реестр объектов жилищного фонда ГИС ЖКХ (выгрузка «Сведения об объектах жилищного фонда», кнопка «Скачать»
на https://dom.gosuslugi.ru/#!/houses; один tar.gz на всю РФ, внутри по CSV на регион, '|' как разделитель).
Строка CSV = помещение (квартира / нежилое / комната) или дом целиком, если помещений нет.
Шаг 1: вытащить из архива только Москву -> data/raw/gisgkh/moscow/*.csv (остальные регионы не распаковываем).
Шаг 2: свернуть до дома: число жилых / нежилых помещений, площади, тип, состояние ->
       data/gisgkh_houses_moscow.parquet (одна строка = дом, ключ house_guid).
Запуск: python 03_gisgkh_moscow.py [путь_к_архиву]"""
import sys
import tarfile

import pandas as pd

from config import DATA

ARCHIVE = sys.argv[1] if len(sys.argv) > 1 else DATA / "raw" / "gisgkh" / "ozhf_2026-11-15.tar.gz"
RAW_DIR = DATA / "raw" / "gisgkh" / "moscow"


def extract_moscow():
    """Москва в архиве разбита на части по 500 тыс. строк: 'Сведения по ОЖФ Москва г на ДАТА_N.csv'.
    Все части пишем в RAW_DIR, остальные регионы пропускаем."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    n = 0
    with tarfile.open(ARCHIVE, "r|gz") as tar:                     # потоково: архив читается один раз
        for m in tar:
            if not m.name.startswith("Сведения по ОЖФ Москва г "):
                continue
            print("найден:", m.name, f"{m.size / 1e6:.0f} МБ", flush=True)
            src = tar.extractfile(m)
            with open(RAW_DIR / m.name, "wb") as out:
                while chunk := src.read(1 << 22):
                    out.write(chunk)
            n += 1
    (RAW_DIR / "_complete").write_text(str(n))
    if not n:
        raise SystemExit("в архиве нет файлов по Москве")


COLS = {"Адрес ОЖФ": "address", "Глобальный уникальный идентификатор дома по ФИАС": "fias_guid",
        "Код ОКТМО": "oktmo", "Тип дома": "house_type", "Состояние": "condition",
        "Общая площадь дома": "total_area", "Жилая площадь в доме": "living_area",
        "Тип помещения (блока)": "premise_type", "Номер помещения (блока)": "premise_no",
        "Номер комнаты": "room_no", "Кадастровый номер": "cadastre",
        "Глобальный уникальный идентификатор дома": "house_guid",
        "Глобальный уникальный идентификатор помещения": "premise_guid",
        "Дата сноса объекта": "demolished", "Способ управления": "mgmt"}


def collapse():
    parts = sorted(RAW_DIR.glob("*.csv"))
    df = pd.concat([pd.read_csv(f, sep="|", dtype=str, usecols=list(COLS), encoding="utf-8") for f in parts],
                   ignore_index=True).rename(columns=COLS)
    print("частей:", len(parts))
    print("строк:", len(df))
    print("типы домов:\n", df.drop_duplicates("house_guid")["house_type"].value_counts().to_string())
    print("типы помещений:\n", df["premise_type"].value_counts(dropna=False).to_string())
    for c in ["total_area", "living_area"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    prem = df[df["premise_guid"].notna() & df["room_no"].isna()]            # помещения, не комнаты
    cnt = prem.pivot_table(index="house_guid", columns="premise_type", values="premise_guid",
                           aggfunc="nunique", fill_value=0)
    cnt.columns = [f"n_{c}" for c in cnt.columns]
    house = (df.sort_values("premise_guid", na_position="first")
               .drop_duplicates("house_guid")
               [["house_guid", "fias_guid", "address", "oktmo", "house_type", "condition", "mgmt",
                 "total_area", "living_area", "demolished"]])
    house = house.merge(cnt, left_on="house_guid", right_index=True, how="left")
    house.to_parquet(DATA / "gisgkh_houses_moscow.parquet", index=False)
    print("домов:", len(house))
    print(house.describe().round(1).to_string())


if __name__ == "__main__":
    if not (RAW_DIR / "_complete").exists():
        extract_moscow()
    collapse()
