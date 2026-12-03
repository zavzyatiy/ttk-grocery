"""CR и HHI продуктовой розницы: (1) магазины внутри ТТК, (2) все собранные магазины зоны (ТТК + окрестность).

Выручка точки — средняя выручка одного магазина её сети/формата за 2025 год (млрд ₽ без НДС):
    выручка формата за 2025 / среднее число магазинов формата за год ((начало + конец) / 2).
Доли считаются по группе-владельцу. Проверка устойчивости — доли по числу магазинов.

Источники параметров — data/financials/README.md и комментарии в FORMAT ниже.
"""
import pandas as pd

from config import DATA

OUT = DATA / "financials"

# сеть в stores_final -> (группа, выручка формата 2025 млрд ₽, магазинов на конец 2024, на конец 2025, источник)
FORMAT = {
    "Пятёрочка":       ("X5", 3600.0, 23598, 25533, "X5 итоги 2025: ~3,6 трлн, 25 533 маг. (+8,2%)"),
    "Перекрёсток":     ("X5", 531.1, 986, 1004, "X5 итоги 2025: 531,1 млрд, 1 004 маг. (+1,8%)"),
    "Магнит":          ("Магнит", 2380.3, 20268, 21774, "пресс-релиз Магнита FY2025: магазины у дома"),
    "Дикси":           ("Магнит", 376.7, 2363, 2668, "пресс-релиз Магнита FY2025: Дикси"),
    "Азбука вкуса":    ("Магнит", 108.2, 174, 176, "РСБУ Городской супермаркет 2025 (полный год); 176 точек на конец 2025"),
    "Азбука daily":    ("Магнит", 108.2, 174, 176, "та же средняя, что у «Азбуки вкуса»: разбивки по форматам нет"),
    "ВкусВилл":        ("ВкусВилл", 358.6, 2259, 1973, "РСБУ АО ВкусВилл 2025; 1 973 маг. (-286 за год)"),
    "Супер Лента":     ("Лента", 116.5, 320, 373, "Лента 2025: супермаркеты 116,5 млрд, 373 маг. (+53)"),
    "Магнолия":        ("Магнолия", 33.9, 200, 200, "РСБУ Т и К Продукты 2025; ~200 маг. (hh.ru, оценка)"),
    "Eurospar / Spar": ("Сладкая жизнь", 136.4, 135, 135, "РСБУ Спар Миддл Волга 2025; 135 собственных маг. (07.2025)"),
    # франшиза: у каждой точки свой владелец, выручки нет -> средняя магазина у дома Магнита
    "Фасоль":          ("Фасоль (франчайзи)", 2380.3, 20268, 21774, "нет данных; подставлена средняя магазина у дома Магнита"),
}
NOT_STORES = ["даркстор", "цветочная студия", "ЖСК", "автодром"]


def concentration(df, weight):
    s = df.groupby("firm")[weight].sum().sort_values(ascending=False)
    sh = s / s.sum() * 100
    return {"n_stores": len(df), "n_firms": len(s),
            "CR1": sh.iloc[:1].sum(), "CR3": sh.iloc[:3].sum(), "CR4": sh.iloc[:4].sum(),
            "HHI": (sh ** 2).sum()}, sh


def main():
    st = pd.read_csv(DATA / "final" / "stores_final.csv")
    st = st[~st["Название"].str.contains("|".join(NOT_STORES))].copy()

    p = pd.DataFrame.from_dict(FORMAT, orient="index",
                               columns=["group", "format_rev_bn", "stores_2024", "stores_2025", "source"])
    p["rev_per_store_bn"] = p.format_rev_bn / ((p.stores_2024 + p.stores_2025) / 2)
    st = st.join(p[["group", "rev_per_store_bn"]], on="Сеть")
    assert st.group.notna().all(), st.loc[st.group.isna(), "Сеть"].unique()
    # средняя SPAR (~1 млрд на точку) — это крупные Eurospar; мини-маркеты Eurospar Express (14 шт., все в ТТК)
    # приравниваем к средней «Перекрёстка». Чувствительность: HHI в ТТК 2205-2348 при любом выборе.
    express = st["Название"].str.contains("Eurospar Express")
    st.loc[express, "rev_per_store_bn"] = p.loc["Перекрёсток", "rev_per_store_bn"]
    st["one"] = 1.0
    # франчайзи «Фасоли» — независимые владельцы: каждая точка считается отдельной фирмой
    st["firm"] = st.group.where(st.group != "Фасоль (франчайзи)", "Фасоль #" + st.ID.astype(str))

    markets = {"Внутри ТТК": st[st.in_ttk], "Вся зона (ТТК + окрестность)": st, "Только окрестность (вне ТТК)": st[~st.in_ttk]}
    summary, shares = [], []
    for mname, df in markets.items():
        for wname, w in [("по оценке выручки", "rev_per_store_bn"), ("по числу магазинов", "one")]:
            m, sh = concentration(df, w)
            summary.append({"market": mname, "weight": wname, **m})
            sh = sh.rename("share_pct").reset_index()
            sh["firm"] = sh.firm.where(~sh.firm.str.startswith("Фасоль #"), "Фасоль (франчайзи, сумма)")
            sh = sh.groupby("firm", as_index=False).share_pct.sum()
            shares.append(sh.assign(market=mname, weight=wname))

    summary = pd.DataFrame(summary).round(1)
    shares = pd.concat(shares).pivot_table(index="firm", columns=["market", "weight"], values="share_pct").round(1)
    shares = shares.sort_values(("Внутри ТТК", "по оценке выручки"), ascending=False)
    p.round(4).to_csv(OUT / "rev_per_store_params.csv", encoding="utf-8-sig", index_label="chain")
    summary.to_csv(OUT / "concentration_summary.csv", encoding="utf-8-sig", index=False)
    shares.to_csv(OUT / "concentration_shares.csv", encoding="utf-8-sig")
    st[["Сеть", "ID", "Адрес", "in_ttk", "group", "firm", "rev_per_store_bn"]].to_csv(
        OUT / "stores_rev_estimate.csv", encoding="utf-8-sig", index=False)

    pd.set_option("display.width", 250)
    print(p[["group", "rev_per_store_bn"]].assign(rev_per_store_mn=lambda x: (x.rev_per_store_bn * 1000).round(0)))
    print(summary.to_string(index=False))
    print(shares.to_string())


if __name__ == "__main__":
    main()
