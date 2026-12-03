"""Финансовая отчётность сетей из выборки (stores_final.csv) для расчёта долей рынка, CR и HHI.

Два источника:
  1. ГИР БО ФНС (bo.nalog.gov.ru): РСБУ по каждому юрлицу, неконсолидированная, 2021-2025.
     Внутренний JSON-API: поиск по ИНН -> id организации -> /nbo/organizations/{id}/bfo/.
  2. smart-lab.ru: сводка консолидированной МСФО по публичным группам (X5, Магнит, Лента),
     годовые значения и LTM.

Запросы идут напрямую, мимо прокси (config.direct_session). Результат пишется в data/financials/.
Справочник юрлиц (ENTITIES) собран вручную 18.11.2026: ИНН проверены поиском ГИР БО,
а владельцы и сделки — по СМИ (см. data/financials/README.md).
"""
import csv
import json
import re
import time
from html.parser import HTMLParser

from config import DATA, direct_session

OUT = DATA / "financials"
RAW = OUT / "raw"

# ИНН, сеть в stores_final.csv, группа-владелец на 2025-2026, роль юрлица, суммировать ли в выручку группы
ENTITIES = [
    ("7825706086", "Пятёрочка", "X5", "оператор розницы", True),
    ("7728029110", "Перекрёсток", "X5", "оператор розницы", True),
    ("9722079341", "—", "X5", "холдинг ПАО «КЦ ИКС 5» (РСБУ холдинга)", False),
    ("2310031475", "Магнит", "Магнит", "оператор розницы", True),
    ("5036045205", "Дикси", "Магнит", "оператор розницы (в группе Магнит с 2021)", True),
    ("7705466989", "Азбука вкуса; Азбука daily", "Магнит", "оператор розницы (81,55% у Тандера с 20.05.2025)", True),
    ("2309085638", "—", "Магнит", "холдинг ПАО «Магнит» (РСБУ холдинга)", False),
    ("7814148471", "Супер Лента", "Лента", "оператор розницы; РСБУ в ГИР БО скрыта после 2021", True),
    ("7734443270", "ВкусВилл", "ВкусВилл", "оператор розницы", True),
    ("7731162754", "Магнолия", "Магнолия", "оператор розницы (ЗАО «Т и К Продукты»)", True),
    ("7734559116", "Магнолия", "Магнолия", "управляющая компания (выручка ~0)", False),
    ("5258056945", "Eurospar / Spar", "Сладкая жизнь", "оператор розницы SPAR/Eurospar (вся сеть, не только Москва)", True),
    ("5257041777", "Eurospar / Spar", "Сладкая жизнь", "дистрибуция/материнская; не суммировать — внутригрупповые продажи", False),
    ("7704218694", "Фасоль", "METRO (франшиза)", "франчайзер; выручка — опт METRO, не розница «Фасоли»", False),
]

LINES = {"2110": "revenue", "2100": "gross_profit", "2200": "sales_profit", "2400": "net_profit"}
SMARTLAB = ["X5", "MGNT", "LENT"]
SL_ROWS = {"Выручка": "revenue_bn", "EBITDA": "ebitda_bn", "Чистая прибыль": "net_profit_bn",
           "Число магазинов": "stores", "Выручка на 1м2": "revenue_per_m2_k", "Дата отчета": "report_date"}

s = direct_session()
s.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/130.0",
                  "Accept-Language": "ru,en;q=0.9", "Referer": "https://bo.nalog.gov.ru/"})


def strip(x):
    return x.replace("<strong>", "").replace("</strong>", "") if isinstance(x, str) else x


def fetch_bo():
    rows = []
    for inn, chain, group, role, summable in ENTITIES:
        r = s.get("https://bo.nalog.gov.ru/advanced-search/organizations/search",
                  params={"query": inn, "page": 0}, timeout=30)
        r.raise_for_status()
        org = next((c for c in r.json()["content"] if strip(c["inn"]) == inn), None)
        base = dict(inn=inn, chain=chain, group=group, role=role, sum_in_group=summable)
        if org is None:
            print("не найдено в ГИР БО:", inn)
            rows.append({**base, "note": "не найдено в ГИР БО"})
            continue
        bfo = s.get(f"https://bo.nalog.gov.ru/nbo/organizations/{org['id']}/bfo/", timeout=60).json()
        (RAW / f"bo_{inn}.json").write_text(json.dumps(bfo, ensure_ascii=False), encoding="utf-8")
        base.update(name=strip(org["shortName"]), status=org["statusCode"])

        by_year = {}
        for b in bfo:
            fr = None
            for tc in b.get("typeCorrections") or []:
                fr = (tc.get("correction") or {}).get("financialResult") or fr
            if not fr:
                continue
            y = int(b["period"])
            by_year[y] = {nm: fr.get("current" + c) for c, nm in LINES.items()} | {"source": "отчёт за год"}
            # графа «предыдущий год» закрывает пропущенные годы (у Городского супермаркета нет отчёта за 2023)
            if y - 1 not in by_year:
                prev = {nm: fr.get("previous" + c) for c, nm in LINES.items()}
                if prev["revenue"] is not None:
                    by_year.setdefault(y - 1, prev | {"source": f"графа «предыдущий год» отчёта за {y}"})
        for y in sorted(by_year):
            v = by_year[y]
            rows.append({**base, "year": y,
                         **{k + "_bn_rub": round(v[k] / 1e6, 2) if v[k] is not None else None for k in LINES.values()},
                         "source": v["source"]})
        print(f"{inn} {base['name']}: {sorted(by_year)}")
        time.sleep(1)
    return rows


class _Tables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables, self.row, self.cell = [], None, None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append([])
        elif tag == "tr" and self.tables:
            self.row = []
        elif tag in ("td", "th") and self.row is not None:
            self.cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None and self.row is not None:
            self.row.append(re.sub(r"\s+", " ", " ".join(self.cell)).strip())
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.tables[-1].append(self.row)
            self.row = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def num(x):
    x = x.replace("\xa0", "").replace(" ", "").replace(",", ".")
    try:
        return float(x)
    except ValueError:
        return x or None


def fetch_smartlab():
    rows = []
    for t in SMARTLAB:
        html = s.get(f"https://smart-lab.ru/q/{t}/f/y/MSFO/", timeout=40).text
        (RAW / f"smartlab_{t}.html").write_text(html, encoding="utf-8")
        p = _Tables()
        p.feed(html)
        tab = max(p.tables, key=len)
        hdr = next(r for r in tab if any(re.fullmatch(r"20\d\d", c) for c in r))
        cols = [(i, c.replace(" ?", "")) for i, c in enumerate(hdr) if re.fullmatch(r"20\d\d", c) or c.startswith("LTM")]
        # в строках данных после названия стоит ячейка «?» (подсказка), поэтому значения сдвинуты на +1
        rec = {c: {"ticker": t, "period": c} for _, c in cols}
        for r in tab:
            if not r:
                continue
            key = next((v for k, v in SL_ROWS.items() if r[0].startswith(k + " ,") or r[0] == k), None)
            if key:
                for i, c in cols:
                    rec[c][key] = num(r[i + 1]) if i + 1 < len(r) else None
        rows += list(rec.values())
        print(t, [c for _, c in cols])
        time.sleep(1)
    return rows


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("->", path)


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    write(OUT / "rsbu_bo_nalog.csv", fetch_bo())
    write(OUT / "msfo_smartlab.csv", fetch_smartlab())
