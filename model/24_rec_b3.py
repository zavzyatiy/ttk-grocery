### .venv\Scripts\python.exe model\24_rec_b3.py
# REC B3 (2026-12-03): other fixed costs per store m (in units of the store's rent) from IFRS, per chain with IFRS.
# m = (cash opex per store, i.e. smart-lab 'opex' minus 'amortization'; under IFRS 16 most rent sits in D&A and
#      interest, so cash opex is opex WITHOUT most rent) / (monthly rent of a typical TTK store of the format,
#      model F_month = r_d x area, median over the chain's stores in the 538).
# Two scalings of the national opex: per store (national average store) and per m2 of selling space x TTK format area.
# Lower bound: staff only (employment_expenses). National averages: no Moscow wage premium (stated, not added).
# Out: model/data/rec_b3_log.txt, rec_b3_m.csv
import re
import numpy as np
import pandas as pd

OUT = "model/data/"
RAW = "data/financials/raw/smartlab_{}.html"
TICK = {"X5": ["Пятёрочка", "Перекрёсток"], "MGNT": ["Магнит"], "LENT": ["Супер Лента"]}
FIELDS = ["revenue", "opex", "amortization", "employment_expenses", "number_of_stores", "stores_square",
          "gross_margin", "ebitda"]
YEARS = [2021, 2022, 2023, 2024, 2025]
YEAR = 2025
log = open(OUT + "rec_b3_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); log.write(s + "\n"); log.flush()

def num(t):
    t = re.sub(r"<[^>]+>", "", t).replace("&nbsp;", "").replace(" ", "").replace("\xa0", "").replace("%", "").strip()
    try:
        return float(t)
    except ValueError:
        return np.nan

import os
SL = "data/financials/smartlab_ifrs_fields.csv"   # REP 03.12 (owner): small table of the parsed smart-lab rows, published
rows = []                                         # in the repository instead of the saved html pages
if all(os.path.exists(RAW.format(tk)) for tk in TICK):
    for tk in TICK:
        h = open(RAW.format(tk), encoding="utf-8", errors="ignore").read()
        for f in FIELDS:
            m = re.search(r'<tr field="' + f + r'">(.*?)</tr>', h, re.S)
            if not m:
                say(f"{tk}: field {f} not found"); continue
            tds = re.findall(r"<td(?: class=\"[^\"]*\")?>(.*?)</td>", m.group(1), re.S)
            vals = [num(t) for t in tds if "charticon" not in t]
            vals = [v for v in vals]                              # 2021..2025, gap (nan), LTM
            for y, v in zip(YEARS, vals[:5]):
                rows.append(dict(ticker=tk, field=f, year=y, value=v))
    pd.DataFrame(rows).to_csv(SL, index=False)    # source: smart-lab.ru/q/<ticker>/f/y/MSFO/ (company IFRS)
else:
    rows = pd.read_csv(SL).to_dict("records")     # public repository: html pages not published
F = pd.DataFrame(rows).pivot_table(index=["ticker", "year"], columns="field", values="value").reset_index()
say("smart-lab IFRS rows (bn rub, stores, th. m2):")
say(F[F.year >= 2024].to_string(index=False))

st = pd.read_csv(OUT + "stores.csv", dtype={"id": str})
z = np.load(OUT + "calib_dist.npz", allow_pickle=True)
S = st[st.id.isin(list(z["ids"]))]
say(f"\nmodel stores: {len(S)}")
out = []
for tk, fmts in TICK.items():
    r = F[(F.ticker == tk) & (F.year == YEAR)].iloc[0]
    cash = (r.opex - r.amortization) * 1e9                       # rub / year
    n = r.number_of_stores; sq = r.stores_square * 1e3              # m2
    per_store = cash / n / 12; per_m2 = cash / sq / 12
    staff_store = r.employment_expenses * 1e9 / n / 12; staff_m2 = r.employment_expenses * 1e9 / sq / 12
    say(f"\n{tk} {YEAR}: cash opex {cash/1e9:.1f} bn = {cash/r.revenue/1e9*100:.1f}% of revenue; stores {n:.0f}, "
        f"selling space {sq/1e6:.2f} M m2 (avg {sq/n:.0f} m2); per store {per_store/1e6:.2f} M/mo (staff "
        f"{staff_store/1e6:.2f}); per m2 {per_m2:.0f} rub/mo (staff {staff_m2:.0f}); opex incl. D&A per store "
        f"{r.opex*1e9/n/12/1e6:.2f} M/mo")
    for f_ in fmts:
        d = S[S.format == f_]
        rent = d.F_month.median(); area = d.area_m2.median(); rd = d.r_d.median()
        o = dict(ticker=tk, format=f_, n_ttk=len(d), area_m2=area, r_d_median=rd, rent_month=rent,
                 cash_opex_store=per_store, cash_opex_m2=per_m2,
                 m_store=per_store / rent, m_m2=per_m2 * area / rent,
                 m_staff_store=staff_store / rent, m_staff_m2=staff_m2 * area / rent)
        out.append(o)
        say(f"   {f_}: TTK stores {len(d)}, area median {area:.0f} m2, r_d median {rd:.0f}, rent median "
            f"{rent/1e6:.2f} M/mo -> m per store {o['m_store']:.2f}, per m2 x area {o['m_m2']:.2f}; "
            f"staff only {o['m_staff_store']:.2f} / {o['m_staff_m2']:.2f}")
R = pd.DataFrame(out)
R.to_csv(OUT + "rec_b3_m.csv", index=False)
say(f"\nrange m (cash opex, both scalings, all formats): {R[['m_store','m_m2']].min().min():.2f} - "
    f"{R[['m_store','m_m2']].max().max():.2f}; L formats (Пятёрочка, Магнит): "
    f"{R[R.format.isin(['Пятёрочка','Магнит'])][['m_store','m_m2']].min().min():.2f} - "
    f"{R[R.format.isin(['Пятёрочка','Магнит'])][['m_store','m_m2']].max().max():.2f}")
m_star = pd.read_csv(OUT + "p7_dyn_implied.csv") if __import__("os").path.exists(OUT + "p7_dyn_implied.csv") else None
if m_star is not None:
    say("\np7_dyn_implied.csv (m* from dynamics) head:")
    say(m_star.head(12).to_string(index=False))
log.close()
