### .venv\Scripts\python.exe model\14e_km_small_formats.py
# KM step K4: revenue of small formats that now carry the big format's revenue per store on a small area.
# Rule (ES_results (a), option A): revenue = chain sales density per SELLING m2 (excl. VAT) x offline share x k x
# format selling area. k from model/data/level_coef_KM.csv (owner decisions 04.12.2026). Writes a candidate table only.
import pandas as pd

OUT = "model/data/km_small_formats.csv"
TOTAL_TO_TRADE = 1.38               # total / selling area, X5 (model/01_stores.py)
LC = pd.read_csv("model/data/level_coef_KM.csv")
k = lambda f: float(LC[(LC.param == "k_moscow") & (LC.format == f)].value.iloc[0])

# chain densities, mln rub per selling m2 per year, excl. VAT
D_PEREK = 531.1e3 / 1105495         # X5 FY2025 press release: 531.1 bn / 1 105 495 m2 (data/external/selling_area)
D_AZBUKA = 108.2e3 / 104e3          # RAS Городской супермаркет 2025 108.2 bn / Magnit AR2025 104 ths m2 (176 stores)
D_SPAR = 0.90                       # INFOLine via ES (data/external/eurospar/README.md)
OFFLINE_SPAR = 0.92                 # ES: online 8 % of Spar turnover (retail.ru 12.02.2026)

rows = []
def add(fmt, n_ttk, dens, off, kk, sel, sel_lo, sel_hi, old_rev, old_area, src):
    rev = dens * off * kk * sel
    rows.append(dict(format=fmt, n_ttk=n_ttk, density=round(dens, 3), offline=off, k=kk, selling_m2=sel,
                     selling_lo=sel_lo, selling_hi=sel_hi, rev_mln=round(rev, 1),
                     rev_lo=round(dens * off * kk * sel_lo, 1), rev_hi=round(dens * off * kk * sel_hi, 1),
                     old_rev_mln=old_rev, old_area_m2=old_area, new_area_total_m2=round(sel * TOTAL_TO_TRADE, -1),
                     rev_per_sel_m2=round(rev / sel, 2), old_rev_per_model_m2=round(old_rev / old_area, 2), source=src))

add("Перекрёсток Select", 7, D_PEREK, 1.0, k("Перекрёсток Select"), 220, 110, 290, 533.8, 1550,
    "retail.ru (X5): 'до 400 кв. м', 'могут занимать 300, 200 и даже 100-150 кв. м', one store 170 кв. м -> total "
    "~300 (150-400) / 1.38 = selling ~220 (110-290); density = Перекрёсток (no format data)")
add("Азбука daily", 33, D_AZBUKA, 1.0, k("Азбука daily"), 200, 103, 240, 618.3, 200,
    "retail.ru: 'Торговая площадь' 201 (Павелецкая Сити), 103 (Москва), 240 (Смоленская-Сенная, 08.09.2016); "
    "density = Азбука вкуса chain (incl. online, no split)")
add("Eurospar Express", 14, D_SPAR, OFFLINE_SPAR, k("Eurospar"), 200, 100, 300, 533.8, 280,
    "SPAR International: SPAR Express sales area 100-300 m2 (model/01_stores.py); ES formula; k = Eurospar 1.38")
add("Eurospar (ES option A)", 15, D_SPAR, OFFLINE_SPAR, k("Eurospar"), 1000, 700, 1120, 1010.4 * 1.0, 1000,
    "ES option A: density x 0.92 x k x 1 000 selling m2 (model area); 1 120 = chain average (INFOLine), 700 = ES "
    "sensitivity; alternative = reported revenue per store 1 010 x k 1.38 = 1 394")

R = pd.DataFrame(rows)
R.to_csv(OUT, index=False)
pd.set_option("display.width", 250)
print(R.drop(columns="source").to_string(index=False))
for _, r in R.iterrows():
    print(f"{r.format}: TTK revenue, mln/yr: old {r.n_ttk * r.old_rev_mln:,.0f} -> new {r.n_ttk * r.rev_mln:,.0f} "
          "(old = before k; model multiplies by k)")
