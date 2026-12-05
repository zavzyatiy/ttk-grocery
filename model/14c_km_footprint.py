### .venv\Scripts\python.exe model\14c_km_footprint.py
# KM step K2: Moscow k for the "Moscow" chains from their store footprint. Same relation as the X5 fit and Eurospar:
# sales per store s_r ~ y_r^b (y = Rosstat food retail turnover per capita 2024) ->
#   k = s_Moscow / chain mean = 1 / sum_r w_r (y_r / y_Moscow)^b,   w_r = share of the chain's stores in region r.
# Regions: Moscow city, Moscow oblast (MO), SPb, Leningrad oblast (LO), rest of Russia (RF minus the four).
# Footprints: ВкусВилл from its own site (exact list with coordinates, split by the OSM Moscow / SPb boundary);
# the other chains from OpenStreetMap brand counts (OSM is incomplete -> only SHARES are used; checked on ВкусВилл).
# b: Перекрёсток 2024 fit 1.02 (base, supermarkets), Пятёрочка 2024 fit 1.21, b = 1.
# Writes only a log (candidate table = K5).
import json
import sys
import pandas as pd

K = "data/external/moscow_coef/km"
LOG = "model/data/level_coef_KM_k2_log.txt"
B = {"b_perek_1.02": 1.020, "b_pyat_1.21": 1.208, "b_1": 1.0}
VV_SITE = dict(Moscow=1098, MO=583, SPb=271, LO=41, rest_seen=180)   # vkusvill.ru/shops, 04.12.2026 (README)
TOTAL = {"Пятёрочка": (25533, "X5 Q4 2025 facts, eop 2025"), "Дикси": (2668, "Magnit AR2025 p.9"),
         "Азбука вкуса": (176, "Magnit AR2025 p.9 (all Азбука formats?)")}
VV_REST_MISSING = (0, 16 * 12)        # 16 regional cities blocked / without subdomain: 0 .. 12 shops each (seen avg 5.6)

sys.stdout.reconfigure(encoding="utf-8")
out = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

I = pd.read_csv(f"{K}/inputs_km.csv")
v = lambda k, r: float(I[(I.key == k) & (I.region == r)].value.iloc[0])
REG = ["Moscow", "MO", "SPb", "LO"]
pop = {r: v("turn_total", r) * 1e6 / v("turn_pc", r) for r in REG + ["RF"]}
food_T = {r: v("turn_total", r) * v("food_sh", r) / 100 for r in REG + ["RF"]}
y = {r: food_T[r] * 1e6 / pop[r] for r in REG}
y["rest"] = (food_T["RF"] - sum(food_T[r] for r in REG)) * 1e6 / (pop["RF"] - sum(pop[r] for r in REG))
# alternative for SPb: Rosstat food share in SPb is 35 % (RF 47 %) -> also try SPb at its TOTAL turnover x RF food share
y_alt = dict(y); y_alt["SPb"] = v("turn_pc", "SPb") * v("food_sh", "RF") / 100
say("food turnover per capita 2024, rub/yr: " + ", ".join(f"{r} {x:,.0f} ({x / y['Moscow']:.3f} of Moscow)" for r, x in y.items()))
say(f"  population implied (mln): " + ", ".join(f"{r} {pop[r] / 1e6:.2f}" for r in pop) + f"; SPb alt y {y_alt['SPb']:,.0f}")

def k_of(w, b, yy):
    tot = sum(w.values())
    return 1 / sum(n / tot * (yy[r] / yy["Moscow"]) ** b for r, n in w.items())

osm = json.load(open(f"{K}/osm_brand_counts.json", encoding="utf-8"))
rows = []
def report(name, w, note):
    tot = sum(w.values())
    ks = {bl: k_of(w, b, y) for bl, b in B.items()}
    k_spb = k_of(w, B["b_perek_1.02"], y_alt)
    say(f"\n{name}: " + ", ".join(f"{r} {n:.0f} ({n / tot:.1%})" for r, n in w.items()) + f"  [{note}]")
    say("  k: " + ", ".join(f"{bl} {x:.3f}" for bl, x in ks.items()) + f"; SPb alt (b 1.02) {k_spb:.3f}")
    rows.append(dict(chain=name, **{f"w_{r}": n / tot for r, n in w.items()}, **ks, k_spb_alt=k_spb, note=note))

# ВкусВилл, site: rest = seen + missing cities (range)
for lab, miss in [("min", VV_REST_MISSING[0]), ("max", VV_REST_MISSING[1])]:
    w = dict(Moscow=VV_SITE["Moscow"], MO=VV_SITE["MO"], SPb=VV_SITE["SPb"], LO=VV_SITE["LO"], rest=VV_SITE["rest_seen"] + miss)
    report(f"ВкусВилл (site, rest {lab})", w, "vkusvill.ru/shops; Moscow/MO and SPb/LO split by OSM boundary")

# OSM completeness by region, calibrated on ВкусВилл (OSM count / site count). OSM under-maps the regions far more than
# Moscow -> raw OSM shares put too much weight on Moscow and bias k DOWN; corrected w_r = OSM_r / c_r.
vo = osm["ВкусВилл"]
vv_rest_osm = vo["Russia"] - sum(vo[r] for r in REG)
C = {r: vo[r] / VV_SITE[r] for r in REG}
C_REST = {"lo": vv_rest_osm / (VV_SITE["rest_seen"] + VV_REST_MISSING[1]), "hi": vv_rest_osm / VV_SITE["rest_seen"]}
say("\nOSM completeness (ВкусВилл OSM / site): " + ", ".join(f"{r} {x:.2f}" for r, x in C.items())
    + f", rest {C_REST['lo']:.2f}-{C_REST['hi']:.2f} (OSM rest {vv_rest_osm})")

for ch, c in osm.items():
    if ch == "ВкусВилл":
        continue
    if "Russia" not in c or any(r not in c for r in REG):
        say(f"\n{ch}: OSM counts incomplete {c}"); continue
    w = {r: c[r] for r in REG}; w["rest"] = c["Russia"] - sum(w.values())
    report(f"{ch} (OSM raw)", w, f"OSM brand count, Russia {c['Russia']}")
    for lab, cr in C_REST.items():
        wc = {r: w[r] / C[r] for r in REG}; wc["rest"] = w["rest"] / cr
        report(f"{ch} (OSM corrected, rest completeness {cr:.2f})", wc, "OSM / ВкусВилл completeness")
    if ch in TOTAL:      # anchored: four regions corrected, rest = reported total - their sum (no rest completeness)
        wc = {r: w[r] / C[r] for r in REG}; wc["rest"] = max(TOTAL[ch][0] - sum(wc.values()), 0)
        report(f"{ch} (OSM corrected, rest = reported total {TOTAL[ch][0]})", wc, TOTAL[ch][1])

pd.DataFrame(rows).round(4).to_csv("model/data/level_coef_KM_k2.csv", index=False)
open(LOG, "w", encoding="utf-8").write("\n".join(out) + "\n")
