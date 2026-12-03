### .venv\Scripts\python.exe model\04_params.py
# P2d. Prices and external parameters -> model/data/params.csv (long table: param, variant, value, unit, source).
#  P̄(c) = E_0 * PI_c / 100 (₽/month per consumer, MODEL §4).
#  PI  : teammates' basket of 8 goods, `Competitor analysis.xlsx` / Price Indices (base Пятёрочка = 100).
#  E_0 : Rosstat «Регионы России. Социально-экономические показатели 2025» (Moscow): consumer spending per capita
#        2024 (tab. 4.17) x share «продукты питания и безалкогольные напитки» 2023 (tab. 4.20, КИПЦ-ДХ, ВОДХ).
#        rosstat.gov.ru was unreachable 2026-11-29 (DDoS filter) -> file taken from the Web Archive copy.
#  Outside share (C0): Rosstat tabs 16.5/16.7/16.8 + online (Russia-wide, INFOLine / Data Insight) + an implied
#        "captured share" = observed revenue of our chains in TTK / modelled food budget of TTK consumers.
import pandas as pd
import openpyxl

XLSX = 'New Documents/Micro-2_Project_Competitor analysis.xlsx'
STORES = 'model/data/stores.csv'
TYPES = 'model/data/type_shares_base.csv'
OUT = 'model/data/params.csv'
LOG = 'model/data/params_log.txt'

RP = 'Росстат, «Регионы России. Социально-экономические показатели. 2025» (Region_Pokaz_2025.rar)'
RP_URL = ('https://rosstat.gov.ru/storage/mediabank/Region_Pokaz_2025.rar ; copy '
          'http://web.archive.org/web/20260807181336/https://rosstat.gov.ru/storage/mediabank/Region_Pokaz_2025.rar')
ACC = '2026-11-29'
# Moscow, from the tables (numbers typed from the extracted docx; table refs in `source`)
POP_2024 = 13_149.8e3          # tab 1.1, population 01.01.2024
CONS_PC_2024 = 90_424          # tab 4.17, consumer spending per capita, ₽/month, 2024
SH_FOOD_2023 = 0.239           # tab 4.20, food & non-alcoholic beverages, % of household consumer spending, 2023
SH_ALC_2023 = 0.019            # tab 4.20, alcohol & tobacco
SH_CAFE_2023 = 0.111           # tab 4.20, hotels, cafes, restaurants
SH_FOOD_OUT_2023 = 0.279       # tab 4.19, «покупка продуктов питания, включая питание вне дома»
TURN_2024 = 7_506_355e6        # tab 16.1, retail turnover, ₽/yr
SH_TURN_FOOD_2024 = 0.494      # tab 16.9, food incl. drinks & tobacco, % of turnover
SH_MARKETS_2024 = 0.040        # tab 16.5, markets & fairs, % of turnover
MARKETS_2024 = 299_894e6       # tab 16.7, sales on markets & fairs, ₽/yr
SH_CHAINS_2024 = 0.362         # tab 16.8, retail chains, % of total turnover (food + non-food)
ONLINE_RU = (0.048, 0.055)     # e-grocery share of Russian food retail 2024 (INFOLine 9M2024 4.8 %; ≈5-5.5 %)
ONLINE_URL = ('https://infoline.spb.ru/news/index.php?news=286332 ; '
              'https://www.tadviser.ru/index.php/Статья:Интернет-продажи_продуктов_питания_в_России')

SH_CHAINS_FOOD_RU = 0.492     # Rosstat 9M2024: chains' share in food (incl. drinks, tobacco) turnover, Russia
CHAINS_FOOD_URL = 'https://52.rosstat.gov.ru/folder/35631/document/259769'

PI_NAME = {'Пятерочка': 'Пятёрочка', 'Магнит': 'Магнит', 'Дикси': 'Дикси', 'Фасоль (по ценам метро)': 'Фасоль',
           'Магнолия': 'Магнолия', 'Spar/Eurospar': 'Eurospar / Spar', 'Перекресток': 'Перекрёсток',
           'Супер-лента': 'Супер Лента', 'Вкусвилл': 'ВкусВилл', 'Азбука вкуса': 'Азбука вкуса',
           'Азбука daily': 'Азбука daily'}

rows, log = [], []
def add(param, variant, value, unit, source, url='', note=''):
    rows.append(dict(param=param, variant=variant, value=value, unit=unit, source=source, url=url,
                     accessed=ACC, note=note))
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); log.append(s)

# ---------- 1. PI per chain ----------
ws = openpyxl.load_workbook(XLSX, data_only=True, read_only=True)['Price Indices']
pi = []
for r in list(ws.iter_rows(values_only=True))[1:]:
    if r[0] is None:
        continue
    pi.append(dict(chain=PI_NAME[str(r[0]).strip()], basket_disc=r[1], basket_nodisc=r[2],
                   PI_disc=r[3], PI_nodisc=r[4], promo_share=r[5], disc_depth=r[6]))
pi = pd.DataFrame(pi).set_index('chain')
src_pi = 'Competitor analysis.xlsx / Price Indices (8 goods, base Пятёрочка)'
for ch, r in pi.iterrows():
    add(f'PI_chain', f'{ch}|disc', r.PI_disc, 'index', src_pi)
    add(f'PI_chain', f'{ch}|nodisc', r.PI_nodisc, 'index', src_pi)
say('PI per chain (with / without discount):'); say(pi[['basket_disc', 'PI_disc', 'PI_nodisc']].round(2).to_string())

# ---------- 2. PI per type: simple mean of chains, and mean weighted by number of stores inside TTK ----------
st = pd.read_csv(STORES, dtype={'id': str})
ttk = st[st.in_ttk & st.segment.notna()]
n = ttk.groupby(['segment', 'chain']).size().rename('n_ttk').reset_index()
n = n.join(pi[['PI_disc', 'PI_nodisc']], on='chain')
say('\nStores in TTK by chain:'); say(n.to_string(index=False))
PI_T = {}
for c, g in n.groupby('segment'):
    for v in ['disc', 'nodisc']:
        col = f'PI_{v}'
        simple = g[col].mean(); storew = (g[col] * g.n_ttk).sum() / g.n_ttk.sum()
        spread = g[col].max() / g[col].min() - 1
        PI_T[(c, v, 'simple')] = simple; PI_T[(c, v, 'storew')] = storew
        add('PI_type', f'{c}|{v}|simple', round(simple, 2), 'index', src_pi, note='mean of chains of the type')
        add('PI_type', f'{c}|{v}|storew', round(storew, 2), 'index', src_pi + ' x stores.csv',
            note='weighted by number of stores inside TTK')
        add('PI_spread', f'{c}|{v}', round(spread, 4), 'share', src_pi, note='max/min - 1 within type')
        say(f'type {c} {v:6s}: simple {simple:6.2f}  store-weighted {storew:6.2f}  spread {spread:6.1%}')

# ---------- 3. E: Moscow food spending per capita ----------
E_food = CONS_PC_2024 * SH_FOOD_2023
E_food_alc = CONS_PC_2024 * (SH_FOOD_2023 + SH_ALC_2023)
turn_pc = TURN_2024 * SH_TURN_FOOD_2024 / POP_2024 / 12
turn_pc_food = turn_pc * SH_FOOD_2023 / (SH_FOOD_2023 + SH_ALC_2023)
add('cons_spend_pc', 'Moscow 2024', CONS_PC_2024, '₽/month per capita', RP + ', tab. 4.17 / 1.1', RP_URL)
add('share_food_nonalc', 'Moscow 2023', SH_FOOD_2023, 'share of consumer spending', RP + ', tab. 4.20 (ВОДХ, КИПЦ-ДХ)', RP_URL,
    'ВОДХ 2024 not published (282-ФЗ art. 5 p. 10)')
add('share_alc_tobacco', 'Moscow 2023', SH_ALC_2023, 'share', RP + ', tab. 4.20', RP_URL)
add('share_cafe', 'Moscow 2023', SH_CAFE_2023, 'share', RP + ', tab. 4.20', RP_URL, 'HoReCa: NOT in E (separate COICOP group)')
add('share_food_incl_out', 'Moscow 2023', SH_FOOD_OUT_2023, 'share', RP + ', tab. 4.19', RP_URL, 'incl. eating out')
add('E_food', 'base', round(E_food), '₽/month per capita', 'cons_spend_pc x share_food_nonalc', RP_URL,
    'food & non-alc. drinks for home, at actual (mixed) prices')
add('E_food', 'incl_alc_tobacco', round(E_food_alc), '₽/month per capita', 'cons_spend_pc x (food + alc/tobacco)', RP_URL)
add('E_food', 'check_turnover', round(turn_pc_food), '₽/month per capita',
    RP + ', tab. 16.1 x 16.9 / pop (1.1), alc/tobacco removed by ВОДХ ratio', RP_URL,
    'includes purchases by non-residents (commuters, tourists)')
say(f'\nE_food = {CONS_PC_2024} x {SH_FOOD_2023} = {E_food:,.0f} ₽/month; incl. alc/tobacco {E_food_alc:,.0f}')
say(f'check via turnover: food turnover {TURN_2024*SH_TURN_FOOD_2024/1e9:,.0f} bn ₽ / pop -> {turn_pc:,.0f} '
    f'(incl. alc/tob), food only ≈ {turn_pc_food:,.0f}')

# ---------- 4. E_0 at Пятёрочка prices and P̄(c) ----------
ts = pd.read_csv(TYPES)
wD = {c: (ts[f'p_{c}'] * ts.D_ttk).sum() / ts.D_ttk.sum() for c in 'LMH'}
say('\nD-weighted type shares in TTK (base):', {c: round(v, 4) for c, v in wD.items()})
for c in 'LMH':
    add('type_share_D', c, round(wD[c], 4), 'share of D in TTK', 'type_shares_base.csv x D_ttk')
for v in ['disc', 'nodisc']:
    for w in ['storew', 'simple']:
        pi_avg = sum(wD[c] * PI_T[(c, v, w)] for c in 'LMH')
        # base (owner 2026-11-29, Q6): one standard basket; Moscow average food spend = its cost at Пятёрочка prices;
        # TTK consumers are richer -> pay more only through the price level of their format (no volume effect).
        # alt_moscow_avg (rejected): rescale so that the TTK average equals the Moscow average.
        E0 = {'base': E_food, 'alt_moscow_avg': E_food * 100 / pi_avg}
        add('PI_avg_TTK_M0', f'{v}|{w}', round(pi_avg, 2), 'index', 'Σ_t share_D(t) PI_t (type t -> format t)')
        for e, e0 in E0.items():
            add('E_0', f'{e}|{v}|{w}', round(e0), '₽/month per consumer at Пятёрочка prices',
                'base: E_0 = E_food; alt: E_0 = E_food*100/PI_avg_TTK_M0')
            for c in 'LMH':
                add('P_bar', f'{c}|{e}|{v}|{w}', round(e0 * PI_T[(c, v, w)] / 100), '₽/month per consumer',
                    'E_0 * PI_type / 100')
        say(f'{v:6s} {w:6s}: PI_avg {pi_avg:6.2f} | E0 base {E_food:,.0f} (TTK mean {E_food*pi_avg/100:,.0f}) | P̄ base: ' +
            ', '.join(f'{c} {E_food*PI_T[(c, v, w)]/100:,.0f}' for c in 'LMH'))
for c in 'LMH':   # the one variant the model uses (Q6: with discount, store-weighted, base E_0)
    add('P_bar_BASE', c, round(E_food * PI_T[(c, 'disc', 'storew')] / 100), '₽/month per consumer',
        'E_0 base x PI_type disc storew / 100', note='MODEL §4, owner decision Q6 2026-11-29')

# ---------- 5. Outside share (C0) ----------
mk_food_max = MARKETS_2024 / (TURN_2024 * SH_TURN_FOOD_2024)
add('share_markets_turnover', 'Moscow 2024', SH_MARKETS_2024, 'share of total retail turnover', RP + ', tab. 16.5', RP_URL)
add('share_markets_food_max', 'Moscow 2024', round(mk_food_max, 4), 'share of food turnover (upper bound)',
    RP + ', tab. 16.7 / (16.1 x 16.9)', RP_URL, 'upper bound: all market sales counted as food')
add('share_chains_turnover', 'Moscow 2024', SH_CHAINS_2024, 'share of total retail turnover (all goods)',
    RP + ', tab. 16.8', RP_URL, 'food-only chain share for Moscow not published there')
add('share_online_food', 'Russia 2024', ONLINE_RU[0], 'share of food retail', 'INFOLine / Data Insight (press)',
    ONLINE_URL, f'Russia {ONLINE_RU[0]:.1%}-{ONLINE_RU[1]:.1%}; Moscow figure not found (higher)')
add('share_chains_food', 'Russia 9M2024', SH_CHAINS_FOOD_RU, 'share of food+tobacco turnover', 'Росстат (via regional '
    'release, search snippet; not opened: rosstat sites down)', CHAINS_FOOD_URL, 'Moscow food-only figure not found')
narrow = mk_food_max + ONLINE_RU[0]
broad = 1 - SH_CHAINS_FOOD_RU
add('outside_share', 'narrow', round(narrow, 3), 'share of food budget', 'markets (upper bound) + online (Russia)',
    note='lower bound: only markets and e-grocery leave the sample')
add('outside_share', 'broad', round(broad, 3), 'share of food budget', '1 - chain share in food turnover (Russia)',
    note='all non-chain retail; does not remove chains outside our 10 -> still a lower bound for our sample')
say(f'\nmarkets & fairs: {SH_MARKETS_2024:.1%} of all turnover, ≤ {mk_food_max:.1%} of food turnover')
say(f'outside share: narrow {narrow:.1%} (markets + online), broad {broad:.1%} (non-chain, Russia)')

# implied captured share: observed in-TTK revenue of our 10 chains vs modelled food budget of TTK consumers
D_tot = ts.D_ttk.sum()
rev = ttk.groupby('chain').rev_month.sum()
for v, w in [('disc', 'storew')]:
    pi_avg = sum(wD[c] * PI_T[(c, v, w)] for c in 'LMH')
    for e, e0 in {'base': E_food, 'alt_moscow_avg': E_food * 100 / pi_avg}.items():
        budget = D_tot * e0 * pi_avg / 100
        cap = rev.sum() / budget
        add('captured_share_implied', f'{e}|{v}|{w}', round(cap, 4), 'observed rev / modelled budget',
            'stores.csv rev_month (in TTK, 10 chains) / (Σ D_ttk x E_0 x PI_avg/100)',
            note='>1 means reported revenue per store overstates in-TTK sales or E too low')
        say(f'captured share ({e}): rev {rev.sum()/1e9:.2f} bn ₽/month / budget {budget/1e9:.2f} bn ₽/month = {cap:.1%}')
say('revenue by chain in TTK, mln ₽/month:'); say((rev / 1e6).round(1).sort_values().to_string())

pd.DataFrame(rows).to_csv(OUT, index=False, encoding='utf-8')
open(LOG, 'w', encoding='utf-8').write('\n'.join(log))
say(f'\nwrote {OUT}: {len(rows)} rows')
