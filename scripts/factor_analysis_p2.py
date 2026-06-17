#!/usr/bin/env python
"""Factor analysis sections 4-6"""
import sys, warnings, struct, numpy as np, pandas as pd
from pathlib import Path; from collections import defaultdict
warnings.filterwarnings('ignore')

# Reload data (same as full analysis)
VIPDOC = Path('D:/tools/hlzq/vipdoc')
START, END = pd.Timestamp('2018-01-01'), pd.Timestamp('2025-12-31')
CN_EQUITY = ['510300.SH','510500.SH','159915.SZ','510050.SH','159919.SZ',
             '512880.SH','512690.SH','512100.SH','512010.SH','512480.SH',
             '512800.SH','512660.SH','512720.SH','512170.SH','512890.SH',
             '159995.SZ','512580.SH','159928.SZ','515880.SH',
             '588000.SH','159819.SZ','515050.SH','516160.SH',
             '159869.SZ','159808.SZ','516510.SH','512400.SH']

# Rerun factor computation (same as full_analysis)
VAL_MAP = {'510300.SH':'沪深300'}
for k,v in [('159919.SZ','沪深300'),('510500.SH','中证500'),('512880.SH','中证500'),
    ('510050.SH','上证50'),('512800.SH','上证50'),('512010.SH','上证50'),('512690.SH','沪深300'),
    ('512890.SH','上证红利'),('159915.SZ','创业板50'),('512100.SH','中证1000'),('512660.SH','中证1000'),
    ('512720.SH','中证1000'),('512170.SH','创业板50'),('159995.SZ','创业板50'),('512580.SH','中证500'),
    ('159928.SZ','沪深300'),('515880.SH','中证1000'),('512480.SH','创业板50'),('588000.SH','创业板50'),
    ('159819.SZ','创业板50'),('515050.SH','中证500'),('516160.SH','创业板50'),('159869.SZ','中证1000'),
    ('159808.SZ','创业板50'),('516510.SH','创业板50'),('512400.SH','上证50')]:
    VAL_MAP[k]=v

CN_GOLD = ['518880.SH','518800.SH','159934.SZ','159937.SZ','518600.SH']
CN_BOND = ['511010.SH','511260.SH','511220.SH','511380.SH']
OS_EQ = ['513100.SH','513500.SH','159941.SZ','159632.SZ','513520.SH','513300.SH']
ALL = CN_EQUITY + CN_GOLD + CN_BOND + OS_EQ

def load_day(mkt, code):
    pfx = 'sh' if mkt == 'SH' else 'sz'
    fp = VIPDOC / mkt.lower() / 'lday' / f'{pfx}{code}.day'
    if not fp.exists(): return None
    raw = fp.read_bytes(); n = len(raw)//32; dd = []
    for i in range(n):
        v = struct.unpack('8I', raw[i*32:(i+1)*32])
        if v[0] < 19000000: continue
        y,m,d = v[0]//10000, (v[0]//100)%100, v[0]%100
        dd.append({'date': pd.Timestamp(y,m,d), 'open': v[1]/100, 'high': v[2]/100,
                   'low': v[3]/100, 'close': v[4]/100, 'volume': v[5], 'amount': v[6]})
    return pd.DataFrame(dd).sort_values('date').set_index('date')

data = {}
for c in ALL:
    code, mkt = c.split('.')
    df = load_day(mkt, code)
    if df is not None: data[c] = df

master = pd.read_csv('D:/EXpertbuddy/data/index_valuation_master.csv', parse_dates=['date'])
pe_lookup = {}
for idx_name, grp in master.groupby('index'):
    pe_lookup[idx_name] = grp.set_index('date')

def _get_pe_pct(dt, code):
    idx_name = VAL_MAP.get(code)
    if idx_name is None or idx_name not in pe_lookup: return None
    d = pe_lookup[idx_name]
    if dt not in d.index: return None
    return d.loc[dt, 'PE_pct']

all_d = sorted(set.union(*[set(df.index[df.index>=START]) for df in data.values()]))
fridays = [d for d in all_d if d.weekday() == 4 and d >= START and d <= END]

# Factor functions
def factor_momentum(dt, c):
    df = data[c]; idx = df.index.get_loc(dt); px = df.iloc[idx]['close']
    s, nf = 0, 0
    for lag, w in [(21,0.30),(63,0.30),(126,0.25),(252,0.15)]:
        if idx >= lag: s += (px/df.iloc[idx-lag]['close']-1)*w; nf += 1
    return s/max(nf,1)*4 if nf>0 else 0

def factor_vqp(dt, c):
    df = data[c]; idx = df.index.get_loc(dt)
    if idx < 20 or 'volume' not in df.columns: return 0
    vol_ma20 = df.iloc[idx-19:idx+1]['volume'].mean()
    return (df.iloc[idx]['volume']/max(vol_ma20,1)-1)*(df.iloc[idx]['close']/df.iloc[idx-20]['close']-1)

def factor_amplitude(dt, c):
    df = data[c]; idx = df.index.get_loc(dt)
    if idx < 20: return 0
    amps = [(df.iloc[j]['high']-df.iloc[j]['low'])/max(df.iloc[j]['close'],0.01) for j in range(idx-19,idx+1)]
    return (1.0/max(np.mean(amps),0.001))*0.01

def factor_liquidity(dt, c):
    df = data[c]; idx = df.index.get_loc(dt)
    if idx < 20 or 'amount' not in df.columns: return 0
    return np.log1p(df.iloc[idx-19:idx+1]['amount'].mean()/1e8)*0.01

def factor_valuation(dt, c):
    pct = _get_pe_pct(dt, c)
    if pct is None: return 0
    return max(0, 1-pct/100)*1.5

def factor_pe_raw(dt, c):
    pct = _get_pe_pct(dt, c)
    if pct is None: return 0
    if pct < 50: return (50-pct)/50*1.0
    return 0

def factor_reversal(dt, c):
    df = data[c]; idx = df.index.get_loc(dt); px = df.iloc[idx]['close']
    if idx < 21: return 0
    mom21 = px/df.iloc[idx-21]['close']-1
    pe = _get_pe_pct(dt, c)
    if pe is None or pe >= 25: return 0
    amps = [(df.iloc[j]['high']-df.iloc[j]['low'])/max(df.iloc[j]['close'],0.01) for j in range(idx-19,idx+1)]
    if np.mean(amps) > 0.025 and mom21 > 0.02: return (1-pe/100)*2.0
    return 0

FACTORS = {'动量': factor_momentum, '量价(VQP)': factor_vqp, '振幅(LVM)': factor_amplitude,
           '流动性': factor_liquidity, '估值(PE_pct)': factor_valuation, 'PE_raw': factor_pe_raw,
           '反转': factor_reversal}

# Compute all factors
factor_data = {name: defaultdict(dict) for name in FACTORS}
for dt in fridays:
    for c in CN_EQUITY:
        if c not in data or dt not in data[c].index: continue
        for fname, ffunc in FACTORS.items():
            factor_data[fname][dt][c] = ffunc(dt, c)

fnames = list(FACTORS.keys())

# ==== 4. Marginal R2 ====
print('='*80)
print('4. Factor marginal R2 contribution (cross-sectional regression, monthly fwd)')
print('='*80)
r2c = {f: [] for f in FACTORS}
for i, dt in enumerate(fridays):
    if i+4 >= len(fridays): continue
    ndt = fridays[i+4]
    Xd, Y = {f: [] for f in FACTORS}, []
    for c in CN_EQUITY:
        ok = True
        for f in FACTORS:
            if c not in factor_data[f].get(dt, {}): ok = False
        if not ok or ndt not in data[c].index: continue
        for f in FACTORS: Xd[f].append(factor_data[f][dt][c])
        Y.append(data[c].loc[ndt]['close']/data[c].loc[dt]['close']-1)
    if len(Y) < 5: continue
    Xs = {f: (np.array(Xd[f])-np.mean(Xd[f]))/max(np.std(Xd[f]), 1e-10) for f in FACTORS}
    Xm = np.column_stack([Xs[f] for f in FACTORS]); y = np.array(Y)
    try:
        coef = np.linalg.lstsq(Xm, y, rcond=None)[0]; yp = Xm @ coef
        sst = np.sum((y-np.mean(y))**2)
        for j, f in enumerate(FACTORS):
            r2c[f].append(coef[j]**2 * np.var(Xs[f]) / max(sst, 1e-10))
    except: pass

print(f'  {"Factor":>14} {"mean_R2":>10} {"std":>8} {"t-stat":>8}')
for f in FACTORS:
    v = r2c[f]
    if v:
        mu = np.mean(v); sd = np.std(v)
        t = mu/sd*np.sqrt(len(v)) if sd > 0 else 0
        print(f'  {f:>14} {mu*100:+10.3f}% {sd*100:7.3f}% {t:+8.2f}')

# ==== 5. Sub-period IC ====
print()
print('='*80)
print('5. Factor RankIC by sub-period (monthly forward)')
print('='*80)
for pn, (y1, y2) in [('2018-2019', '2018', '2020'), ('2020-2021', '2020', '2022'), 
                       ('2022-2023', '2022', '2024'), ('2024-2025', '2024', '2025')]:
    print(f'\n  {pn}:')
    for fname in FACTORS:
        ics = []
        for i, dt in enumerate(fridays):
            ys = str(dt)[:4]
            if ys < y1 or (y2 and ys > y2): continue
            if i+4 >= len(fridays): continue
            ndt = fridays[i+4]
            fwd = {}
            for c in CN_EQUITY:
                if c not in factor_data[fname].get(dt, {}) or ndt not in data[c].index: continue
                fwd[c] = data[c].loc[ndt]['close']/data[c].loc[dt]['close']-1
            if len(fwd) < 5: continue
            try:
                ric = np.corrcoef(
                    np.argsort(np.argsort([factor_data[fname][dt][c] for c in fwd])),
                    np.argsort(np.argsort([fwd[c] for c in fwd])))[0,1]
                if not np.isnan(ric): ics.append(ric)
            except: pass
        if ics:
            pos_ratio = sum(1 for x in ics if x > 0) / len(ics)
            print(f'    {fname:>14}  IC={np.mean(ics):+.4f}  >0={pos_ratio:.0%}  n={len(ics)}')

# ==== 6. Combined IC ====
print()
print('='*80)
print('6. Combined score RankIC (current weights, monthly forward)')
print('='*80)
W = {'动量':0.44, '量价(VQP)':0.25, '振幅(LVM)':0.25, '流动性':0.15,
     '估值(PE_pct)':0.12, 'PE_raw':0.05, '反转':0}
cics = []
for i, dt in enumerate(fridays):
    if i+4 >= len(fridays): continue
    ndt = fridays[i+4]
    cs, fwd = {}, {}
    for c in CN_EQUITY:
        ok = all(c in factor_data[f].get(dt, {}) for f in FACTORS)
        if not ok or ndt not in data[c].index: continue
        cs[c] = sum(W[f]*factor_data[f][dt][c] for f in FACTORS)
        fwd[c] = data[c].loc[ndt]['close']/data[c].loc[dt]['close']-1
    if len(cs) < 5: continue
    try:
        ric = np.corrcoef(
            np.argsort(np.argsort(list(cs.values()))),
            np.argsort(np.argsort(list(fwd.values()))))[0,1]
        if not np.isnan(ric): cics.append(ric)
    except: pass

if cics:
    print(f'  RankIC_avg = {np.mean(cics):+.4f}')
    print(f'  IC>0 = {sum(1 for x in cics if x>0)/len(cics):.1%}')
    print(f'  IC_IR = {np.mean(cics)/np.std(cics):.4f}')
    print(f'  N = {len(cics)}')
print('Done.')
