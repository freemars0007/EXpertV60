#!/usr/bin/env python
"""V60 v9 全因子分析: IC/相关性/半衰期/边际贡献"""
import struct, warnings, json
warnings.filterwarnings('ignore')
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd

VIPDOC = Path('D:/tools/hlzq/vipdoc')
START, END = pd.Timestamp('2018-01-01'), pd.Timestamp('2025-12-31')

CN_EQUITY = ['510300.SH','510500.SH','159915.SZ','510050.SH','159919.SZ',
             '512880.SH','512690.SH','512100.SH','512010.SH','512480.SH',
             '512800.SH','512660.SH','512720.SH','512170.SH','512890.SH',
             '159995.SZ','512580.SH','159928.SZ','515880.SH',
             '588000.SH','159819.SZ','515050.SH','516160.SH',
             '159869.SZ','159808.SZ','516510.SH','512400.SH']
CN_GOLD   = ['518880.SH','518800.SH','159934.SZ','159937.SZ','518600.SH']
CN_BOND   = ['511010.SH','511260.SH','511220.SH','511380.SH']
OS_EQ     = ['513100.SH','513500.SH','159941.SZ','159632.SZ','513520.SH','513300.SH']
ALL = CN_EQUITY + CN_GOLD + CN_BOND + OS_EQ

VAL_INDEX_MAP = {
    '510300.SH':'沪深300','510050.SH':'上证50','159919.SZ':'沪深300',
    '510500.SH':'中证500','512880.SH':'中证500','512800.SH':'上证50',
    '512010.SH':'上证50','512690.SH':'沪深300','512890.SH':'上证红利',
    '159915.SZ':'创业板50','512100.SH':'中证1000','512660.SH':'中证1000',
    '512720.SH':'中证1000','512170.SH':'创业板50','159995.SZ':'创业板50',
    '512580.SH':'中证500','159928.SZ':'沪深300','515880.SH':'中证1000',
    '512480.SH':'创业板50','588000.SH':'创业板50','159819.SZ':'创业板50',
    '515050.SH':'中证500','516160.SH':'创业板50','159869.SZ':'中证1000',
    '159808.SZ':'创业板50','516510.SH':'创业板50','512400.SH':'上证50',
}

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

print('Loading data...')
data = {}
for c in ALL:
    code, mkt = c.split('.')
    df = load_day(mkt, code)
    if df is not None: data[c] = df
print(f'Loaded {len(data)} ETFs')

master = pd.read_csv('D:/EXpertbuddy/data/index_valuation_master.csv', parse_dates=['date'])

# Build PE lookup
pe_lookup = {}
for idx_name, grp in master.groupby('index'):
    pe_lookup[idx_name] = grp.set_index('date')

def _get_pe_pct(dt, code):
    idx_name = VAL_INDEX_MAP.get(code)
    if idx_name is None or idx_name not in pe_lookup: return None
    d = pe_lookup[idx_name]
    if dt not in d.index: return None
    return d.loc[dt, 'PE_pct']

all_d = sorted(set.union(*[set(df.index[df.index>=START]) for df in data.values()]))
fridays = [d for d in all_d if d.weekday() == 4 and d >= START and d <= END]

# ============ 1. 因子定义 ============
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
    ret_20d = df.iloc[idx]['close']/df.iloc[idx-20]['close']-1
    return (df.iloc[idx]['volume']/max(vol_ma20,1)-1)*ret_20d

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
    avg_amp = np.mean(amps)
    if avg_amp > 0.025 and mom21 > 0.02:
        return (1-pe/100)*2.0
    return 0

FACTORS = {
    '动量': factor_momentum,
    '量价(VQP)': factor_vqp,
    '振幅(LVM)': factor_amplitude,
    '流动性': factor_liquidity,
    '估值(PE_pct)': factor_valuation,
    'PE_raw': factor_pe_raw,
    '反转': factor_reversal,
}

# ============ 2. 计算所有因子值 ============
print('\nComputing all factor values...')
factor_data = {name: defaultdict(dict) for name in FACTORS}
for dt in fridays:
    for c in CN_EQUITY:
        if c not in data or dt not in data[c].index: continue
        for fname, ffunc in FACTORS.items():
            factor_data[fname][dt][c] = ffunc(dt, c)

# ============ 3. IC分析 ============
print('\n' + '='*80)
print('一、因子IC分析 (月度未来收益, 2018-2025)')
print('='*80)
print(f'{"因子":>14} {"IC均值":>8} {"IC中位":>8} {"IC>0比率":>8} {"IC_IR":>8} {"t值":>8} {"RankIC":>8}')
print('-'*70)

ic_results = {}
for fname in FACTORS:
    ics = []
    for i, dt in enumerate(fridays):
        if i == 0: continue
        prev_dt = fridays[i-1]
        # Forward 1-month return
        fwd_rets = {}
        for c in CN_EQUITY:
            if c not in factor_data[fname].get(dt,{}): continue
            if c not in data or dt not in data[c].index: continue
            # Next Friday (or nearest)
            next_idx = i + 4  # ~1 month forward
            if next_idx >= len(fridays): continue
            next_dt = fridays[next_idx]
            if next_dt not in data[c].index: continue
            fwd_rets[c] = data[c].loc[next_dt]['close']/data[c].loc[dt]['close']-1
        
        if len(fwd_rets) < 5: continue
        
        fac_vals = [factor_data[fname][dt][c] for c in fwd_rets]
        ret_vals = [fwd_rets[c] for c in fwd_rets]
        
        # Rank IC
        if len(fac_vals) < 5: continue
        try:
            rank_ic = np.corrcoef(np.argsort(np.argsort(fac_vals)).astype(float),
                                  np.argsort(np.argsort(ret_vals)).astype(float))[0,1]
            if not np.isnan(rank_ic):
                ics.append(rank_ic)
        except: pass
    
    if ics:
        mu = np.mean(ics); med = np.median(ics); pos = sum(1 for x in ics if x>0)/len(ics)
        ir = mu/np.std(ics) if np.std(ics)>0 else 0
        t = mu/np.std(ics)*np.sqrt(len(ics)) if np.std(ics)>0 else 0
        ic_results[fname] = {'mu':mu,'ir':ir,'n':len(ics)}
        print(f'{fname:>14} {mu:+8.4f} {med:+8.4f} {pos:7.1%} {ir:+8.4f} {t:+8.2f} {mu:+8.4f}')

# ============ 4. 因子相关性 ============
print('\n' + '='*80)
print('二、因子相关性矩阵 (周频截面均值)')
print('='*80)

# Compute time-series mean factor exposure per ETF
etf_factor_mean = {c: {f: [] for f in FACTORS} for c in CN_EQUITY}
for fname in FACTORS:
    for dt in fridays:
        for c in factor_data[fname].get(dt,{}):
            etf_factor_mean[c][fname].append(factor_data[fname][dt][c])

# Time-series correlation of factor scores
ts_data = {f: [] for f in FACTORS}
for dt in fridays:
    vals = {f: [] for f in FACTORS}
    for c in CN_EQUITY:
        all_ok = True
        for f in FACTORS:
            if c not in factor_data[f].get(dt,{}): all_ok = False
        if not all_ok: continue
        for f in FACTORS:
            vals[f].append(factor_data[f][dt][c])
    if all(len(v)>=5 for v in vals.values()):
        for f in FACTORS:
            ts_data[f].append(np.mean(vals[f]))

fnames = list(FACTORS.keys())
corr_mat = np.zeros((len(fnames), len(fnames)))
for i, f1 in enumerate(fnames):
    for j, f2 in enumerate(fnames):
        if len(ts_data[f1]) >= 20 and len(ts_data[f2]) >= 20:
            corr_mat[i,j] = np.corrcoef(ts_data[f1], ts_data[f2])[0,1]

print(f'{"":>14}', end='')
for f in fnames:
    print(f'{f:>8}', end='')
print()
for i, f1 in enumerate(fnames):
    print(f'{f1:>14}', end='')
    for j, f2 in enumerate(fnames):
        color = '\033[91m' if corr_mat[i,j] > 0.5 else ('\033[93m' if corr_mat[i,j] > 0.3 else '')
        print(f' {corr_mat[i,j]:+8.4f}', end='')
    print()

# ============ 5. 因子衰减分析 ============
print('\n' + '='*80)
print('三、因子信号半衰期 (RankIC衰减, days)')
print('='*80)

for fname in FACTORS:
    half_lives = []
    for lag_days in [5, 10, 21, 42, 63, 126]:
        ics_lag = []
        for i, dt in enumerate(fridays):
            next_i = i + lag_days // 5
            if next_i >= len(fridays): continue
            next_dt = fridays[next_i]
            fwd_rets = {}
            for c in CN_EQUITY:
                if c not in factor_data[fname].get(dt,{}): continue
                if next_dt not in data[c].index: continue
                fwd_rets[c] = data[c].loc[next_dt]['close']/data[c].loc[dt]['close']-1
            if len(fwd_rets) < 5: continue
            fac_vals = [factor_data[fname][dt][c] for c in fwd_rets]
            ret_vals = [fwd_rets[c] for c in fwd_rets]
            try:
                ric = np.corrcoef(np.argsort(np.argsort(fac_vals)).astype(float),
                                  np.argsort(np.argsort(ret_vals)).astype(float))[0,1]
                if not np.isnan(ric): ics_lag.append(ric)
            except: pass
        if ics_lag:
            half_lives.append((lag_days, np.mean(ics_lag)))
    
    if half_lives:
        init_ic = half_lives[0][1]
        hl = None
        for d, ic in half_lives:
            if init_ic > 0 and ic < init_ic * 0.5:
                hl = d; break
        print(f'{fname:>14}: {init_ic:+.4f} -> ', end='')
        for d, ic in half_lives:
            print(f'{d}d:{ic:+.3f} ', end='')
        print(f' HL={hl}d' if hl else ' HL>126d')

# ============ 6. 边际贡献 (线性归因) ============
print('\n' + '='*80)
print('四、因子边际贡献 (截面回归 R², 周频)')
print('='*80)

# For each date, run cross-sectional regression: forward_ret ~ factors
r2_contribs = {f: [] for f in FACTORS}
for i, dt in enumerate(fridays):
    if i + 4 >= len(fridays): continue
    next_dt = fridays[i+4]
    
    X_data = {f: [] for f in FACTORS}
    y_data = []
    for c in CN_EQUITY:
        all_ok = True
        for f in FACTORS:
            if c not in factor_data[f].get(dt,{}): all_ok = False
        if not all_ok: continue
        if next_dt not in data[c].index: continue
        for f in FACTORS:
            X_data[f].append(factor_data[f][dt][c])
        y_data.append(data[c].loc[next_dt]['close']/data[c].loc[dt]['close']-1)
    
    if len(y_data) < 5: continue
    
    # Standardize
    X_std = {}
    for f in FACTORS:
        arr = np.array(X_data[f])
        if np.std(arr) > 1e-10:
            X_std[f] = (arr - np.mean(arr)) / np.std(arr)
        else:
            X_std[f] = arr
    y = np.array(y_data)
    
    # Simple linear regression
    X_mat = np.column_stack([X_std[f] for f in FACTORS])
    try:
        coef = np.linalg.lstsq(X_mat, y, rcond=None)[0]
        y_pred = X_mat @ coef
        ss_tot = np.sum((y - np.mean(y))**2)
        ss_reg = np.sum((y_pred - np.mean(y))**2)
        
        for j, f in enumerate(FACTORS):
            # Marginal R² contribution = coef² * var(factor)
            contrib = coef[j]**2 * np.var(X_std[f]) / max(ss_tot, 1e-10)
            r2_contribs[f].append(contrib)
    except: pass

print(f'{"因子":>14} {"边际R²均值":>12} {"std":>8} {"t值":>8}')
for f in FACTORS:
    vals = r2_contribs[f]
    if vals:
        mu = np.mean(vals); std = np.std(vals)
        t = mu / std * np.sqrt(len(vals)) if std > 0 else 0
        print(f'{f:>14} {mu*100:+11.3f}% {std*100:7.3f}% {t:+8.2f}')

# ============ 7. 因子触发热力图 ============
print('\n' + '='*80)
print('五、因子激活频率 (2018-2025, 年度)')
print('='*80)

activation = {f: defaultdict(int) for f in FACTORS}
total_per_year = defaultdict(int)
for dt in fridays:
    yr = str(dt)[:4]
    for c in CN_EQUITY:
        if c not in data or dt not in data[c].index: continue
        total_per_year[yr] += 1
        for f in FACTORS:
            if f == '反转':
                if factor_data[f][dt].get(c, 0) > 0:
                    activation[f][yr] += 1
            elif f == 'PE_raw':
                if factor_data[f][dt].get(c, 0) > 0:
                    activation[f][yr] += 1

print(f'{"年份":>6}', end='')
for f in ['反转','PE_raw']:
    print(f'{f:>10}', end='')
print()
for yr in sorted(total_per_year.keys()):
    print(f'{yr:>6}', end='')
    for f in ['反转','PE_raw']:
        n = activation[f].get(yr, 0)
        t = total_per_year[yr]
        pct = n/t*100 if t>0 else 0
        print(f'{pct:9.1f}%', end='')
    print()

print('\n=== 分析完成 ===')
