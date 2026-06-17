"""
V60 Fusion — 免交易带 + 最低交易额 网格搜索
"""
import struct, json, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
VIPDOC = Path("D:/tools/hlzq/vipdoc")
START, END = pd.Timestamp('2018-01-01'), pd.Timestamp('2025-12-31')
COST = 0.0015

CN_EQUITY = ['510300.SH','510500.SH','159915.SZ','510050.SH','159919.SZ',
             '512880.SH','512690.SH','512100.SH','512010.SH','512480.SH',
             '512800.SH','512660.SH','512720.SH','512170.SH','512890.SH',
             '159995.SZ','512580.SH']
CN_GOLD   = ['518880.SH','518800.SH','159934.SZ','159937.SZ','518600.SH']
CN_BOND   = ['511010.SH','511260.SH','511220.SH','511380.SH']
OS_EQ     = ['513100.SH','513500.SH','159941.SZ','159632.SZ','513520.SH','513300.SH']
ALL_CODES = CN_EQUITY + CN_GOLD + CN_BOND + OS_EQ

REGIME_MATRIX = {
    (1,1,1): {'os':0.45,'cn_eq':0.20,'cn_gold':0.30,'cn_bond':0.05},
    (1,1,0): {'os':0.55,'cn_eq':0.25,'cn_gold':0.10,'cn_bond':0.10},
    (1,0,1): {'os':0.15,'cn_eq':0.40,'cn_gold':0.40,'cn_bond':0.05},
    (1,0,0): {'os':0.10,'cn_eq':0.40,'cn_gold':0.30,'cn_bond':0.20},
    (0,1,1): {'os':0.40,'cn_eq':0.05,'cn_gold':0.50,'cn_bond':0.05},
    (0,1,0): {'os':0.45,'cn_eq':0.05,'cn_gold':0.35,'cn_bond':0.15},
    (0,0,1): {'os':0.05,'cn_eq':0.05,'cn_gold':0.80,'cn_bond':0.10},
    (0,0,0): {'os':0.05,'cn_eq':0.02,'cn_gold':0.35,'cn_bond':0.58},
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
        dd.append({'date': pd.Timestamp(y,m,d), 'close': v[4]/100})
    return pd.DataFrame(dd).sort_values('date').set_index('date')

def load_all():
    data = {}
    for c in ALL_CODES:
        code, mkt = c.split('.')
        df = load_day(mkt, code)
        if df is not None: data[c] = df
    return data

def cn_breadth(date, data):
    abv, tot = 0, 0
    for c in CN_EQUITY:
        if c not in data or date not in data[c].index: continue
        df = data[c]; idx = df.index.get_loc(date)
        nd = min(200, idx+1)
        if nd < 60: continue
        ma = df.iloc[idx-nd+1:idx+1]['close'].mean()
        if df.iloc[idx]['close'] > ma: abv += 1
        tot += 1
    return abv / max(tot, 1), tot > 0

def os_bull(date, data):
    ref = '513100.SH'
    if ref not in data or date not in data[ref].index: return False, 0
    df = data[ref]; idx = df.index.get_loc(date)
    nd = min(200, idx+1)
    if nd < 60: return True, 0
    ma = df.iloc[idx-nd+1:idx+1]['close'].mean()
    return df.iloc[idx]['close'] > ma, 0

def gold_bull(date, data):
    ref = '518880.SH'
    if ref not in data or date not in data[ref].index: return True
    df = data[ref]; idx = df.index.get_loc(date)
    nd = min(200, idx+1)
    if nd < 60: return True
    ma = df.iloc[idx-nd+1:idx+1]['close'].mean()
    return df.iloc[idx]['close'] > ma

def eq_mom(date, code, data):
    if code not in data or date not in data[code].index: return -999
    df = data[code]; idx = df.index.get_loc(date)
    px = df.iloc[idx]['close']
    s, nf = 0, 0
    for lag, w in [(21,0.25), (63,0.25), (126,0.30), (252,0.20)]:
        if idx >= lag:
            s += (px / df.iloc[idx-lag]['close'] - 1) * w
            nf += 1
    return s / max(nf, 1) * 4 if nf > 0 else -999

def os_mom(date, code, data):
    if code not in data or date not in data[code].index: return -999
    df = data[code]; idx = df.index.get_loc(date)
    px = df.iloc[idx]['close']
    if idx < 120: return -999
    mom6 = px / df.iloc[idx-126]['close'] - 1
    mom12 = px / df.iloc[idx-252]['close'] - 1 if idx >= 252 else mom6
    return mom6 * 0.6 + mom12 * 0.4

def momentum_adjust(date, data, base_w):
    cn_mom = sum(1 for c in CN_EQUITY[:3] if eq_mom(date, c, data) > 0) / 3
    os_mom_score = sum(1 for c in ['513100.SH','513500.SH'] if os_mom(date, c, data) > 0) / 2
    w = dict(base_w)
    dr = max(1e-10, w['os'] + w['cn_eq'])
    w['os'] += 0.05 * os_mom_score - 0.05 * cn_mom
    w['os'] = max(0.05, min(0.80, w['os']))
    w['cn_eq'] = dr - w['os']
    w['cn_gold'] = w.get('cn_gold', 0.05)
    w['cn_bond'] = w.get('cn_bond', 0.05)
    return w

def vol_parity(date, data, base_w):
    cn_vols = []; os_vols = []
    for c in CN_EQUITY[:5]:
        if c in data and date in data[c].index:
            df = data[c]; idx = df.index.get_loc(date)
            if idx >= 63:
                rets = df.iloc[idx-62:idx+1]['close'].pct_change().dropna()
                cn_vols.append(rets.std() * np.sqrt(252))
    for c in ['513100.SH','513500.SH']:
        if c in data and date in data[c].index:
            df = data[c]; idx = df.index.get_loc(date)
            if idx >= 63:
                rets = df.iloc[idx-62:idx+1]['close'].pct_change().dropna()
                os_vols.append(rets.std() * np.sqrt(252))
    if not cn_vols or not os_vols: return base_w
    cn_v = np.mean(cn_vols); os_v = np.mean(os_vols)
    adj = np.clip(cn_v / max(os_v, 1e-10), 0.7, 1.3)
    w = dict(base_w)
    w['os'] *= adj; w['cn_eq'] *= (2 - adj)
    s = w['os'] + w['cn_eq'] + w.get('cn_gold',0) + w.get('cn_bond',0)
    for k in w: w[k] /= max(s, 1e-10)
    return w

def correlation_cb(date, data, base_w, equity_hist):
    if len(equity_hist) < 63: return base_w
    cn_ret = []; os_ret = []
    ref_cn, ref_os = '510300.SH', '513100.SH'
    for d in equity_hist[-63:]:
        if ref_cn in data and d in data[ref_cn].index:
            df = data[ref_cn]; idx = df.index.get_loc(d)
            if idx > 0: cn_ret.append(df.iloc[idx]['close']/df.iloc[idx-1]['close']-1)
        if ref_os in data and d in data[ref_os].index:
            df = data[ref_os]; idx = df.index.get_loc(d)
            if idx > 0: os_ret.append(df.iloc[idx]['close']/df.iloc[idx-1]['close']-1)
    min_len = min(len(cn_ret), len(os_ret))
    if min_len < 30: return base_w
    corr = np.corrcoef(cn_ret[:min_len], os_ret[:min_len])[0,1]
    w = dict(base_w)
    if corr > 0.70:
        w['os'] = max(0.05, w['os'] - 0.06); w['cn_eq'] = max(0.02, w['cn_eq'] - 0.04)
        w['cn_gold'] = w.get('cn_gold', 0.05) + 0.10
    elif corr < -0.10:
        w['os'] = min(0.80, w['os'] + 0.04); w['cn_eq'] = min(0.40, w['cn_eq'] + 0.06)
        w['cn_gold'] = max(0.05, w.get('cn_gold', 0.05) - 0.10)
    s = sum(w.values())
    for k in w: w[k] /= max(s, 1e-10)
    return w

def dd_cb(tv, peak, base_w):
    dd_val = (tv / max(peak, 1) - 1) if peak > 0 else 0
    if dd_val > -0.10: return base_w
    w = dict(base_w)
    eq_total = w['os'] + w['cn_eq']
    if dd_val < -0.20: w['os'] *= 0.25; w['cn_eq'] *= 0.25
    elif dd_val < -0.15: w['os'] *= 0.50; w['cn_eq'] *= 0.50
    reduced = eq_total - (w['os'] + w['cn_eq'])
    w['cn_gold'] = w.get('cn_gold', 0.05) + reduced * 0.70
    w['cn_bond'] = w.get('cn_bond', 0.05) + reduced * 0.30
    s = sum(w.values())
    for k in w: w[k] /= max(s, 1e-10)
    return w

def run_with_bands(data, rebalance_dates, lazy_band, min_trade_pct):
    cash = 1_000_000; holdings = {}; trades_by_year = defaultdict(int)
    equity = []; peak = 1_000_000
    
    for date in rebalance_dates:
        cn_b, _ = cn_breadth(date, data)
        os_b, _ = os_bull(date, data)
        g_b = gold_bull(date, data)
        cn_sig = 1 if cn_b > 0.50 else 0
        os_sig = 1 if os_b else 0
        g_sig = 1 if g_b else 0
        key = (cn_sig, os_sig, g_sig)
        base_w = dict(REGIME_MATRIX.get(key, REGIME_MATRIX[(0,0,0)]))
        dates_so_far = [e['date'] for e in equity[-63:]] if equity else []
        w = momentum_adjust(date, data, base_w)
        w = vol_parity(date, data, w)
        w = correlation_cb(date, data, w, dates_so_far)
        
        tv = cash + sum(holdings.get(c,0)*data[c].loc[date]['close']
                       for c in holdings if c in data and date in data[c].index)
        peak = max(peak, tv)
        w = dd_cb(tv, peak, w)
        
        if g_b and (cn_sig == 0 or os_sig == 0):
            gold_ref = '518880.SH'
            if gold_ref in data and date in data[gold_ref].index:
                df_g = data[gold_ref]; idx_g = df_g.index.get_loc(date)
                if idx_g >= 63:
                    gold_mom3 = df_g.iloc[idx_g]['close'] / df_g.iloc[idx_g-63]['close'] - 1
                    if gold_mom3 > 0.05:
                        cur_gold = w.get('cn_gold', 0)
                        if cur_gold < 0.35:
                            deficit = 0.35 - cur_gold
                            w['cn_gold'] = 0.35
                            bond_take = min(w.get('cn_bond', 0), deficit * 0.5)
                            w['cn_bond'] = max(0, w.get('cn_bond', 0) - bond_take)
                            remaining = deficit - bond_take
                            if remaining > 0:
                                eq_sum = w['os'] + w['cn_eq']
                                if eq_sum > remaining:
                                    w['os'] -= remaining * w['os'] / eq_sum
                                    w['cn_eq'] -= remaining * w['cn_eq'] / eq_sum
                                else:
                                    w['os'] = 0.03; w['cn_eq'] = 0.02
        
        scores_cn = []; scores_os = []
        for c in CN_EQUITY:
            s = eq_mom(date, c, data); 
            if s > -900: scores_cn.append((c, s))
        scores_cn.sort(key=lambda x: -x[1])
        for c in OS_EQ:
            s = os_mom(date, c, data); 
            if s > -900: scores_os.append((c, s))
        scores_os.sort(key=lambda x: -x[1])
        
        selected = []
        n_os = min(3, len(scores_os))
        if n_os > 0: selected += [(c, w['os']/n_os) for c, _ in scores_os[:n_os]]
        n_cn = min(5, len(scores_cn))
        if n_cn > 0: selected += [(c, w['cn_eq']/n_cn) for c, _ in scores_cn[:n_cn]]
        av_g = [c for c in CN_GOLD if c in data and date in data[c].index]
        n_g = min(2, len(av_g))
        if n_g > 0: selected += [(c, w.get('cn_gold',0.05)/n_g) for c in av_g[:n_g]]
        av_b = [c for c in CN_BOND if c in data and date in data[c].index]
        n_b = min(1, len(av_b))
        if n_b > 0: selected += [(c, w.get('cn_bond',0.05)/n_b) for c in av_b[:n_b]]
        
        if not selected: continue
        
        sel_set = set(s[0] for s in selected)
        hv = sum(holdings.get(c,0)*data[c].loc[date]['close']
                for c in holdings if c in data and date in data[c].index)
        tv = cash + hv
        
        for c, sh in list(holdings.items()):
            if c not in sel_set and c in data and date in data[c].index:
                cash += sh * data[c].loc[date]['close'] * (1 - COST)
                trades_by_year[date.year] += 1
                del holdings[c]
        
        hv = sum(holdings.get(c,0)*data[c].loc[date]['close']
                for c in holdings if c in data and date in data[c].index)
        tv = cash + hv
        
        for code, tgt_wt in selected:
            if code not in data or date not in data[code].index: continue
            px = data[code].loc[date]['close']
            tg = tv * tgt_wt; cur = holdings.get(code, 0) * px
            diff = tg - cur
            
            if code in holdings and holdings[code] > 0:
                actual_wt = cur / tv if tv > 0 else 0
                if abs(actual_wt - tgt_wt) / max(tgt_wt, 0.01) < lazy_band:
                    continue
            
            min_trade = tv * min_trade_pct
            if diff > min_trade:
                sh = int(diff / px); cst = sh * px * (1 + COST)
                if cst <= cash: cash -= cst; holdings[code] = holdings.get(code, 0) + sh; trades_by_year[date.year] += 1
            elif diff < -min_trade and holdings.get(code, 0) > 0:
                sh = min(int(-diff / px), holdings[code])
                cash += sh * px * (1 - COST); holdings[code] -= sh; trades_by_year[date.year] += 1
        
        tv2 = cash + sum(holdings.get(c,0)*data[c].loc[date]['close']
                        for c in holdings if c in data and date in data[c].index)
        equity.append({'date': date, 'total': tv2, 'n': len(holdings)})
    
    return pd.DataFrame(equity), trades_by_year

def perf(edf, trades_by_year):
    edf = edf.copy(); edf['date'] = pd.to_datetime(edf['date'])
    ad = pd.date_range(edf['date'].min(), edf['date'].max(), freq='B')
    d = edf.set_index('date').reindex(ad).ffill()
    d['ret'] = d['total'].pct_change()
    ny = (d.index[-1] - d.index[0]).days / 365.25
    tr = d['total'].iloc[-1] / d['total'].iloc[0] - 1
    ar = (1 + tr) ** (1 / ny) - 1
    av = d['ret'].std() * np.sqrt(252)
    dd_val = (d['total'] / d['total'].cummax() - 1).min()
    ann = d['ret'].resample('YE').apply(lambda x: (1+x).prod()-1 if len(x)>0 else 0)
    total_trades = sum(trades_by_year.values())
    return {
        'annual_return': round(ar * 100, 2), 'annual_vol': round(av * 100, 2),
        'sharpe': round((ar - 0.02) / av, 4) if av > 0 else 0,
        'max_drawdown': round(dd_val * 100, 2),
        'neg_years': int((ann < 0).sum()),
        'total_trades': total_trades,
        'trades_per_year': round(total_trades / ny, 0),
    }

def main():
    print("Loading data...")
    data = load_all()
    print(f"  {len(data)} ETFs")
    
    all_d = sorted(set.union(*[set(df.index[df.index>=START]) for df in data.values()]))
    fridays = [d for d in all_d if d.weekday() == 4 and START <= d <= END]
    biweekly = [d for i, d in enumerate(fridays) if i % 2 == 0]
    
    lazy_bands = [0.15, 0.20, 0.25, 0.30, 0.40]
    min_trades = [0.005, 0.01, 0.015, 0.02, 0.03]
    
    results = []
    for lb in lazy_bands:
        for mt in min_trades:
            edf, tby = run_with_bands(data, biweekly, lb, mt)
            p = perf(edf, tby)
            p['lazy_band'] = lb
            p['min_trade'] = mt
            results.append(p)
    
    # Sort by composite: AR * 0.5 + Sharpe * 0.3 - abs(DD) * 0.2 (normalized)
    ars = [r['annual_return'] for r in results]
    shs = [r['sharpe'] for r in results]
    dds = [r['max_drawdown'] for r in results]
    trs = [r['trades_per_year'] for r in results]
    
    ar_n = [(a - min(ars)) / max(1, max(ars)-min(ars)) for a in ars]
    sh_n = [(s - min(shs)) / max(1, max(shs)-min(shs)) for s in shs]
    dd_n = [(d - min(dds)) / max(1, max(dds)-min(dds)) for d in dds]
    tr_n = [1 - (t - min(trs)) / max(1, max(trs)-min(trs)) for t in trs]
    
    for i, r in enumerate(results):
        r['score'] = round(ar_n[i]*0.4 + sh_n[i]*0.3 + dd_n[i]*0.1 + tr_n[i]*0.2, 3)
    
    results.sort(key=lambda r: -r['score'])
    
    print(f"\n{'='*90}")
    print(f"{'Band':>5} {'MinTr':>6} {'AR':>7} {'Sharpe':>8} {'DD':>7} {'NegY':>5} {'Trades':>7} {'T/yr':>6} {'Score':>6}")
    print(f"{'-'*90}")
    for r in results[:15]:
        print(f"{r['lazy_band']:>4.0%} {r['min_trade']:>5.1%} {r['annual_return']:+7.2f}% {r['sharpe']:8.4f} "
              f"{r['max_drawdown']:+7.2f}% {r['neg_years']:>5} {r['total_trades']:>7} {r['trades_per_year']:>5.0f} {r['score']:>6.3f}")
    
    # Current best (20%/1%)
    curr = [r for r in results if r['lazy_band'] == 0.20 and r['min_trade'] == 0.01]
    if curr:
        c = curr[0]
        print(f"\nCurrent (20%/1%): AR={c['annual_return']:+.2f}% Sharpe={c['sharpe']:.4f} DD={c['max_drawdown']:+.2f}% Trades={c['trades_per_year']:.0f}/yr")

    best = results[0]
    print(f"\nBest by composite: band={best['lazy_band']:.0%} min_trade={best['min_trade']:.1%} "
          f"AR={best['annual_return']:+.2f}% Sharpe={best['sharpe']:.4f} DD={best['max_drawdown']:+.2f}% "
          f"Trades={best['trades_per_year']:.0f}/yr")

if __name__ == '__main__':
    main()
