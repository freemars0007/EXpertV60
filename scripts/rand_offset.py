"""
Random offset rebalance test — Sharpe stability analysis
Bi-weekly: 20 random offsets | Weekly: 10 random offsets
"""
import struct, warnings, random
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd

warnings.filterwarnings('ignore')
random.seed(42)
np.random.seed(42)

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
ALL = CN_EQUITY + CN_GOLD + CN_BOND + OS_EQ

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

print('Loading...')
data = {}
for c in ALL:
    code, mkt = c.split('.')
    df = load_day(mkt, code)
    if df is not None: data[c] = df
print(f'  {len(data)} ETFs')

all_d = sorted(set.union(*[set(df.index[df.index>=START]) for df in data.values()]))

# ---- helpers (same as fusion) ----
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
    return df.iloc[idx]['close'] > df.iloc[idx-nd+1:idx+1]['close'].mean(), 0

def gold_bull(date, data):
    ref = '518880.SH'
    if ref not in data or date not in data[ref].index: return True
    df = data[ref]; idx = df.index.get_loc(date)
    nd = min(200, idx+1)
    if nd < 60: return True
    return df.iloc[idx]['close'] > df.iloc[idx-nd+1:idx+1]['close'].mean()

def eq_mom(date, code, data):
    if code not in data or date not in data[code].index: return -999
    df = data[code]; idx = df.index.get_loc(date)
    px = df.iloc[idx]['close']; s, nf = 0, 0
    for lag, w in [(21,0.25),(63,0.25),(126,0.30),(252,0.20)]:
        if idx >= lag: s += (px/df.iloc[idx-lag]['close']-1)*w; nf += 1
    return s/max(nf,1)*4 if nf>0 else -999

def os_mom(date, code, data):
    if code not in data or date not in data[code].index: return -999
    df = data[code]; idx = df.index.get_loc(date)
    px = df.iloc[idx]['close']
    if idx < 120: return -999
    m6 = px/df.iloc[idx-126]['close']-1
    m12 = px/df.iloc[idx-252]['close']-1 if idx >= 252 else m6
    return m6*0.6 + m12*0.4

def momentum_adjust(date, data, base_w):
    cn_mom = sum(1 for c in CN_EQUITY[:3] if eq_mom(date,c,data)>0)/3
    os_mom_score = sum(1 for c in ['513100.SH','513500.SH'] if os_mom(date,c,data)>0)/2
    w = dict(base_w)
    dr = max(1e-10, w['os']+w['cn_eq'])
    w['os'] += 0.05*os_mom_score - 0.05*cn_mom
    w['os'] = max(0.05, min(0.80, w['os']))
    w['cn_eq'] = dr - w['os']
    w['cn_gold'] = w.get('cn_gold',0.05); w['cn_bond'] = w.get('cn_bond',0.05)
    return w

def vol_parity(date, data, base_w):
    cn_vols, os_vols = [], []
    for c in CN_EQUITY[:5]:
        if c in data and date in data[c].index:
            df = data[c]; idx = df.index.get_loc(date)
            if idx >= 63:
                rets = df.iloc[idx-62:idx+1]['close'].pct_change().dropna()
                cn_vols.append(rets.std()*np.sqrt(252))
    for c in ['513100.SH','513500.SH']:
        if c in data and date in data[c].index:
            df = data[c]; idx = df.index.get_loc(date)
            if idx >= 63:
                rets = df.iloc[idx-62:idx+1]['close'].pct_change().dropna()
                os_vols.append(rets.std()*np.sqrt(252))
    if not cn_vols or not os_vols: return base_w
    adj = np.clip(np.mean(cn_vols)/max(np.mean(os_vols),1e-10), 0.7, 1.3)
    w = dict(base_w); w['os'] *= adj; w['cn_eq'] *= (2-adj)
    s = w['os']+w['cn_eq']+w.get('cn_gold',0)+w.get('cn_bond',0)
    for k in w: w[k] /= max(s,1e-10)
    return w

def correlation_cb(date, data, base_w, equity_hist):
    if len(equity_hist) < 63: return base_w
    cn_ret, os_ret = [], []
    ref_cn, ref_os = '510300.SH', '513100.SH'
    for d in equity_hist[-63:]:
        if ref_cn in data and d in data[ref_cn].index:
            df = data[ref_cn]; idx = df.index.get_loc(d)
            if idx > 0: cn_ret.append(df.iloc[idx]['close']/df.iloc[idx-1]['close']-1)
        if ref_os in data and d in data[ref_os].index:
            df = data[ref_os]; idx = df.index.get_loc(d)
            if idx > 0: os_ret.append(df.iloc[idx]['close']/df.iloc[idx-1]['close']-1)
    mn = min(len(cn_ret), len(os_ret))
    if mn < 30: return base_w
    corr = np.corrcoef(cn_ret[:mn], os_ret[:mn])[0,1]
    w = dict(base_w)
    if corr > 0.70:
        w['os'] = max(0.05, w['os']-0.06); w['cn_eq'] = max(0.02, w['cn_eq']-0.04)
        w['cn_gold'] = w.get('cn_gold',0.05) + 0.10
    elif corr < -0.10:
        w['os'] = min(0.80, w['os']+0.04); w['cn_eq'] = min(0.40, w['cn_eq']+0.06)
        w['cn_gold'] = max(0.05, w.get('cn_gold',0.05)-0.10)
    s = sum(w.values())
    for k in w: w[k] /= max(s, 1e-10)
    return w

def dd_cb(tv, peak, base_w):
    dd_val = (tv/max(peak,1)-1) if peak>0 else 0
    if dd_val > -0.10: return base_w
    w = dict(base_w); eq = w['os']+w['cn_eq']
    if dd_val < -0.20: w['os']*=0.25; w['cn_eq']*=0.25
    elif dd_val < -0.15: w['os']*=0.50; w['cn_eq']*=0.50
    reduced = eq-(w['os']+w['cn_eq'])
    w['cn_gold'] = w.get('cn_gold',0.05)+reduced*0.70
    w['cn_bond'] = w.get('cn_bond',0.05)+reduced*0.30
    s = sum(w.values())
    for k in w: w[k] /= max(s,1e-10)
    return w

def run_with_offset(rebalance_dates):
    cash = 1_000_000; holdings = {}; tby = defaultdict(int)
    equity = []; peak = 1_000_000
    
    for date in rebalance_dates:
        cn_b, _ = cn_breadth(date, data)
        os_b, _ = os_bull(date, data); g_b = gold_bull(date, data)
        cn_s = 1 if cn_b>0.50 else 0; os_s = 1 if os_b else 0; g_s = 1 if g_b else 0
        base_w = dict(REGIME_MATRIX.get((cn_s,os_s,g_s), REGIME_MATRIX[(0,0,0)]))
        
        dates_so_far = [e['date'] for e in equity[-63:]] if equity else []
        w = momentum_adjust(date, data, base_w)
        w = vol_parity(date, data, w)
        w = correlation_cb(date, data, w, dates_so_far)
        
        tv = cash + sum(holdings.get(c,0)*data[c].loc[date]['close']
                       for c in holdings if c in data and date in data[c].index)
        peak = max(peak, tv)
        w = dd_cb(tv, peak, w)
        
        # Vol scaling
        proxy_vols = []
        for pc in ['513100.SH', '510300.SH', '518880.SH']:
            if pc in data and date in data[pc].index:
                pdf = data[pc]; pidx = pdf.index.get_loc(date)
                if pidx >= 14:
                    prets = pdf.iloc[pidx-13:pidx+1]['close'].pct_change().dropna()
                    if len(prets) > 5: proxy_vols.append(prets.std() * np.sqrt(252))
        if proxy_vols:
            cv = np.mean(proxy_vols)
            vol_scale = max(0.20, min(1.0, 0.18 / max(cv, 1e-10)))
            if vol_scale < 1.0:
                for k in ['os', 'cn_eq', 'cn_gold']:
                    w[k] = w.get(k, 0) * vol_scale
                w['cash'] = 1.0 - sum(w.values())
        
        if g_b and (cn_s==0 or os_s==0):
            gr = '518880.SH'
            if gr in data and date in data[gr].index:
                dg = data[gr]; ig = dg.index.get_loc(date)
                if ig>=63 and dg.iloc[ig]['close']/dg.iloc[ig-63]['close']-1 > 0.05:
                    cg = w.get('cn_gold',0)
                    if cg < 0.35:
                        w['cn_gold'] = 0.35
                        bt = min(w.get('cn_bond',0), 0.025)
                        w['cn_bond'] = max(0, w.get('cn_bond',0)-bt)
                        r = 0.35 - cg - bt
                        if r > 0:
                            es = w['os']+w['cn_eq']
                            if es > r: w['os']-=r*w['os']/es; w['cn_eq']-=r*w['cn_eq']/es
        
        scn, sos = [], []
        for c in CN_EQUITY:
            s = eq_mom(date,c,data)
            if s>-900: scn.append((c,s))
        scn.sort(key=lambda x:-x[1])
        for c in OS_EQ:
            s = os_mom(date,c,data)
            if s>-900: sos.append((c,s))
        sos.sort(key=lambda x:-x[1])
        
        sel = []
        if w.get('os',0) > 0:
            n_os = min(3, len(sos))
            if n_os>0: sel += [(c, w['os']/n_os) for c,_ in sos[:n_os]]
        if w.get('cn_eq',0) > 0:
            n_cn = min(5, len(scn))
            if n_cn>0: sel += [(c, w['cn_eq']/n_cn) for c,_ in scn[:n_cn]]
        if w.get('cn_gold',0) > 0:
            ag = [c for c in CN_GOLD if c in data and date in data[c].index]
            ng = min(2, len(ag))
            if ng>0: sel += [(c, w['cn_gold']/ng) for c in ag[:ng]]
        if w.get('cn_bond',0) > 0:
            ab = [c for c in CN_BOND if c in data and date in data[c].index]
            nb = min(1, len(ab))
            if nb>0: sel += [(c, w['cn_bond']/nb) for c in ab[:nb]]
        
        if not sel: continue
        
        ss = set(s[0] for s in sel)
        hv = sum(holdings.get(c,0)*data[c].loc[date]['close']
                for c in holdings if c in data and date in data[c].index)
        tv = cash + hv
        
        for c, sh in list(holdings.items()):
            if c not in ss and c in data and date in data[c].index:
                cash += sh*data[c].loc[date]['close']*(1-COST)
                tby[date.year] += 1
                del holdings[c]
        
        hv = sum(holdings.get(c,0)*data[c].loc[date]['close']
                for c in holdings if c in data and date in data[c].index)
        tv = cash + hv
        
        for code, tgt_wt in sel:
            if code not in data or date not in data[code].index: continue
            px = data[code].loc[date]['close']
            tg = tv*tgt_wt; cur = holdings.get(code,0)*px; diff = tg-cur
            if code in holdings and holdings[code] > 0:
                aw = cur/tv if tv>0 else 0
                if abs(aw-tgt_wt)/max(tgt_wt,0.01) < 0.15: continue
            mt = tv*0.03
            if diff > mt:
                sh = int(diff/px); cst = sh*px*(1+COST)
                if cst <= cash: cash-=cst; holdings[code]=holdings.get(code,0)+sh; tby[date.year]+=1
            elif diff < -mt and holdings.get(code,0)>0:
                sh = min(int(-diff/px), holdings[code])
                cash += sh*px*(1-COST); holdings[code]-=sh; tby[date.year]+=1
        
        tv2 = cash + sum(holdings.get(c,0)*data[c].loc[date]['close']
                        for c in holdings if c in data and date in data[c].index)
        equity.append({'date': date, 'total': tv2})
    
    edf = pd.DataFrame(equity); edf['date'] = pd.to_datetime(edf['date'])
    if len(edf) < 10: return {'sharpe': 0, 'ar': 0}
    ad = pd.date_range(edf['date'].min(), edf['date'].max(), freq='B')
    d = edf.set_index('date').reindex(ad).ffill(); d['ret'] = d['total'].pct_change()
    ny = (d.index[-1]-d.index[0]).days/365.25
    tr = d['total'].iloc[-1]/d['total'].iloc[0]-1; ar = (1+tr)**(1/ny)-1
    av = d['ret'].std()*np.sqrt(252)
    return {'sharpe': round((ar-0.02)/av,4) if av>0 else 0, 'ar': round(ar*100,2), 'n_reb': len(rebalance_dates)}

def main():
    # Generate rebalance schedules with random offsets
    bi_weekly_sharpes = []
    weekly_sharpes = []
    
    print("Bi-weekly random offset tests (20 runs)...")
    for run in range(20):
        # Random offset: 0-9 days (since we use every-other-week, offset can be 0-9)
        offset = random.randint(0, 9)
        rebalance_dates = []
        for i, d in enumerate(all_d):
            if (i + offset) % 10 == 0:  # every ~2 weeks
                if START <= d <= END:
                    rebalance_dates.append(d)
        r = run_with_offset(rebalance_dates)
        bi_weekly_sharpes.append(r['sharpe'])
        print(f"  run {run+1:2d}: offset={offset} rebalances={r['n_reb']} Sharpe={r['sharpe']:.4f} AR={r['ar']:+.2f}%")
    
    print("\nWeekly random offset tests (10 runs)...")
    for run in range(10):
        offset = random.randint(0, 4)
        rebalance_dates = []
        for i, d in enumerate(all_d):
            if (i + offset) % 5 == 0:
                if START <= d <= END:
                    rebalance_dates.append(d)
        r = run_with_offset(rebalance_dates)
        weekly_sharpes.append(r['sharpe'])
        print(f"  run {run+1:2d}: offset={offset} rebalances={r['n_reb']} Sharpe={r['sharpe']:.4f} AR={r['ar']:+.2f}%")
    
    print(f"\n{'='*60}")
    print(f"SHARPE STABILITY ANALYSIS")
    print(f"{'='*60}")
    print(f"\nBi-weekly (20 runs):")
    print(f"  Mean Sharpe:   {np.mean(bi_weekly_sharpes):.4f}")
    print(f"  Std Sharpe:    {np.std(bi_weekly_sharpes):.4f}")
    print(f"  Min Sharpe:    {np.min(bi_weekly_sharpes):.4f}")
    print(f"  Max Sharpe:    {np.max(bi_weekly_sharpes):.4f}")
    print(f"  Range:         [{np.min(bi_weekly_sharpes):.4f}, {np.max(bi_weekly_sharpes):.4f}]")
    
    print(f"\nWeekly (10 runs):")
    print(f"  Mean Sharpe:   {np.mean(weekly_sharpes):.4f}")
    print(f"  Std Sharpe:    {np.std(weekly_sharpes):.4f}")
    print(f"  Min Sharpe:    {np.min(weekly_sharpes):.4f}")
    print(f"  Max Sharpe:    {np.max(weekly_sharpes):.4f}")
    print(f"  Range:         [{np.min(weekly_sharpes):.4f}, {np.max(weekly_sharpes):.4f}]")
    
    print(f"\n{'='*60}")
    print(f"VERDICT")
    print(f"{'='*60}")
    
    bi_std = np.std(bi_weekly_sharpes)
    w_std = np.std(weekly_sharpes)
    bi_min = np.min(bi_weekly_sharpes)
    w_mean = np.mean(weekly_sharpes)
    
    print(f"Bi-weekly Sharpe std: {bi_std:.4f} vs Weekly: {w_std:.4f}")
    print(f"Bi-weekly min Sharpe: {bi_min:.4f} vs Weekly mean: {w_mean:.4f}")
    
    if bi_min > w_mean:
        print("\nPASS: Bi-weekly's WORST run beats Weekly's AVERAGE.")
        print("     Bi-weekly superiority is ROBUST, not luck-dependent.")
    elif bi_std < w_std * 0.8:
        print(f"\nPASS: Bi-weekly Sharpe is MORE stable (std={bi_std:.4f} vs {w_std:.4f}).")
        print("     Bi-weekly superiority is NOT driven by lucky offset picks.")
    else:
        print(f"\nWARNING: Bi-weekly Sharpe is LESS stable (std={bi_std:.4f} vs {w_std:.4f}).")
        print("     Bi-weekly's good result may be offset-dependent. Consider weekly.")

if __name__ == '__main__':
    main()
