"""
Volatility-adaptive positioning test
No bull/bear judgment - purely based on recent volatility statistics
Target vol scaling: position = base * min(1.0, target_vol / current_vol)
"""
import struct, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd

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
fridays = [d for d in all_d if d.weekday()==4 and START<=d<=END]
biweekly = [d for i, d in enumerate(fridays) if i % 2 == 0]
print(f'  {len(biweekly)} bi-weekly rebalances')

# ---- helpers ----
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

def get_vol_scale(date, data, lookback=21, target_vol=0.15, cap_min=0.30):
    """Calculate vol scaling factor based on recent vol of key ETFs"""
    vols = []
    for c in ['513100.SH', '510300.SH', '518880.SH']:  # Nasdaq, CSI300, Gold as proxies
        if c in data and date in data[c].index:
            df = data[c]; idx = df.index.get_loc(date)
            if idx >= lookback:
                rets = df.iloc[idx-lookback+1:idx+1]['close'].pct_change().dropna()
                if len(rets) > 5:
                    vols.append(rets.std() * np.sqrt(252))
    if not vols: return 1.0
    current_vol = np.mean(vols)  # average vol across proxies
    scale = target_vol / max(current_vol, 1e-10)
    return max(cap_min, min(1.0, scale))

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

def run_with_vol_scale(lookback=21, target_vol=0.15, cap_min=0.30):
    """Vol-adaptive positioning: no gold boost, pure vol scaling"""
    cash = 1_000_000; holdings = {}; tby = defaultdict(int)
    equity = []; peak = 1_000_000
    
    for date in biweekly:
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
        
        # Vol scaling: scale down equity + gold proportionally, excess → cash
        vol_scale = get_vol_scale(date, data, lookback, target_vol, cap_min)
        if vol_scale < 1.0:
            for k in ['os', 'cn_eq', 'cn_gold']:
                w[k] = w.get(k, 0) * vol_scale
            # Add cash weight
            total_invested = sum(w.values())
            w['cash'] = 1.0 - total_invested
        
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
        w_os = w.get('os', 0)
        if w_os > 0:
            n_os = min(3, len(sos))
            if n_os>0: sel += [(c, w_os/n_os) for c,_ in sos[:n_os]]
        w_cn = w.get('cn_eq', 0)
        if w_cn > 0:
            n_cn = min(5, len(scn))
            if n_cn>0: sel += [(c, w_cn/n_cn) for c,_ in scn[:n_cn]]
        w_gold = w.get('cn_gold', 0)
        if w_gold > 0:
            ag = [c for c in CN_GOLD if c in data and date in data[c].index]
            ng = min(2, len(ag))
            if ng>0: sel += [(c, w_gold/ng) for c in ag[:ng]]
        w_bond = w.get('cn_bond', 0)
        if w_bond > 0:
            ab = [c for c in CN_BOND if c in data and date in data[c].index]
            nb = min(1, len(ab))
            if nb>0: sel += [(c, w_bond/nb) for c in ab[:nb]]
        # Cash is implicit - no ETF needed
        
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
        equity.append({'date': date, 'total': tv2, 'vol_scale': vol_scale})
    
    edf = pd.DataFrame(equity); edf['date'] = pd.to_datetime(edf['date'])
    ad = pd.date_range(edf['date'].min(), edf['date'].max(), freq='B')
    d = edf.set_index('date').reindex(ad).ffill(); d['ret'] = d['total'].pct_change()
    ny = (d.index[-1]-d.index[0]).days/365.25
    tr = d['total'].iloc[-1]/d['total'].iloc[0]-1; ar = (1+tr)**(1/ny)-1
    av = d['ret'].std()*np.sqrt(252)
    dd_val = (d['total']/d['total'].cummax()-1).min()
    ann = d['ret'].resample('YE').apply(lambda x:(1+x).prod()-1 if len(x)>0 else 0)
    tt = sum(tby.values())
    avg_vol_scale = float(edf['vol_scale'].mean()) if 'vol_scale' in edf.columns else 1.0
    return {'ar':round(ar*100,2),'vol':round(av*100,2),
            'sh':round((ar-0.02)/av,4) if av>0 else 0,
            'dd':round(dd_val*100,2),'neg':int((ann<0).sum()),
            'trades':tt,'tpy':round(tt/ny,0),
            'annual_returns':{str(y)[:10]:round(float(v)*100,2) for y,v in zip(ann.index, ann.values)},
            'avg_scale': round(avg_vol_scale, 3)}

def main():
    print("\nVol-Adaptive Positioning Test")
    print("="*70)
    print("Target vol scaling: equity exposure = min(1.0, target_vol/current_21d_vol)")
    print("Reduced capital → cash (not gold/bonds)")
    print("No bull/bear regime override - purely vol-driven")
    
    # Grid: lookback x target_vol x cap_min
    lookbacks = [14, 21, 42]
    target_vols = [0.12, 0.15, 0.18]
    cap_mins = [0.20, 0.30, 0.40]
    
    results = []
    for lb in lookbacks:
        for tv in target_vols:
            for cm in cap_mins:
                p = run_with_vol_scale(lb, tv, cm)
                p['lookback'] = lb; p['target_vol'] = tv; p['cap_min'] = cm
                results.append(p)
                print(f"  lb={lb}d tv={tv:.0%} cap={cm:.0%} AR={p['ar']:+.2f}% "
                      f"SH={p['sh']:.4f} DD={p['dd']:+.2f}% T={p['tpy']:.0f}/yr "
                      f"neg={p['neg']} scale={p['avg_scale']:.2f}")
    
    # Score: AR*0.4 + Sharpe*0.3 - abs(DD)*0.15 + low_trades*0.15
    ars = [r['ar'] for r in results]; shs = [r['sh'] for r in results]
    dds = [r['dd'] for r in results]; trs = [r['tpy'] for r in results]
    def nrm(v): return [(x-min(v))/max(1,max(v)-min(v)) for x in v]
    for i,r in enumerate(results):
        r['score'] = round(nrm(ars)[i]*0.4 + nrm(shs)[i]*0.3 + nrm(dds)[i]*0.15 + (1-nrm(trs)[i])*0.15, 3)
    
    results.sort(key=lambda r: -r['score'])
    
    print(f"\n{'lb':>4} {'tv':>5} {'cap':>5} {'AR':>7} {'Vol':>6} {'Sharpe':>8} {'DD':>7} {'Neg':>4} {'T/yr':>6} {'Scale':>6} {'Score':>6}")
    print('-'*75)
    for r in results[:10]:
        print(f"{r['lookback']:>4}d {r['target_vol']:>4.0%} {r['cap_min']:>4.0%} "
              f"{r['ar']:+7.2f}% {r['vol']:5.2f}% {r['sh']:8.4f} {r['dd']:+7.2f}% "
              f"{r['neg']:>4} {r['tpy']:>5.0f} {r['avg_scale']:>6.2f} {r['score']:>6.3f}")
    
    best = results[0]
    print(f"\nBest vol-adaptive: lb={best['lookback']}d tv={best['target_vol']:.0%} cap={best['cap_min']:.0%}")
    print(f"  AR={best['ar']:+.2f}% Sharpe={best['sh']:.4f} DD={best['dd']:+.2f}% Trades={best['tpy']:.0f}/yr", end='')
    print(f" Scale={best['avg_scale']:.2f}")
    print(f"  Annual: {best['annual_returns']}")
    
    print(f"\nBaseline (bi-weekly, no vol scaling): AR=+14.24% Sharpe=1.20 DD=-13.69% Trades=50/yr")

if __name__ == '__main__':
    main()
