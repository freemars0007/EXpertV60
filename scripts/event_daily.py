"""
Daily event-driven rebalance: 每天检查, 仅在触发条件满足时调仓
条件: 体制变换 / 波动率飙升 / 权重偏离 / 最大静默期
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

all_d = sorted(set.union(*[set(df.index[df.index>=START]) for df in data.values()]))
daily = [d for d in all_d if START <= d <= END]
biweekly = [d for i, d in enumerate(daily) if d.weekday()==4 and i%2==0]

# Helpers (same as fusion)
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

def get_sel(date, data, w):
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
    n_os = min(3, len(sos))
    if n_os>0: sel += [(c, w['os']/n_os) for c,_ in sos[:n_os]]
    n_cn = min(5, len(scn))
    if n_cn>0: sel += [(c, w['cn_eq']/n_cn) for c,_ in scn[:n_cn]]
    ag = [c for c in CN_GOLD if c in data and date in data[c].index]
    ng = min(2, len(ag))
    if ng>0: sel += [(c, w.get('cn_gold',0.05)/ng) for c in ag[:ng]]
    ab = [c for c in CN_BOND if c in data and date in data[c].index]
    nb = min(1, len(ab))
    if nb>0: sel += [(c, w.get('cn_bond',0.05)/nb) for c in ab[:nb]]
    return sel

def get_os_hv(date, data):
    """纳指63日HV"""
    ref = '513100.SH'
    if ref not in data or date not in data[ref].index: return 0
    df = data[ref]; idx = df.index.get_loc(date)
    if idx < 63: return 0
    rets = df.iloc[idx-62:idx+1]['close'].pct_change().dropna()
    return float(rets.std() * np.sqrt(252))

def execute_trade(date, data, selected, holdings, cash, tby):
    ss = set(s[0] for s in selected)
    hv = sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
    tv = cash + hv
    
    for c, sh in list(holdings.items()):
        if c not in ss and c in data and date in data[c].index:
            cash += sh*data[c].loc[date]['close']*(1-COST)
            tby[date.year] += 1
            del holdings[c]
    
    hv = sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
    tv = cash + hv
    
    for code, tgt_wt in selected:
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
    
    return cash

def run_event_driven(hv_threshold, max_silence):
    cash = 1_000_000; holdings = {}; tby = defaultdict(int)
    equity = []; peak = 1_000_000
    last_regime = None; last_rebalance_idx = -100; last_hv = 0
    prev_sel_set = set()
    
    for idx, date in enumerate(daily):
        # Check regime
        cn_b, _ = cn_breadth(date, data)
        os_b, _ = os_bull(date, data); g_b = gold_bull(date, data)
        cn_s = 1 if cn_b>0.50 else 0; os_s = 1 if os_b else 0; g_s = 1 if g_b else 0
        current_regime = (cn_s, os_s, g_s)
        
        # Check volatility
        current_hv = get_os_hv(date, data)
        vol_spike = (current_hv > hv_threshold) if current_hv > 0 else False
        
        # Check if regime changed
        regime_changed = (last_regime is not None and current_regime != last_regime)
        
        # Check max silence
        max_silence_reached = (idx - last_rebalance_idx) >= max_silence
        
        # Record daily equity
        if idx > 0:
            tv = cash + sum(holdings.get(c,0)*data[c].loc[date]['close'] 
                          for c in holdings if c in data and date in data[c].index)
            peak = max(peak, tv)
            equity.append({'date': date, 'total': tv})
        
        # Trigger rebalance?
        should_rebalance = regime_changed or vol_spike or max_silence_reached
        
        # Also check weight drift
        if not should_rebalance and holdings:
            tv = cash + sum(holdings.get(c,0)*data[c].loc[date]['close']
                          for c in holdings if c in data and date in data[c].index)
            for c, sh in holdings.items():
                if c in data and date in data[c].index:
                    actual_wt = sh * data[c].loc[date]['close'] / tv if tv > 0 else 0
                    # rough check: if any holding drifted significantly
                    if actual_wt > 0.25:  # single position >25% → rebalance
                        should_rebalance = True
                        break
        
        if not should_rebalance:
            continue
        
        # Execute full rebalance
        base_w = dict(REGIME_MATRIX.get(current_regime, REGIME_MATRIX[(0,0,0)]))
        dates_so_far = [e['date'] for e in equity[-63:]] if equity else []
        w = momentum_adjust(date, data, base_w)
        w = vol_parity(date, data, w)
        w = correlation_cb(date, data, w, dates_so_far)
        
        tv = cash + sum(holdings.get(c,0)*data[c].loc[date]['close']
                       for c in holdings if c in data and date in data[c].index)
        peak = max(peak, tv)
        w = dd_cb(tv, peak, w)
        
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
                            else: w['os']=0.03; w['cn_eq']=0.02
        
        sel = get_sel(date, data, w)
        if sel:
            cash = execute_trade(date, data, sel, holdings, cash, tby)
        
        last_regime = current_regime
        last_rebalance_idx = idx
        last_hv = current_hv
    
    # Final equity record
    if equity:
        edf = pd.DataFrame(equity); edf['date'] = pd.to_datetime(edf['date'])
        ad = pd.date_range(edf['date'].min(), edf['date'].max(), freq='B')
        d = edf.set_index('date').reindex(ad).ffill(); d['ret'] = d['total'].pct_change()
        ny = (d.index[-1]-d.index[0]).days/365.25
        tr = d['total'].iloc[-1]/d['total'].iloc[0]-1; ar = (1+tr)**(1/ny)-1
        av = d['ret'].std()*np.sqrt(252)
        dd_val = (d['total']/d['total'].cummax()-1).min()
        ann = d['ret'].resample('YE').apply(lambda x:(1+x).prod()-1 if len(x)>0 else 0)
        tt = sum(tby.values())
        return {'ar':round(ar*100,2),'vol':round(av*100,2),
                'sh':round((ar-0.02)/av,4) if av>0 else 0,
                'dd':round(dd_val*100,2),'neg':int((ann<0).sum()),
                'trades':tt,'tpy':round(tt/ny,0)}
    return {}

def main():
    print(f"Daily trading days: {len(daily)}")
    
    # Grid: hv_threshold x max_silence
    hvs = [0.20, 0.25, 0.30, 0.35]
    silences = [5, 10, 14, 21]
    
    results = []
    for hv in hvs:
        for ms in silences:
            p = run_event_driven(hv, ms)
            if p:
                p['hv'] = hv; p['silence'] = ms
                results.append(p)
                print(f"  hv={hv:.0%} silence={ms}d AR={p['ar']:+.2f}% SH={p['sh']:.4f} DD={p['dd']:+.2f}% T={p['tpy']:.0f}/yr neg={p['neg']}")
    
    # Score
    ars = [r['ar'] for r in results]; shs = [r['sh'] for r in results]
    dds = [r['dd'] for r in results]; trs = [r['tpy'] for r in results]
    def norm(vals): return [(v-min(vals))/max(1, max(vals)-min(vals)) for v in vals]
    ar_n, sh_n, dd_n = norm(ars), norm(shs), norm(dds)
    tr_n = [1-(t-min(trs))/max(1, max(trs)-min(trs)) for t in trs]
    for i, r in enumerate(results):
        r['score'] = round(ar_n[i]*0.4 + sh_n[i]*0.3 + dd_n[i]*0.1 + tr_n[i]*0.2, 3)
    
    results.sort(key=lambda r: -r['score'])
    
    print(f"\n{'='*85}")
    print("EVENT-DRIVEN DAILY GRID")
    print(f"{'='*85}")
    print(f"{'HV':>5} {'Sil':>5} {'AR':>7} {'Vol':>6} {'Sharpe':>8} {'DD':>7} {'Neg':>4} {'Trades':>7} {'T/yr':>6} {'Score':>6}")
    print('-'*85)
    for r in results:
        print(f"{r['hv']:>4.0%} {r['silence']:>4}d {r['ar']:+7.2f}% {r['vol']:5.2f}% "
              f"{r['sh']:8.4f} {r['dd']:+7.2f}% {r['neg']:>4} {r['trades']:>7} {r['tpy']:>5.0f} {r['score']:>6.3f}")
    
    if results:
        best = results[0]
        print(f"\nBest event-driven: hv={best['hv']:.0%} silence={best['silence']}d "
              f"AR={best['ar']:+.2f}% Sharpe={best['sh']:.4f} DD={best['dd']:+.2f}% Trades={best['tpy']:.0f}/yr")
    print(f"Bi-weekly current: AR=+14.24% Sharpe=1.20 DD=-13.69% Trades=50/yr")

if __name__ == '__main__':
    main()
