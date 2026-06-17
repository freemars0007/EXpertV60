# p2_vol_sentiment.py - P2: low volatility = bullish confidence
import struct, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
VIPDOC = Path('D:/tools/hlzq/vipdoc')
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
    (1,1,1): {'os':0.45,'cn_eq':0.25,'cn_gold':0.25,'cn_bond':0.05},
    (1,1,0): {'os':0.55,'cn_eq':0.25,'cn_gold':0.10,'cn_bond':0.10},
    (1,0,1): {'os':0.15,'cn_eq':0.40,'cn_gold':0.40,'cn_bond':0.05},
    (1,0,0): {'os':0.10,'cn_eq':0.40,'cn_gold':0.30,'cn_bond':0.20},
    (0,1,1): {'os':0.40,'cn_eq':0.05,'cn_gold':0.50,'cn_bond':0.05},
    (0,1,0): {'os':0.45,'cn_eq':0.05,'cn_gold':0.35,'cn_bond':0.15},
    (0,0,1): {'os':0.05,'cn_eq':0.05,'cn_gold':0.80,'cn_bond':0.10},
    (0,0,0): {'os':0.05,'cn_eq':0.02,'cn_gold':0.35,'cn_bond':0.58},
}

# CN bull states (for P2 activation)
CN_BULL_KEYS = {(1,1,1),(1,1,0),(1,0,1),(1,0,0)}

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

print('Loading 32 ETFs...')
data = {}
for c in ALL:
    code, mkt = c.split('.')
    df = load_day(mkt, code)
    if df is not None: data[c] = df
print(f'  Loaded {len(data)} ETFs')

all_d = sorted(set.union(*[set(df.index[df.index>=START]) for df in data.values()]))
weekly = [d for d in all_d if d.weekday()==4 and START<=d<=END]

# Lightweight inline vol percentile computation
# Use a single pre-loaded reference series for memory efficiency
_VOL_CACHE = {}

def get_cn_vol_pct(window_days):
    """Lazy-load vol percentiles"""
    key = str(window_days)
    if key in _VOL_CACHE:
        return _VOL_CACHE[key]
    
    ref = '510300.SH'
    if ref not in data: _VOL_CACHE[key] = {}; return {}
    df = data[ref]
    result = {}
    for date in weekly:
        if date not in df.index: continue
        idx = df.index.get_loc(date)
        if idx < 42: result[date] = 50.0; continue
        
        cur_ret = df.iloc[idx-20:idx+1]['close'].pct_change().dropna()
        cur_vol = cur_ret.std() * np.sqrt(252) if len(cur_ret)>5 else 0.30
        
        hist_vols = []
        w = min(idx, window_days)
        for i in range(21, w, 21):
            s = idx - i
            if s >= 20:
                r = df.iloc[s-20:s+1]['close'].pct_change().dropna()
                if len(r) > 10: hist_vols.append(r.std() * np.sqrt(252))
        
        if len(hist_vols) < 5: result[date] = 50.0
        else: result[date] = sum(1 for v in hist_vols if v < cur_vol) / len(hist_vols) * 100
    
    _VOL_CACHE[key] = result
    return result

# ============ Signal Functions ============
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
    return abv/max(tot,1), tot>0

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
    for lag, w in [(21,0.30), (63,0.30), (126,0.25), (252,0.15)]:
        if idx >= lag: s += (px/df.iloc[idx-lag]['close']-1)*w; nf += 1
    return s/max(nf,1)*4 if nf>0 else -999

def os_score(date, code, data):
    if code not in data or date not in data[code].index: return -999
    df = data[code]; idx = df.index.get_loc(date)
    px = df.iloc[idx]['close']
    if idx < 120: return -999
    m6 = px/df.iloc[idx-126]['close']-1
    m12 = px/df.iloc[idx-252]['close']-1 if idx >= 252 else m6
    base = m6*0.6 + m12*0.4
    if idx >= 220:
        ma220 = df.iloc[idx-219:idx+1]['close'].mean()
        bias = px/ma220 - 1
        if bias < -0.10:
            rev = -bias
            rev_w = min(max(0, 0.05-m6)/0.05, 1.0)
            return base*(1-rev_w*0.3) + rev*rev_w*0.5
    return base

def momentum_adjust(date, data, base_w):
    cn_mom = sum(1 for c in CN_EQUITY[:3] if eq_mom(date,c,data)>0)/3
    def os_basic(d,c,dd):
        if c not in dd or d not in dd[c].index: return -999
        df = dd[c]; idx = df.index.get_loc(d); px = df.iloc[idx]['close']
        if idx < 120: return -999
        m6 = px/df.iloc[idx-126]['close']-1
        m12 = px/df.iloc[idx-252]['close']-1 if idx>=252 else m6
        return m6*0.6+m12*0.4
    os_mom_score = sum(1 for c in ['513100.SH','513500.SH'] if os_basic(date,c,data)>0)/2
    w = dict(base_w); dr = max(1e-10, w['os']+w['cn_eq'])
    w['os'] += 0.05*os_mom_score - 0.05*cn_mom
    w['os'] = max(0.05, min(0.80, w['os']))
    w['cn_eq'] = dr - w['os']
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
    for d in equity_hist[-63:]:
        for ref, lst in [('510300.SH', cn_ret), ('513100.SH', os_ret)]:
            if ref in data and d in data[ref].index:
                df = data[ref]; idx = df.index.get_loc(d)
                if idx > 0: lst.append(df.iloc[idx]['close']/df.iloc[idx-1]['close']-1)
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

def run_p2(window_days, pct_threshold, boost_amount, mode='binary'):
    vol_pcts = get_cn_vol_pct(window_days)
    cash = 1_000_000; holdings = {}; tby = defaultdict(int)
    equity = []; peak = 1_000_000

    for date in weekly:
        cn_b, _ = cn_breadth(date, data)
        os_b, _ = os_bull(date, data); g_b = gold_bull(date, data)
        cn_s = 1 if cn_b>0.50 else 0
        if cn_s == 0 and cn_b > 0.30:
            past_8w = [e['cn_b'] for e in equity[-8:] if 'cn_b' in e]
            if past_8w and any(p < 0.15 for p in past_8w):
                if cn_b - min(past_8w) > 0.15: cn_s = 1
        os_s = 1 if os_b else 0; g_s = 1 if g_b else 0
        base_w = dict(REGIME_MATRIX.get((cn_s,os_s,g_s), REGIME_MATRIX[(0,0,0)]))

        dates_so_far = [e['date'] for e in equity[-63:]] if equity else []
        w = momentum_adjust(date, data, base_w)
        w = vol_parity(date, data, w)
        w = correlation_cb(date, data, w, dates_so_far)

        # === P2: Volatility sentiment ===
        vp = vol_pcts.get(date, 50)
        if (cn_s, os_s, g_s) in CN_BULL_KEYS and vp < pct_threshold:
            if mode == 'binary':
                take_from = w.get('cn_bond', 0)
                available = min(take_from, boost_amount)
                if available > 0:
                    w['cn_bond'] = max(0, take_from - available)
                    w['cn_eq'] = w.get('cn_eq', 0) + available
            else:  # continuous
                mult = 1.0 + max(0, (pct_threshold - vp) / pct_threshold * boost_amount)
                old_cn = w['cn_eq']
                w['cn_eq'] *= mult
                diff = w['cn_eq'] - old_cn
                w['cn_bond'] = max(0, w.get('cn_bond', 0) - diff)
            s = sum(w.values())
            for k in w: w[k] /= max(s, 1e-10)

        tvv = cash + sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
        peak = max(peak, tvv); w = dd_cb(tvv, peak, w)

        proxy_vols = []
        for pc in ['513100.SH', '510300.SH', '518880.SH']:
            if pc in data and date in data[pc].index:
                pdf = data[pc]; pidx = pdf.index.get_loc(date)
                if pidx >= 14:
                    prets = pdf.iloc[pidx-13:pidx+1]['close'].pct_change().dropna()
                    if len(prets)>5: proxy_vols.append(prets.std()*np.sqrt(252))
        if proxy_vols:
            cv = np.mean(proxy_vols)
            vol_scale = max(0.20, min(1.0, 0.20/max(cv,1e-10)))
            if vol_scale < 1.0:
                for k in ['os','cn_eq','cn_gold']: w[k] = w.get(k,0)*vol_scale

        if g_b and (cn_s == 0 or os_s == 0):
            gold_mom3 = 0
            gold_ref = '518880.SH'
            if gold_ref in data and date in data[gold_ref].index:
                df_g = data[gold_ref]; idx_g = df_g.index.get_loc(date)
                if idx_g >= 63:
                    gold_mom3 = df_g.iloc[idx_g]['close'] / df_g.iloc[idx_g-63]['close'] - 1
            if gold_mom3 > 0.05:
                gold_min = 0.35
                cur_gold = w.get('cn_gold', 0)
                if cur_gold < gold_min:
                    deficit = gold_min - cur_gold
                    w['cn_gold'] = gold_min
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

        scn, sos = [], []
        for c in CN_EQUITY:
            s = eq_mom(date,c,data)
            if s>-900: scn.append((c,s))
        scn.sort(key=lambda x:-x[1])
        for c in OS_EQ:
            s = os_score(date,c,data)
            if s>-900: sos.append((c,s))
        sos.sort(key=lambda x:-x[1])

        sel = []
        if w.get('os',0)>0:
            n_os = min(3, len(sos))
            if n_os>0: sel += [(c, w['os']/n_os) for c,_ in sos[:n_os]]
        if w.get('cn_eq',0)>0:
            n_cn = min(5, len(scn))
            if n_cn>0: sel += [(c, w['cn_eq']/n_cn) for c,_ in scn[:n_cn]]
        if w.get('cn_gold',0)>0:
            ag = [c for c in CN_GOLD if c in data and date in data[c].index]
            ng = min(2, len(ag))
            if ng>0: sel += [(c, w['cn_gold']/ng) for c in ag[:ng]]
        if w.get('cn_bond',0)>0:
            ab = [c for c in CN_BOND if c in data and date in data[c].index]
            nb = min(1, len(ab))
            if nb>0: sel += [(c, w['cn_bond']/nb) for c in ab[:nb]]

        if not sel: continue

        ss = set(s[0] for s in sel)
        hv = sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
        tv = cash + hv

        for c, sh in list(holdings.items()):
            if c not in ss and c in data and date in data[c].index:
                cash += sh*data[c].loc[date]['close']*(1-COST); tby[date.year]+=1; del holdings[c]

        hv = sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
        tv = cash + hv

        for code, tgt_wt in sel:
            if code not in data or date not in data[code].index: continue
            px = data[code].loc[date]['close']
            tg = tv*tgt_wt; cur = holdings.get(code,0)*px; diff = tg-cur
            if code in holdings and holdings[code] > 0:
                aw = cur/tv if tv>0 else 0
                if abs(aw-tgt_wt)/max(tgt_wt,0.01) < 0.20: continue
            mt = tv*0.04
            if diff > mt:
                sh = int(diff/px); cst = sh*px*(1+COST)
                if cst <= cash: cash-=cst; holdings[code]=holdings.get(code,0)+sh; tby[date.year]+=1
            elif diff < -mt and holdings.get(code,0)>0:
                sh = min(int(-diff/px), holdings[code])
                cash += sh*px*(1-COST); holdings[code]-=sh; tby[date.year]+=1

        tv2 = cash + sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
        equity.append({'date': date, 'total': tv2, 'cn_b': cn_b})

    edf = pd.DataFrame(equity); edf['date'] = pd.to_datetime(edf['date'])
    if len(edf) < 10: return {}
    ad = pd.date_range(edf['date'].min(), edf['date'].max(), freq='B')
    d = edf.set_index('date').reindex(ad).ffill(); d['ret'] = d['total'].pct_change()
    ny = (d.index[-1]-d.index[0]).days/365.25
    tr = d['total'].iloc[-1]/d['total'].iloc[0]-1; ar = (1+tr)**(1/ny)-1
    av = d['ret'].std()*np.sqrt(252)
    dd_val = (d['total']/d['total'].cummax()-1).min()
    ann = d['ret'].resample('YE').apply(lambda x:(1+x).prod()-1 if len(x)>0 else 0)
    tt = sum(tby.values())
    r19=r20=r25=0
    for y,v in zip(ann.index, ann.values):
        ys=str(y)[:4]
        if ys=='2019': r19=round(float(v)*100,2)
        if ys=='2020': r20=round(float(v)*100,2)
        if ys=='2025': r25=round(float(v)*100,2)
    return {'ar':round(ar*100,2),'sh':round((ar-0.02)/av,4) if av>0 else 0,
            'dd':round(dd_val*100,2),'neg':int((ann<0).sum()),
            'tpy':round(tt/ny,0),'r19':r19,'r20':r20,'r25':r25}

# ============ Grid ============
windows = [63, 126, 252]
pcts = [20, 25, 30, 35]
boosts = [0.03, 0.05, 0.07]
modes = ['binary', 'continuous']

results = []
for wd in windows:
    for pt in pcts:
        for ba in boosts:
            for md in modes:
                p = run_p2(window_days=wd, pct_threshold=pt, boost_amount=ba, mode=md)
                p['wd'] = wd; p['pt'] = pt; p['ba'] = ba; p['md'] = md
                results.append(p)
                print(f"win={wd}d pct<{pt}% boost={ba}% {md:10s} -> AR={p['ar']:+.2f}% SH={p['sh']:.4f} DD={p['dd']:+.2f}% 19={p['r19']:+.2f}% 25={p['r25']:+.2f}%")

ars=[r['ar'] for r in results]; shs=[r['sh'] for r in results]; dds=[r['dd'] for r in results]
def nrm(v): return [(x-min(v))/max(1,max(v)-min(v)) for x in v]
for i,r in enumerate(results):
    r['score'] = round(nrm(ars)[i]*0.25 + nrm(shs)[i]*0.20 + (1-nrm(dds)[i])*0.15 +
                       (1-r['neg']/8)*0.15 + nrm([x['r19'] for x in results])[i]*0.10 +
                       nrm([x['r25'] for x in results])[i]*0.10 + 0.05*nrm([-x['tpy'] for x in results])[i], 3)

results.sort(key=lambda r:-r['score'])
print(f"\n{'Win':>5} {'Pct<':>5} {'Boost':>6} {'Mode':>10} {'AR':>7} {'Sharpe':>8} {'DD':>7} {'Neg':>4} {'2019':>7} {'2025':>7} {'Score':>6}")
print('-'*82)
for r in results[:12]:
    print(f"{r['wd']:>5}d {r['pt']:>4}% {r['ba']:>5.0%} {r['md']:>10} {r['ar']:+7.2f}% {r['sh']:8.4f} {r['dd']:+7.2f}% {r['neg']:>4} {r['r19']:+7.2f}% {r['r25']:+7.2f}% {r['score']:>6.3f}")

best = results[0]
print(f"\nBest: window={best['wd']}d pct<{best['pt']}% boost={best['ba']:.0%} mode={best['md']}")
print(f"  AR={best['ar']:+.2f}% Sharpe={best['sh']:.4f} DD={best['dd']:+.2f}% (cf baseline 13.23%/1.12/-10.45%)")
print(f"  2019={best['r19']:+.2f}% 2020={best['r20']:+.2f}% 2025={best['r25']:+.2f}%")
