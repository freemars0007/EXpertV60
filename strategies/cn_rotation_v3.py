"""
V60 CN-Rotation Strategy v3
核心改进: 截面rank归一化 + 体制自适应权重 + 强化防御
"""
import struct, json, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

VIPDOC = Path("D:/tools/hlzq/vipdoc")
OUT_DIR = Path("D:/EXpertbuddy/output")
START_DATE = pd.Timestamp('2018-01-01')  # 2017年ETF太少
END_DATE = pd.Timestamp('2025-12-31')

MIN_HOLDINGS, MAX_HOLDINGS = 8, 12
COMMISSION, SLIPPAGE = 0.0002, 0.0013
COST = COMMISSION + SLIPPAGE
COOLDOWN_WEEKS = 1
MIN_DATA = 60

# 基础因子权重 (四因子)
BASE_W = {'trend_quality': 0.35, 'roc_120': 0.30, 'parkinson_vol_inv': 0.20, 'ma_resonance': 0.15}

# 体制 → 权重调整
REGIME_W_ADJ = {
    'super_bull': {'trend_quality': 0.15, 'roc_120': 0.55, 'parkinson_vol_inv': 0.10, 'ma_resonance': 0.20},
    'bull':       {'trend_quality': 0.25, 'roc_120': 0.40, 'parkinson_vol_inv': 0.15, 'ma_resonance': 0.20},
    'neutral':    {'trend_quality': 0.35, 'roc_120': 0.30, 'parkinson_vol_inv': 0.20, 'ma_resonance': 0.15},
    'bear':       {'trend_quality': 0.40, 'roc_120': 0.10, 'parkinson_vol_inv': 0.35, 'ma_resonance': 0.15},
    'crisis':     {'trend_quality': 0.15, 'roc_120': 0.05, 'parkinson_vol_inv': 0.50, 'ma_resonance': 0.30},
}

# 防御阈值 (调低以增加参与度)
MOM_BREADTH_DEFENSE = 0.15   # 正动量占比<15% → 防御 (放宽)
MOM_BREADTH_EXIT = 0.35
MOM_BREADTH_CRISIS = 0.05

CAT_MAP = {
    '510300.SH':'A股宽基','510500.SH':'A股宽基','159915.SZ':'A股宽基','510050.SH':'A股宽基','159919.SZ':'A股宽基',
    '512880.SH':'A股行业','512690.SH':'A股行业','512100.SH':'A股行业','512010.SH':'A股行业','512480.SH':'A股行业',
    '512800.SH':'A股行业','512660.SH':'A股行业','512720.SH':'A股行业','512170.SH':'A股行业','512890.SH':'A股行业',
    '159995.SZ':'A股行业','512580.SH':'A股行业',
    '518880.SH':'黄金商品','518800.SH':'黄金商品','159934.SZ':'黄金商品','159937.SZ':'黄金商品','518600.SH':'黄金商品',
    '511010.SH':'债券','511260.SH':'债券','511220.SH':'债券','511380.SH':'债券',
}

# 类别持仓上限
CAT_MAX = {'A股宽基': 0.6, 'A股行业': 0.7, '黄金商品': 0.3, '债券': 1.0}

def load_day_file(mkt, code):
    pfx = 'sh' if mkt == 'SH' else 'sz'
    fpath = VIPDOC / mkt.lower() / 'lday' / f'{pfx}{code}.day'
    if not fpath.exists(): return None
    try:
        raw = fpath.read_bytes(); n = len(raw)//32
        data = []
        for i in range(n):
            vals = struct.unpack('8I', raw[i*32:(i+1)*32])
            if vals[0] < 19000000: continue
            y,m,d = vals[0]//10000, (vals[0]//100)%100, vals[0]%100
            data.append({'date':pd.Timestamp(y,m,d),'open':vals[1]/100,'high':vals[2]/100,
                         'low':vals[3]/100,'close':vals[4]/100,'volume':vals[5],'amount':vals[6]})
        return pd.DataFrame(data).sort_values('date').set_index('date')
    except: return None

def load_pool(codes):
    result = {}
    for c in codes:
        code, mkt = c.split('.')
        df = load_day_file(mkt, code)
        if df is not None: result[c] = df
    return result

def calc_factors(df):
    close,high,low,vol = df['close'],df['high'],df['low'],df['volume']
    n = len(df); use_days = min(200, n)
    
    ma_long = close.rolling(use_days, min_periods=MIN_DATA).mean()
    ma10=close.rolling(10,min_periods=5).mean(); ma20=close.rolling(20,min_periods=10).mean()
    ma60=close.rolling(60,min_periods=30).mean()
    
    tr=pd.concat([high-low,(high-close.shift(1)).abs(),(low-close.shift(1)).abs()],axis=1).max(axis=1)
    atr20=tr.rolling(20,min_periods=10).mean()
    
    fac=pd.DataFrame(index=df.index)
    fac['trend_quality']=(close-ma_long)/(atr20+1e-10)
    fac['roc_120']=close.pct_change(120)
    fac['roc_60']=close.pct_change(60)
    hl_ln=np.log(high/(low+1e-10))
    fac['parkinson_vol_inv']=-np.sqrt((hl_ln**2/(4*np.log(2))).rolling(20,min_periods=10).mean())
    score=((ma10>ma20).astype(int)+(ma20>ma60).astype(int)+(ma60>ma_long).astype(int)
           -(ma10<ma20).astype(int)-(ma20<ma60).astype(int)-(ma60<ma_long).astype(int))
    fac['ma_resonance']=score.rolling(5,min_periods=3).mean()
    
    # 体制辅助
    fac['above_ma200']=(close>ma_long).astype(int)
    fac['mom60_pos']=(fac['roc_60']>0).astype(int)
    return fac

def get_raw_scores(date, codes, factors_cache):
    """获取原始因子值"""
    scores = {}
    for c in codes:
        if c not in factors_cache or date not in factors_cache[c].index:
            continue
        fac = factors_cache[c]
        s = {}
        for fn in BASE_W:
            v = fac.loc[date, fn]
            if pd.isna(v): break
            s[fn] = v
        if len(s) == 4:
            scores[c] = s
    return scores

def rank_normalize(raw_scores):
    """截面rank归一化 → [0,1]"""
    if len(raw_scores) < 3: return {}
    result = {}
    for fn in BASE_W:
        vals = {}
        for c, sc in raw_scores.items():
            vals[c] = sc[fn]
        ranks = pd.Series(vals).rank(pct=True)
        for c in vals:
            result.setdefault(c, {})[fn] = ranks[c]
    return result

def get_composite(ranked, weights):
    """加权合成得分"""
    result = {}
    for c, sc in ranked.items():
        total = sum(sc.get(fn, 0) * w for fn, w in weights.items())
        result[c] = total
    return result

def compute_all(date, codes, factors_cache, regime):
    """全流程：原始→rank→加权→排名"""
    raw = get_raw_scores(date, codes, factors_cache)
    if len(raw) < 3: return []
    
    ranked = rank_normalize(raw)
    weights = REGIME_W_ADJ.get(regime, BASE_W)
    composite = get_composite(ranked, weights)
    
    # 排序
    result = sorted(composite.items(), key=lambda x: -x[1])
    return [(c, s) for c, s in result]

def get_mom_breadth(date, data, factors_cache):
    """正动量(60日)占比"""
    eq = [c for c in data if CAT_MAP.get(c,'') in ('A股宽基','A股行业')]
    pos, tot = 0, 0
    for c in eq:
        if c in factors_cache and date in factors_cache[c].index:
            fac = factors_cache[c]
            if 'mom60_pos' in fac.columns and pd.notna(fac.loc[date,'mom60_pos']):
                pos += int(fac.loc[date,'mom60_pos']); tot += 1
    return pos / max(tot, 1)

def get_ma200_breadth(date, data, factors_cache):
    """MA200线上占比"""
    eq = [c for c in data if CAT_MAP.get(c,'') in ('A股宽基','A股行业')]
    abv, tot = 0, 0
    for c in eq:
        if c in factors_cache and date in factors_cache[c].index:
            fac = factors_cache[c]
            if 'above_ma200' in fac.columns and pd.notna(fac.loc[date,'above_ma200']):
                abv += int(fac.loc[date,'above_ma200']); tot += 1
    return abv / max(tot, 1)

def detect_regime(date, data, factors_cache, bread_hist):
    ab = get_ma200_breadth(date, data, factors_cache)
    mb = get_mom_breadth(date, data, factors_cache)
    
    bread_hist.append(ab)
    if len(bread_hist) > 63: bread_hist = bread_hist[-63:]
    
    p80 = np.percentile(bread_hist, 80) if len(bread_hist) >= 20 else 0.6
    p20 = np.percentile(bread_hist, 20) if len(bread_hist) >= 20 else 0.3
    
    if mb < MOM_BREADTH_CRISIS: return 'crisis'
    if ab > p80: return 'super_bull'
    if ab > 0.5: return 'bull'
    if ab > p20: return 'neutral'
    return 'bear'

def run(data, codes):
    factors_cache = {c: calc_factors(df) for c, df in data.items()}
    
    all_dates = sorted(set.union(*[set(df.index[df.index>=START_DATE]) for df in data.values()]))
    fridays = [d for d in all_dates if d.weekday() == 4 and START_DATE <= d <= END_DATE]
    
    cash = 1_000_000; holdings = {}; cooldown = {}; bread_hist = []
    equity = []; trades = 0
    
    print(f"CN-Rotation v3: {START_DATE.date()} ~ {END_DATE.date()}")
    print(f"  Pool: {len(codes)}, Fridays: {len(fridays)}")
    
    for idx, date in enumerate(fridays):
        if idx % 52 == 0:
            tv = cash + sum(holdings.get(c,0)*data[c].loc[date]['close'] 
                          for c in holdings if c in data and date in data[c].index)
            print(f"  {date.date()}... n_etf={len(holdings)} total={tv:,.0f}")
        
        regime = detect_regime(date, data, factors_cache, bread_hist)
        ranked = compute_all(date, codes, factors_cache, regime)
        
        if not ranked:
            continue
        
        # 防御判断
        mb = get_mom_breadth(date, data, factors_cache)
        defense = mb < MOM_BREADTH_DEFENSE
        
        # 持仓数
        if regime == 'super_bull': n_hold = MAX_HOLDINGS
        elif regime in ('bull',): n_hold = 10
        elif regime == 'neutral': n_hold = 8
        elif regime == 'bear': n_hold = 8
        else: n_hold = 6  # crisis
        
        if defense and regime != 'super_bull':
            n_hold = min(n_hold, 6)
        
        # 选择持仓
        selected = []
        cat_counts = defaultdict(int)
        for c, sc in ranked:
            if cooldown.get(c, 0) > 0: continue
            if len(selected) >= n_hold: break
            
            cat = CAT_MAP.get(c, '?')
            
            # 防御/危机 → 只选黄金+债券
            if defense and cat not in ('黄金商品', '债券'):
                continue
            if regime == 'crisis' and cat not in ('黄金商品', '债券'):
                continue
            
            max_cat = max(int(n_hold * CAT_MAX.get(cat, 0.5)), 1)
            if cat_counts[cat] >= max_cat: continue
            
            selected.append((c, 1.0 / n_hold))
            cat_counts[cat] += 1
        
        if not selected:
            continue
        
        # 估值
        sel_codes = set(s[0] for s in selected)
        holdings_val = sum(holdings.get(c,0)*data[c].loc[date]['close'] 
                          for c in holdings if c in data and date in data[c].index)
        tv = cash + holdings_val
        
        # 卖出不在新选中的
        for c, sh in list(holdings.items()):
            if c not in sel_codes:
                if c in data and date in data[c].index:
                    px = data[c].loc[date, 'close']
                    trade_val = sh * px * (1 - COST)
                    cash += trade_val; trades += 1
                    cooldown[c] = COOLDOWN_WEEKS
                del holdings[c]
        
        # 更新
        holdings_val = sum(holdings.get(c,0)*data[c].loc[date]['close'] 
                          for c in holdings if c in data and date in data[c].index)
        tv = cash + holdings_val
        
        # 买入/调仓
        for code, tgt_wt in selected:
            if code not in data or date not in data[code].index:
                continue
            px = data[code].loc[date, 'close']
            tgt_val = tv * tgt_wt
            cur_shares = holdings.get(code, 0)
            cur_val = cur_shares * px
            diff = tgt_val - cur_val
            
            if diff > px * 10:  # 加仓
                shares = int(diff / px)
                cost = shares * px * (1 + COST)
                if cost <= cash:
                    cash -= cost; holdings[code] = cur_shares + shares
                    trades += 1
            elif diff < -px * 10 and cur_shares > 0:  # 减仓
                shares = min(int(-diff / px), cur_shares)
                cash += shares * px * (1 - COST); holdings[code] = cur_shares - shares
                trades += 1
        
        # 冷却
        for c in list(cooldown):
            cooldown[c] -= 1
            if cooldown[c] <= 0: del cooldown[c]
        
        # 记录
        tv2 = cash + sum(holdings.get(c,0)*data[c].loc[date]['close'] 
                        for c in holdings if c in data and date in data[c].index)
        equity.append({'date': date, 'cash': cash, 'total': tv2, 'n_hold': len(holdings)})
    
    return pd.DataFrame(equity), trades

def perf(edf):
    edf = edf.copy(); edf['date'] = pd.to_datetime(edf['date'])
    ad = pd.date_range(edf['date'].min(), edf['date'].max(), freq='B')
    daily = edf.set_index('date').reindex(ad).ffill()
    daily['ret'] = daily['total'].pct_change()
    ny = (daily.index[-1] - daily.index[0]).days / 365.25
    tr = daily['total'].iloc[-1] / daily['total'].iloc[0] - 1
    ar = (1 + tr) ** (1 / ny) - 1
    av = daily['ret'].std() * np.sqrt(252)
    dd = (daily['total'] / daily['total'].cummax() - 1).min()
    ann = daily['ret'].resample('YE').apply(lambda x: (1 + x).prod() - 1 if len(x) > 0 else 0)
    
    return {
        'total_return': round(tr*100, 2), 'annual_return': round(ar*100, 2),
        'annual_vol': round(av*100, 2),
        'sharpe': round((ar-0.02)/av, 4) if av > 0 else 0,
        'max_drawdown': round(dd*100, 2),
        'win_rate': round((daily['ret'].dropna() > 0).mean()*100, 1),
        'neg_years': int((ann < 0).sum()), 'n_years': round(ny, 1),
        'annual_returns': {str(y): round(float(v)*100, 2) 
                          for y, v in zip(ann.index, ann.values)},
    }

def main():
    with open("D:/EXpertbuddy/data/etf_candidate_pool.json", encoding='utf-8') as f:
        pool = json.load(f)
    cn = []
    for v in pool['strategy_cn_rotation']['pools'].values():
        cn.extend(v)
    print(f"Loading {len(cn)} ETFs...")
    data = load_pool(cn)
    print(f"  Loaded {len(data)}")
    
    edf, trades = run(data, cn)
    p = perf(edf)
    
    print(f"\n{'='*50}")
    print("CN-Rotation v3 Performance")
    print(f"{'='*50}")
    print(f"  Annual Return: {p['annual_return']:+.2f}%")
    print(f"  Annual Vol:    {p['annual_vol']:.2f}%")
    print(f"  Sharpe:        {p['sharpe']:.4f}")
    print(f"  Max Drawdown:  {p['max_drawdown']:+.2f}%")
    print(f"  Win Rate:      {p['win_rate']:.1f}%")
    print(f"  Neg Years:     {p['neg_years']}/{p['n_years']:.0f}")
    print(f"  Total Trades:  {trades} ({trades/p['n_years']:.0f}/yr)")
    print(f"  Annual Returns:")
    for y, r in sorted(p['annual_returns'].items()):
        print(f"    {y}: {r:+.2f}%")
    
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result = {'performance': p, 'trades': trades,
              'equity': [{'date': str(r.date), 'total': r.total} for _, r in edf.iterrows()]}
    with open(OUT_DIR/'cn_rotation_v3.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {OUT_DIR/'cn_rotation_v3.json'}")

if __name__ == '__main__':
    main()
