"""
V60 CN-Rotation Strategy v2
修复: 动态MA窗口(最小60)、缓解冷却、确保充分暴露
"""
import struct, json, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

VIPDOC = Path("D:/tools/hlzq/vipdoc")
OUT_DIR = Path("D:/EXpertbuddy/output")
START_DATE = pd.Timestamp('2017-01-01')
END_DATE = pd.Timestamp('2025-12-31')

MIN_HOLDINGS, MAX_HOLDINGS = 8, 12
COMMISSION, SLIPPAGE = 0.0002, 0.0013
COST = COMMISSION + SLIPPAGE

FACTOR_W = {'trend_quality':0.35, 'roc_120':0.30, 'parkinson_vol_inv':0.20, 'ma_resonance':0.15}
DEFENSE_THRESHOLD, DEFENSE_EXIT = 0.05, 0.35
COOLDOWN_WEEKS = 4  # 减少冷却期
MIN_DATA_DAYS = 60   # 最小数据天数
MA_LONG_DAYS = 200   # 长均线目标天数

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
        if df is not None:
            result[c] = df
    return result

CAT_MAP = {
    '510300.SH':'A股宽基','510500.SH':'A股宽基','159915.SZ':'A股宽基','510050.SH':'A股宽基','159919.SZ':'A股宽基',
    '512880.SH':'A股行业','512690.SH':'A股行业','512100.SH':'A股行业','512010.SH':'A股行业','512480.SH':'A股行业',
    '512800.SH':'A股行业','512660.SH':'A股行业','512720.SH':'A股行业','512170.SH':'A股行业','512890.SH':'A股行业',
    '159995.SZ':'A股行业','512580.SH':'A股行业',
    '518880.SH':'黄金商品','518800.SH':'黄金商品','159934.SZ':'黄金商品','159937.SZ':'黄金商品','518600.SH':'黄金商品',
    '511010.SH':'债券','511260.SH':'债券','511220.SH':'债券','511380.SH':'债券',
}

def calc_factors(df):
    close,high,low,vol = df['close'],df['high'],df['low'],df['volume']
    n = len(df)
    use_days = min(MA_LONG_DAYS, n)
    
    ma_long = close.rolling(use_days, min_periods=MIN_DATA_DAYS).mean()
    ma10=close.rolling(10,min_periods=5).mean()
    ma20=close.rolling(20,min_periods=10).mean()
    ma60=close.rolling(60,min_periods=30).mean()
    
    tr=pd.concat([high-low,(high-close.shift(1)).abs(),(low-close.shift(1)).abs()],axis=1).max(axis=1)
    atr20=tr.rolling(20,min_periods=10).mean()
    
    fac=pd.DataFrame(index=df.index)
    fac['trend_quality']=(close-ma_long)/(atr20+1e-10)
    fac['roc_120']=close.pct_change(120)
    hl_ln=np.log(high/(low+1e-10))
    fac['parkinson_vol_inv']=-np.sqrt((hl_ln**2/(4*np.log(2))).rolling(20,min_periods=10).mean())
    score=((ma10>ma20).astype(int)+(ma20>ma60).astype(int)+(ma60>ma_long).astype(int)
           -(ma10<ma20).astype(int)-(ma20<ma60).astype(int)-(ma60<ma_long).astype(int))
    fac['ma_resonance']=score.rolling(5,min_periods=3).mean()
    return fac

def get_score(date, code, factors_cache):
    if code not in factors_cache or date not in factors_cache[code].index:
        return np.nan
    fac = factors_cache[code]
    s = 0
    for fn, w in FACTOR_W.items():
        v = fac.loc[date, fn]
        if pd.isna(v): return np.nan
        s += v*w
    return s

def get_momentum_breadth(date, data):
    eq = [c for c in data if CAT_MAP.get(c,'') in ('A股宽基','A股行业')]
    pos,tot=0,0
    for c in eq:
        if c in data and date in data[c].index and len(data[c].loc[:date])>60:
            df=data[c].loc[:date]
            if df.iloc[-1]['close']/df.iloc[-61]['close']-1>0: pos+=1
            tot+=1
    return pos/max(tot,1)

def get_breadth(date, data):
    eq=[c for c in data if CAT_MAP.get(c,'') in ('A股宽基','A股行业')]
    abv,tot=0,0
    for c in eq:
        if c in data and date in data[c].index:
            df=data[c].loc[:date]
            if len(df)<20: continue
            use_days=min(MA_LONG_DAYS, len(df))
            if len(df)>=use_days:
                ma=df['close'].iloc[-use_days:].mean()
                if df.iloc[-1]['close']>ma: abv+=1
                tot+=1
    return abv/max(tot,1)

def select(date, data, factors_cache, cooldown, breadth_hist):
    scores=[]
    for c in data:
        if c in data and date in data[c].index:
            if cooldown.get(c,0)>0: continue
            s=get_score(date,c,factors_cache)
            if pd.notna(s): scores.append((c,s,CAT_MAP.get(c,'?')))
    if not scores: return []
    
    ab=get_breadth(date,data)
    breadth_hist.append(ab)
    if len(breadth_hist)>63: breadth_hist=breadth_hist[-63:]
    p80=np.percentile(breadth_hist,80) if len(breadth_hist)>=20 else 0.6
    p20=np.percentile(breadth_hist,20) if len(breadth_hist)>=20 else 0.3
    
    if ab>p80: n_hold=MAX_HOLDINGS
    elif ab>0.5: n_hold=10
    elif ab>p20: n_hold=8
    else: n_hold=min(8,len(scores))
    
    defense=get_momentum_breadth(date,data)<DEFENSE_THRESHOLD
    scores.sort(key=lambda x:-x[1])
    
    sel=[]; cc=defaultdict(int)
    for code,sc,cat in scores:
        if len(sel)>=n_hold: break
        if defense and cat not in ('黄金商品','债券'): continue
        max_cat=int(n_hold*{'A股宽基':0.6,'A股行业':0.7,'黄金商品':0.3,'债券':1.0}.get(cat,0.5))
        if cc[cat]>=max(max_cat,1): continue
        sel.append((code,1.0/n_hold)); cc[cat]+=1
    return sel

def run(data, codes):
    factors_cache={c:calc_factors(df) for c,df in data.items()}
    
    all_dates = sorted(set.union(*[set(df.index[df.index>=START_DATE]) for df in data.values()]))
    fridays=[d for d in all_dates if d.weekday()==4 and START_DATE<=d<=END_DATE]
    
    cash=1_000_000; holdings={}; cooldown={}; breadth_hist=[]
    equity=[]
    
    print(f"CN-Rotation v2: {START_DATE.date()} ~ {END_DATE.date()}")
    print(f"  ETFs: {len(codes)}, Fridays: {len(fridays)}")
    
    for i,date in enumerate(fridays):
        if i%52==0: print(f"  {date.date()}... cash={cash:,.0f} holdings={len(holdings)}")
        
        # 估值
        tv=cash+sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
        
        selected=select(date,data,factors_cache,cooldown,breadth_hist)
        
        if selected:
            sel_codes=set(s[0] for s in selected)
            # 先汇总已有持仓价值
            holdings_val = sum(holdings.get(c,0)*data[c].loc[date]['close'] 
                              for c in holdings if c in data and date in data[c].index)
            tv=cash + holdings_val
            
            # 卖: 只卖不在新选中列表的
            for c,sh in list(holdings.items()):
                if c not in sel_codes:
                    if c in data and date in data[c].index:
                        px=data[c].loc[date,'close']
                        cash+=sh*px*(1-COST); cooldown[c]=COOLDOWN_WEEKS
                    del holdings[c]
            
            # 更新总价值
            holdings_val = sum(holdings.get(c,0)*data[c].loc[date]['close'] 
                              for c in holdings if c in data and date in data[c].index)
            tv=cash + holdings_val
            
            # 买
            for code,tgt_wt in selected:
                if code not in data or date not in data[code].index: continue
                px=data[code].loc[date,'close']
                tgt_val=tv*tgt_wt
                cur_val=holdings.get(code,0)*px
                diff=tgt_val-cur_val
                if diff>px:
                    shares=int(diff/px)
                    if shares*px*(1+COST)<=cash:
                        cash-=shares*px*(1+COST); holdings[code]=holdings.get(code,0)+shares
                elif diff<-px and holdings.get(code,0)>0:
                    shares=min(int(-diff/px), holdings[code])
                    cash+=shares*px*(1-COST); holdings[code]=holdings[code]-shares
        
        for c in list(cooldown):
            cooldown[c]-=1
            if cooldown[c]<=0: del cooldown[c]
        
        tv2=cash+sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
        equity.append({'date':date,'cash':cash,'total':tv2,'n_hold':len(holdings)})
    
    return pd.DataFrame(equity)

def perf(edf):
    edf=edf.copy(); edf['date']=pd.to_datetime(edf['date'])
    ad=pd.date_range(edf['date'].min(),edf['date'].max(),freq='B')
    daily=edf.set_index('date').reindex(ad).ffill()
    daily['ret']=daily['total'].pct_change()
    ny=(daily.index[-1]-daily.index[0]).days/365.25
    tr=daily['total'].iloc[-1]/daily['total'].iloc[0]-1
    ar=(1+tr)**(1/ny)-1
    av=daily['ret'].std()*np.sqrt(252)
    sh=(ar-0.02)/av if av>0 else 0
    dd=(daily['total']/daily['total'].cummax()-1).min()
    ann=daily['ret'].resample('YE').apply(lambda x:(1+x).prod()-1 if len(x)>0 else 0)
    neg=(ann<0).sum()
    wr=(edf['total'].pct_change().dropna()>0).mean()
    
    return {
        'total_return':round(tr*100,2),'annual_return':round(ar*100,2),
        'annual_vol':round(av*100,2),'sharpe':round(sh,4),
        'max_drawdown':round(dd*100,2),'win_rate':round(wr*100,1),
        'neg_years':int(neg),'n_years':round(ny,1),
        'trades_per_year':round(len(edf)/ny,1),
        'final_value':round(float(daily['total'].iloc[-1]),0),
        'annual_returns':{str(y.date()):round(float(v)*100,2) for y,v in zip(ann.index,ann.values)},
    }

def main():
    with open("D:/EXpertbuddy/data/etf_candidate_pool.json",encoding='utf-8') as f:
        pool=json.load(f)
    cn=[]
    for v in pool['strategy_cn_rotation']['pools'].values(): cn.extend(v)
    print(f"Loading {len(cn)} ETFs...")
    data=load_pool(cn)
    print(f"  Loaded {len(data)}")
    
    edf=run(data,cn)
    p=perf(edf)
    
    print(f"\n{'='*50}")
    print(f"CN-Rotation Performance")
    print(f"{'='*50}")
    for k in ['total_return','annual_return','annual_vol','sharpe','max_drawdown','win_rate','neg_years','n_years','trades_per_year','final_value']:
        print(f"  {k}: {p[k]}")
    print(f"  Annual Returns:")
    for y,r in sorted(p['annual_returns'].items()): print(f"    {y}: {r:+.2f}%")
    
    OUT_DIR.mkdir(parents=True,exist_ok=True)
    with open(OUT_DIR/'cn_rotation_v2.json','w',encoding='utf-8') as f:
        json.dump({'performance':p,'equity':[{'date':str(r.date),'total':r.total} for _,r in edf.iterrows()]},f,ensure_ascii=False,indent=2)
    print(f"\nSaved: {OUT_DIR/'cn_rotation_v2.json'}")

if __name__=='__main__': main()
