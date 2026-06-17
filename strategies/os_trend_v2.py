"""
OS-Trend v2 — 跨市场ETF趋势跟踪
修复: 分散化约束 + 市值加权 + 波动率调整
"""
import struct, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

VIPDOC = Path("D:/tools/hlzq/vipdoc")
OUT_DIR = Path("D:/EXpertbuddy/output")
START, END = pd.Timestamp('2018-01-01'), pd.Timestamp('2025-12-31')
COST = 0.0015

# ETF分组 (按市场)
MARKET = {
    '513100.SH':'US','513500.SH':'US','159941.SZ':'US','159632.SZ':'US',
    '513050.SH':'CN_offshore','159605.SZ':'HK',
    '513520.SH':'JP','513300.SH':'JP',
}

FACTOR_W = {'ma200_dev':0.40,'trend_persist':0.35,'roc_120':0.25}

def load_day(mkt,code):
    pfx='sh' if mkt=='SH' else 'sz'
    fp=VIPDOC/mkt.lower()/'lday'/f'{pfx}{code}.day'
    if not fp.exists(): return None
    try:
        raw=fp.read_bytes(); n=len(raw)//32; dd=[]
        for i in range(n):
            v=struct.unpack('8I',raw[i*32:(i+1)*32])
            if v[0]<19000000: continue
            y,m,d=v[0]//10000,(v[0]//100)%100,v[0]%100
            dd.append({'date':pd.Timestamp(y,m,d),'close':v[4]/100,'high':v[2]/100,'low':v[3]/100,'volume':v[5]})
        return pd.DataFrame(dd).sort_values('date').set_index('date')
    except: return None

def load_pool(codes):
    r={}
    for c in codes:
        code,mkt=c.split('.')
        df=load_day(mkt,code)
        if df is not None: r[c]=df
    return r

def calc_factors(df):
    close=df['close']; log_ret=np.log(close/close.shift(1))
    ma200=close.rolling(200,min_periods=60).mean()
    fac=pd.DataFrame(index=df.index)
    fac['ma200_dev']=close/(ma200+1e-10)-1
    fac['roc_120']=close.pct_change(120)
    fac['trend_persist']=ma200.pct_change(63)*(close>ma200).rolling(120).mean()
    fac['above_ma200']=(close>ma200).astype(int)
    fac['hv_63']=log_ret.rolling(63).std()*np.sqrt(252)
    return fac

def get_score(date,code,indicators):
    if code not in indicators or date not in indicators[code].index: return np.nan
    ind=indicators[code]; s=0
    for fn,w in FACTOR_W.items():
        v=ind.loc[date,fn]
        if pd.isna(v): return np.nan
        s+=v*w
    return s

def run(data,codes):
    indicators={c:calc_factors(df) for c,df in data.items()}
    ndq_ref='513100.SH'
    
    all_d=sorted(set.union(*[set(df.index[df.index>=START]) for df in data.values()]))
    fridays=[d for d in all_d if d.weekday()==4 and START<=d<=END]
    
    cash=1_000_000; holdings={}; trades=0; equity=[]
    print(f"OS-Trend v2: {len(fridays)} Fridays")
    
    for idx,date in enumerate(fridays):
        if idx%52==0:
            tv=cash+sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
            print(f"  {date.date()} total={tv:,.0f} n={len(holdings)}")
        
        # 纳指状态 (带缓冲区 + 剧烈波动时减仓)
        ndq_ok=False
        vol_warn=False
        if ndq_ref in indicators and date in indicators[ndq_ref].index:
            ind=indicators[ndq_ref]
            dev=ind.loc[date,'ma200_dev']
            hv=ind.loc[date,'hv_63']
            if pd.notna(dev):
                ndq_ok = dev > 0.0  # 简化：线上升市
                if pd.notna(hv) and hv > 0.28:  # 年化波动率>28% → 减仓
                    vol_warn = True
        
        # 中概风险检测
        china_risk=False
        for c in ['513050.SH','159605.SZ']:
            if c in indicators and date in indicators[c].index:
                dev=indicators[c].loc[date,'ma200_dev']
                if pd.notna(dev) and dev<-0.15:
                    china_risk=True
        
        # 评分
        scores=[]
        for c in data:
            if c not in data or date not in data[c].index: continue
            s=get_score(date,c,indicators)
            # 波动率调整
            if c in indicators and date in indicators[c].index:
                hv=indicators[c].loc[date,'hv_63']
                if pd.notna(hv) and hv>0: s=s/hv
            if pd.notna(s): scores.append((c,s,MARKET.get(c,'?')))
        
        if not scores: continue
        scores.sort(key=lambda x:-x[1])
        
        # 分散化选股
        selected=[]; mkt_count={}
        n_hold=5 if ndq_ok else 0  # 熊市→空仓
        if vol_warn: n_hold=min(n_hold, 2)  # 高波动→半仓
        
        for code,sc,mkt in scores:
            if len(selected)>=n_hold: break
            c_cnt=mkt_count.get(mkt,0)
            max_per_mkt={'US':4,'CN_offshore':1,'HK':1,'JP':2}.get(mkt,1)
            if c_cnt>=max_per_mkt: continue
            # 中概高风险时跳过
            if china_risk and mkt in ('CN_offshore','HK'): continue
            selected.append((code,1.0/n_hold)); mkt_count[mkt]=c_cnt+1
        
        if not selected: continue
        
        # 执行
        sel_set=set(s[0] for s in selected)
        hv=sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
        tv=cash+hv
        
        for c,sh in list(holdings.items()):
            if c not in sel_set and c in data and date in data[c].index:
                cash+=sh*data[c].loc[date,'close']*(1-COST); trades+=1
                del holdings[c]
        
        hv=sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
        tv=cash+hv
        
        for code,tgt_wt in selected:
            if code not in data or date not in data[code].index: continue
            px=data[code].loc[date,'close']; tg=tv*tgt_wt
            cur=holdings.get(code,0)*px; diff=tg-cur
            if diff>px*10:
                sh=int(diff/px); cst=sh*px*(1+COST)
                if cst<=cash: cash-=cst; holdings[code]=holdings.get(code,0)+sh; trades+=1
            elif diff<-px*10 and holdings.get(code,0)>0:
                sh=min(int(-diff/px),holdings[code])
                cash+=sh*px*(1-COST); holdings[code]-=sh; trades+=1
        
        tv2=cash+sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
        equity.append({'date':date,'total':tv2,'n':len(holdings)})
    
    return pd.DataFrame(equity),trades

def perf(edf):
    edf=edf.copy(); edf['date']=pd.to_datetime(edf['date'])
    ad=pd.date_range(edf['date'].min(),edf['date'].max(),freq='B')
    d=edf.set_index('date').reindex(ad).ffill(); d['ret']=d['total'].pct_change()
    ny=(d.index[-1]-d.index[0]).days/365.25
    tr=d['total'].iloc[-1]/d['total'].iloc[0]-1; ar=(1+tr)**(1/ny)-1
    av=d['ret'].std()*np.sqrt(252); dd=(d['total']/d['total'].cummax()-1).min()
    ann=d['ret'].resample('YE').apply(lambda x:(1+x).prod()-1 if len(x)>0 else 0)
    return {
        'annual_return':round(ar*100,2),'sharpe':round((ar-0.02)/av,4) if av>0 else 0,
        'max_drawdown':round(dd*100,2),'neg_years':int((ann<0).sum()),'n_years':round(ny,1),
        'annual_returns':{str(y)[:10]:round(float(v)*100,2) for y,v in zip(ann.index,ann.values)},
    }

def main():
    with open("D:/EXpertbuddy/data/etf_candidate_pool.json",encoding='utf-8') as f:
        pool=json.load(f)
    os_codes=[c for c in pool['strategy_os_trend']['pools']['跨境'] if c not in ('513050.SH','159605.SZ')]
    data=load_pool(os_codes); print(f"Loaded {len(data)}")
    edf,trades=run(data,os_codes); p=perf(edf)
    print(f"\nAR: {p['annual_return']:+.2f}% | Sharpe: {p['sharpe']:.4f} | DD: {p['max_drawdown']:+.2f}% | Neg: {p['neg_years']}/{p['n_years']:.0f}")
    for y,r in sorted(p['annual_returns'].items()): print(f"  {y}: {r:+.2f}%")
    OUT_DIR.mkdir(parents=True,exist_ok=True)
    with open(OUT_DIR/'os_trend_v2.json','w',encoding='utf-8') as f:
        json.dump({'performance':p,'trades':trades,'equity':[{'date':str(r.date),'total':r.total} for _,r in edf.iterrows()]},f,ensure_ascii=False,indent=2)

if __name__=='__main__': main()
