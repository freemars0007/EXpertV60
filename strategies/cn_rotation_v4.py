"""
V60 CN-Rotation Strategy v4 — 简化增强版
核心思路: 动量+趋势主导，体制自适应防御
与V17同质但扩池至26只 + 5类资产
"""
import struct, json, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

VIPDOC = Path("D:/tools/hlzq/vipdoc")
OUT_DIR = Path("D:/EXpertbuddy/output")
START_DATE = pd.Timestamp('2018-01-01')
END_DATE = pd.Timestamp('2025-12-31')

COST = 0.0015  # 单边总成本
COOLDOWN = 4   # 周

# 评分: 混合动量 + 波动率调整
MOM_WEIGHTS = {'roc_60': 0.35, 'roc_120': 0.35, 'vol_adj_60': 0.30}

DEFENSE_BREADTH = 0.10   # 正动量占比<10% → 防御
CRISIS_BREADTH = 0.03    # <3% → 危机
DEFENSE_EXIT = 0.30

CAT_MAP = {
    '510300.SH':'A股宽基','510500.SH':'A股宽基','159915.SZ':'A股宽基','510050.SH':'A股宽基','159919.SZ':'A股宽基',
    '512880.SH':'行业','512690.SH':'行业','512100.SH':'行业','512010.SH':'行业','512480.SH':'行业',
    '512800.SH':'行业','512660.SH':'行业','512720.SH':'行业','512170.SH':'行业','512890.SH':'行业',
    '159995.SZ':'行业','512580.SH':'行业',
    '518880.SH':'黄金','518800.SH':'黄金','159934.SZ':'黄金','159937.SZ':'黄金','518600.SH':'黄金',
    '511010.SH':'债券','511260.SH':'债券','511220.SH':'债券','511380.SH':'债券',
}

def load_day_file(mkt, code):
    pfx='sh' if mkt=='SH' else 'sz'
    fpath=VIPDOC/mkt.lower()/'lday'/f'{pfx}{code}.day'
    if not fpath.exists(): return None
    try:
        raw=fpath.read_bytes(); n=len(raw)//32
        data=[]
        for i in range(n):
            vals=struct.unpack('8I',raw[i*32:(i+1)*32])
            if vals[0]<19000000: continue
            y,m,d=vals[0]//10000,(vals[0]//100)%100,vals[0]%100
            data.append({'date':pd.Timestamp(y,m,d),'open':vals[1]/100,'high':vals[2]/100,
                         'low':vals[3]/100,'close':vals[4]/100,'volume':vals[5],'amount':vals[6]})
        return pd.DataFrame(data).sort_values('date').set_index('date')
    except: return None

def load_pool(codes):
    r={}
    for c in codes:
        code,mkt=c.split('.')
        df=load_day_file(mkt,code)
        if df is not None: r[c]=df
    return r

def calc_indicators(df):
    close=df['close']
    ma200=close.rolling(200,min_periods=60).mean()
    log_ret=np.log(close/close.shift(1))
    hv63=log_ret.rolling(63).std()*np.sqrt(252)
    
    fac=pd.DataFrame(index=df.index)
    fac['roc_60']=close.pct_change(60)
    fac['roc_120']=close.pct_change(120)
    fac['vol_adj_60']=close.pct_change(60)/(hv63+1e-10)
    fac['above_ma200']=(close>ma200).astype(int)
    return fac

def get_score(date, code, indicators):
    if code not in indicators or date not in indicators[code].index: return np.nan
    ind=indicators[code]
    s=0
    for fn,w in MOM_WEIGHTS.items():
        v=ind.loc[date,fn]
        if pd.isna(v): return np.nan
        s+=v*w
    return s

def get_breadth(date, data, indicators):
    """正动量占比"""
    eq=[c for c in data if CAT_MAP.get(c,'') in ('A股宽基','行业')]
    pos,tot=0,0
    for c in eq:
        if c in indicators and date in indicators[c].index and date in data[c].index:
            fac=indicators[c]
            close=data[c].loc[date,'close']
            idx=data[c].index.get_loc(date)
            if idx>=60:
                if close/data[c].iloc[idx-60]['close']-1>0: pos+=1; tot+=1
            elif idx>=20:
                if close/data[c].iloc[idx-20]['close']-1>0: pos+=1; tot+=1
            else: tot+=1
    return pos/max(tot,1) if tot>0 else 0

def get_ma200_breadth(date, data, indicators):
    abv,tot=0,0
    eq=[c for c in data if CAT_MAP.get(c,'') in ('A股宽基','行业')]
    for c in eq:
        if c in indicators and date in indicators[c].index:
            ind=indicators[c]
            if 'above_ma200' in ind.columns and pd.notna(ind.loc[date,'above_ma200']):
                abv+=int(ind.loc[date,'above_ma200']); tot+=1
    return abv/max(tot,1) if tot>0 else 0

def run(data, codes):
    indicators={c:calc_indicators(df) for c,df in data.items()}
    
    all_dates=sorted(set.union(*[set(df.index[df.index>=START_DATE]) for df in data.values()]))
    fridays=[d for d in all_dates if d.weekday()==4 and START_DATE<=d<=END_DATE]
    
    cash=1_000_000; holdings={}; cooldown={}; trades=0
    bh=[]; equity=[]
    
    print(f"CN-Rotation v4: {START_DATE.date()} ~ {END_DATE.date()}, {len(fridays)} Fridays")
    
    for idx,date in enumerate(fridays):
        if idx%52==0:
            tv=cash+sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
            print(f"  {date.date()} | total={tv:,.0f} | n_etf={len(holdings)}")
        
        mb=get_breadth(date,data,indicators)
        ab=get_ma200_breadth(date,data,indicators)
        bh.append(ab)
        if len(bh)>63: bh=bh[-63:]
        
        defense = mb < DEFENSE_BREADTH
        crisis = mb < CRISIS_BREADTH
        
        # 体制
        p80=np.percentile(bh,.80) if len(bh)>=20 else .60
        p20=np.percentile(bh,.20) if len(bh)>=20 else .30
        
        if crisis: n_hold=4
        elif defense: n_hold=6
        elif ab>p80: n_hold=12
        elif ab>0.5: n_hold=10
        elif ab>p20: n_hold=8
        else: n_hold=6
        
        # 评分排名
        scores=[]
        for c in data:
            if c in data and date in data[c].index:
                if cooldown.get(c,0)>0: continue
                s=get_score(date,c,indicators)
                cat=CAT_MAP.get(c,'?')
                if pd.notna(s): scores.append((c,s,cat))
        
        if not scores: continue
        scores.sort(key=lambda x:-x[1])
        
        # 选择
        selected=[]; cc=defaultdict(int)
        MAX_CAT={'A股宽基':0.6,'行业':0.7,'黄金':0.3,'债券':1.0}
        
        for code,sc,cat in scores:
            if len(selected)>=n_hold: break
            if crisis and cat not in ('黄金','债券'): continue
            if defense and cat not in ('A股宽基','黄金','债券') and sc<0: continue
            
            mx=int(n_hold*MAX_CAT.get(cat,0.5))
            if cc[cat]>=max(mx,1): continue
            
            selected.append((code,1.0/n_hold)); cc[cat]+=1
        
        if not selected: continue
        
        # 交易执行
        sel_codes=set(s[0] for s in selected)
        hv=sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
        tv=cash+hv
        
        # 卖
        for c,sh in list(holdings.items()):
            if c not in sel_codes:
                if c in data and date in data[c].index:
                    cash+=sh*data[c].loc[date,'close']*(1-COST); trades+=1
                    cooldown[c]=COOLDOWN
                del holdings[c]
        
        hv=sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
        tv=cash+hv
        
        # 买
        for code,tgt_wt in selected:
            if code not in data or date not in data[code].index: continue
            px=data[code].loc[date,'close']; tg=tv*tgt_wt
            cur=holdings.get(code,0)*px; diff=tg-cur
            if diff>px*10:
                sh=int(diff/px); cost=sh*px*(1+COST)
                if cost<=cash: cash-=cost; holdings[code]=holdings.get(code,0)+sh; trades+=1
            elif diff<-px*10 and holdings.get(code,0)>0:
                sh=min(int(-diff/px),holdings[code])
                cash+=sh*px*(1-COST); holdings[code]-=sh; trades+=1
        
        for c in list(cooldown):
            cooldown[c]-=1
            if cooldown[c]<=0: del cooldown[c]
        
        tv2=cash+sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
        equity.append({'date':date,'total':tv2,'n':len(holdings)})
    
    return pd.DataFrame(equity),trades

def perf(edf):
    edf=edf.copy(); edf['date']=pd.to_datetime(edf['date'])
    ad=pd.date_range(edf['date'].min(),edf['date'].max(),freq='B')
    d=edf.set_index('date').reindex(ad).ffill()
    d['ret']=d['total'].pct_change()
    ny=(d.index[-1]-d.index[0]).days/365.25
    tr=d['total'].iloc[-1]/d['total'].iloc[0]-1
    ar=(1+tr)**(1/ny)-1; av=d['ret'].std()*np.sqrt(252)
    dd=(d['total']/d['total'].cummax()-1).min()
    ann=d['ret'].resample('YE').apply(lambda x:(1+x).prod()-1 if len(x)>0 else 0)
    return {
        'total_return':round(tr*100,2),'annual_return':round(ar*100,2),
        'annual_vol':round(av*100,2),'sharpe':round((ar-0.02)/av,4) if av>0 else 0,
        'max_drawdown':round(dd*100,2),'neg_years':int((ann<0).sum()),'n_years':round(ny,1),
        'annual_returns':{str(y)[:10]:round(float(v)*100,2) for y,v in zip(ann.index,ann.values)},
    }

def main():
    with open("D:/EXpertbuddy/data/etf_candidate_pool.json",encoding='utf-8') as f:
        pool=json.load(f)
    cn=[]
    for v in pool['strategy_cn_rotation']['pools'].values(): cn.extend(v)
    data=load_pool(cn)
    print(f"Loaded {len(data)} ETFs")
    
    edf,trades=run(data,cn)
    p=perf(edf)
    
    print(f"\nAnnual: {p['annual_return']:+.2f}% | Sharpe: {p['sharpe']:.4f} | DD: {p['max_drawdown']:+.2f}%")
    print(f"Neg years: {p['neg_years']}/{p['n_years']:.0f} | Trades: {trades} ({trades/p['n_years']:.0f}/yr)")
    for y,r in sorted(p['annual_returns'].items()): print(f"  {y}: {r:+.2f}%")
    
    OUT_DIR.mkdir(parents=True,exist_ok=True)
    with open(OUT_DIR/'cn_rotation_v4.json','w',encoding='utf-8') as f:
        json.dump({'performance':p,'trades':trades,
                   'equity':[{'date':str(r.date),'total':r.total} for _,r in edf.iterrows()]},f,ensure_ascii=False,indent=2)

if __name__=='__main__': main()
