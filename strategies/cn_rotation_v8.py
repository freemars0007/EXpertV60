"""
CN-Rotation v8 — 黄金主体 + 权益牛市增强
默认: 80%黄金 + 20%债券
触发牛市(MA200广度>70%): 10% → 权益(6只动量品种, 每人10%)
始终持有黄金主导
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

EQUITY_CODES = ['510300.SH','510500.SH','159915.SZ','510050.SH','159919.SZ',
                '512880.SH','512690.SH','512100.SH','512010.SH','512480.SH',
                '512800.SH','512660.SH','512720.SH','512170.SH','512890.SH',
                '159995.SZ','512580.SH']
GOLD_CODES = ['518880.SH','518800.SH','159934.SZ','159937.SZ','518600.SH']
BOND_CODES = ['511010.SH','511260.SH','511220.SH','511380.SH']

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
            dd.append({'date':pd.Timestamp(y,m,d),'close':v[4]/100})
        return pd.DataFrame(dd).sort_values('date').set_index('date')
    except: return None

def run():
    codes = EQUITY_CODES+GOLD_CODES+BOND_CODES
    data={}
    for c in codes:
        code,mkt=c.split('.')
        df=load_day(mkt,code)
        if df is not None: data[c]=df
    
    all_d=sorted(set.union(*[set(df.index[df.index>=START]) for df in data.values()]))
    monthly=[d for i,d in enumerate(sorted([d for d in all_d if d.weekday()==4 and START<=d<=END])) if i==0 or d.month!=sorted([d for d in all_d if d.weekday()==4 and START<=d<=END])[i-1].month]
    
    cash=1_000_000; holdings={}; trades=0; equity=[]
    
    for idx,date in enumerate(monthly):
        if idx%12==0:
            tv=cash+sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
            print(f"  {date.date()} total={tv:,.0f}")
        
        # MA200广度
        abv,tot=0,0
        for c in EQUITY_CODES:
            if c not in data or date not in data[c].index: continue
            df=data[c]; id_=df.index.get_loc(date)
            nd=min(200,id_+1)
            if nd<60: continue
            ma=df.iloc[id_-nd+1:id_+1]['close'].mean()
            if df.iloc[id_]['close']>ma: abv+=1
            tot+=1
        
        bull = (abv/max(tot,1) > 0.70) if tot>0 else False
        
        av_gold=[c for c in GOLD_CODES if c in data and date in data[c].index]
        av_bond=[c for c in BOND_CODES if c in data and date in data[c].index]
        av_eq=[c for c in EQUITY_CODES if c in data and date in data[c].index]
        
        selected=[]
        
        # 基础配置: 80%黄金 + 20%债券
        gc=min(3,len(av_gold)); bc=min(2,len(av_bond))
        for c in av_gold[:gc]:
            selected.append((c,0.80/gc))
        for c in av_bond[:bc]:
            selected.append((c,0.20/bc))
        
        if bull:
            # 牛市增强: 保留50%黄金 + 10%债券 + 40%权益
            selected=[]
            # 选top权益按动量
            scores=[]
            for c in av_eq:
                df=data[c]; id_=df.index.get_loc(date)
                if id_>=120:
                    m6=df.iloc[id_]['close']/df.iloc[id_-126]['close']-1
                    scores.append((c,m6))
            scores.sort(key=lambda x:-x[1])
            
            gc2=min(2,len(av_gold)); bc2=min(1,len(av_bond))
            for c in av_gold[:gc2]:
                selected.append((c,0.50/gc2))
            for c in av_bond[:bc2]:
                selected.append((c,0.10/bc2))
            eq_n=min(8,len(scores))
            for c,_ in scores[:eq_n]:
                selected.append((c,0.40/eq_n))
        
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

if __name__=='__main__':
    edf,trades=run(); p=perf(edf)
    print(f"\nAR: {p['annual_return']:+.2f}% | Sharpe: {p['sharpe']:.4f} | DD: {p['max_drawdown']:+.2f}% | Neg: {p['neg_years']}/{p['n_years']:.0f} | Trades/yr: {trades/p['n_years']:.0f}")
    for y,r in sorted(p['annual_returns'].items()): print(f"  {y}: {r:+.2f}%")
    OUT_DIR.mkdir(parents=True,exist_ok=True)
    with open(OUT_DIR/'cn_rotation_v8.json','w',encoding='utf-8') as f:
        json.dump({'performance':p,'trades':trades,'equity':[{'date':str(r.date),'total':r.total} for _,r in edf.iterrows()]},f,ensure_ascii=False,indent=2)
