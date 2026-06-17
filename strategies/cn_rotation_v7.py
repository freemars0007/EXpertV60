"""
CN-Rotation v7 — 黄金增强策略
核心: A股权益仅在MA200确认的牛市中配置，其余时间黄金主导
每月调仓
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

EQUITY_CODES = ['510300.SH','510500.SH','159915.SZ','510050.SH','159919.SZ',
                '512880.SH','512690.SH','512100.SH','512010.SH','512480.SH',
                '512800.SH','512660.SH','512720.SH','512170.SH','512890.SH',
                '159995.SZ','512580.SH']
GOLD_CODES = ['518880.SH','518800.SH','159934.SZ','159937.SZ','518600.SH']
BOND_CODES = ['511010.SH','511260.SH','511220.SH','511380.SH']

def run():
    codes = EQUITY_CODES + GOLD_CODES + BOND_CODES
    data = {}
    for c in codes:
        code,mkt=c.split('.')
        df=load_day(mkt,code)
        if df is not None: data[c]=df
    
    all_d=sorted(set.union(*[set(df.index[df.index>=START]) for df in data.values()]))
    fridays=[d for d in all_d if d.weekday()==4 and START<=d<=END]
    monthly=[]
    for d in fridays:
        if not monthly or d.month!=monthly[-1].month: monthly.append(d)
    
    cash=1_000_000; holdings={}; trades=0; equity=[]
    print(f"CN-Rotation v7 (Gold-Enhanced): {len(monthly)} monthly")
    
    for idx,date in enumerate(monthly):
        if idx%12==0:
            tv=cash+sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
            print(f"  {date.date()} total={tv:,.0f}")
        
        # MA200广度
        abv,tot=0,0
        for c in EQUITY_CODES:
            if c not in data or date not in data[c].index: continue
            df=data[c]; idx_d=df.index.get_loc(date)
            nd=min(200,idx_d+1)
            if nd<60: continue
            ma=df.iloc[idx_d-nd+1:idx_d+1]['close'].mean()
            if df.iloc[idx_d]['close']>ma: abv+=1; tot+=1
            else: tot+=1
        
        bull=(abv/max(tot,1) > 0.50) if tot>0 else False
        
        selected=[]
        if bull:
            # 牛市: 权益(60%) + 黄金(40%)
            # 选top动量权益
            scores=[]
            for c in EQUITY_CODES:
                if c not in data or date not in data[c].index: continue
                df=data[c]; idx_d=df.index.get_loc(date)
                if idx_d<120: continue
                mom6=df.iloc[idx_d]['close']/df.iloc[max(0,idx_d-126)]['close']-1
                scores.append((c,mom6))
            scores.sort(key=lambda x:-x[1])
            for c,_ in scores[:6]:
                selected.append((c,0.60/6))
            # 黄金
            gold_top=sorted([(c,0) for c in GOLD_CODES if c in data and date in data[c].index])[:2]
            for c,_ in gold_top:
                selected.append((c,0.40/2))
        else:
            # 熊市: 黄金(70%) + 债券(30%)，若黄金弱则债券主导
            gold_bull=False
            gold_ref='518880.SH'
            if gold_ref in data and date in data[gold_ref].index:
                df=data[gold_ref]; idx_d=df.index.get_loc(date)
                nd=min(200,idx_d+1)
                if nd>=60:
                    ma=df.iloc[idx_d-nd+1:idx_d+1]['close'].mean()
                    gold_bull=df.iloc[idx_d]['close']>ma
            
            av_gold=[c for c in GOLD_CODES if c in data and date in data[c].index]
            av_bond=[c for c in BOND_CODES if c in data and date in data[c].index]
            
            if gold_bull:
                for c in av_gold[:3]: selected.append((c,0.80/3))
                for c in av_bond[:2]: selected.append((c,0.20/2))
            else:
                # 黄金也弱势 → 债券主导
                for c in av_gold[:2]: selected.append((c,0.20/2))
                for c in av_bond[:3]: selected.append((c,0.80/3))
        
        if not selected: continue
        
        # 执行交易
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
    print(f"\nAR: {p['annual_return']:+.2f}% | Sharpe: {p['sharpe']:.4f} | DD: {p['max_drawdown']:+.2f}% | Neg: {p['neg_years']}/{p['n_years']:.0f}")
    for y,r in sorted(p['annual_returns'].items()): print(f"  {y}: {r:+.2f}%")
    OUT_DIR.mkdir(parents=True,exist_ok=True)
    with open(OUT_DIR/'cn_rotation_v7.json','w',encoding='utf-8') as f:
        json.dump({'performance':p,'trades':trades,'equity':[{'date':str(r.date),'total':r.total} for _,r in edf.iterrows()]},f,ensure_ascii=False,indent=2)
