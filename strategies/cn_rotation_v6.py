"""
CN-Rotation v6 — 绝对动量过滤 + 相对动量排名
Gary Antonacci Dual Momentum 风格
规则:
1. 如果A股宽基 ETF 的12月绝对动量为负 → 全仓黄金+债券
2. 否则: 排名选 top-6 权益 + 1黄金
3. 安全资产: 黄金>债券(选12月动量最高的2只)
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

CAT_MAP = {
    '510300.SH':'eq','510500.SH':'eq','159915.SZ':'eq','510050.SH':'eq','159919.SZ':'eq',
    '512880.SH':'eq','512690.SH':'eq','512100.SH':'eq','512010.SH':'eq','512480.SH':'eq',
    '512800.SH':'eq','512660.SH':'eq','512720.SH':'eq','512170.SH':'eq','512890.SH':'eq',
    '159995.SZ':'eq','512580.SH':'eq',
    '518880.SH':'gold','518800.SH':'gold','159934.SZ':'gold','159937.SZ':'gold','518600.SH':'gold',
    '511010.SH':'bond','511260.SH':'bond','511220.SH':'bond','511380.SH':'bond',
}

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

def load_pool(codes):
    r={}
    for c in codes:
        code,mkt=c.split('.')
        df=load_day(mkt,code)
        if df is not None: r[c]=df
    return r

def mom(date,df,period):
    idx=df.index.get_loc(date)
    if idx<period: return np.nan
    return df.iloc[idx]['close']/df.iloc[idx-period]['close']-1

def run(data,codes):
    all_d=sorted(set.union(*[set(df.index[df.index>=START]) for df in data.values()]))
    fridays=[d for d in all_d if d.weekday()==4 and START<=d<=END]
    # 每月第一个周五
    monthly=[]
    for d in fridays:
        if not monthly or d.month!=monthly[-1].month:
            monthly.append(d)
    
    cash=1_000_000; holdings={}; trades=0; equity=[]
    print(f"CN-Rotation v6: {len(monthly)} monthly rebalances")
    
    for idx,date in enumerate(monthly):
        if idx%12==0:
            tv=cash+sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
            print(f"  {date.date()} total={tv:,.0f}")
        
        # 1. 绝对动量过滤: A股宽基 mom_12 > 0?
        eq_ok=True
        broad=['510300.SH','510500.SH','159915.SZ']
        pos_ct=0; tot_ct=0
        for c in broad:
            if c in data and date in data[c].index:
                m12=mom(date,data[c],252)
                if pd.notna(m12):
                    if m12>0: pos_ct+=1
                    tot_ct+=1
        eq_ok = pos_ct/max(tot_ct,1) >= 0.5 if tot_ct>0 else True
        
        # 2. 评分
        scores=[]
        for c in data:
            if c not in data or date not in data[c].index: continue
            m6=mom(date,data[c],126); m12=mom(date,data[c],252)
            cat=CAT_MAP.get(c,'?')
            if cat=='eq' and not eq_ok: continue  # 熊市不选权益
            
            # 相对动量分数
            sc=0
            if pd.notna(m6): sc+=m6*0.5
            if pd.notna(m12): sc+=m12*0.5
            if pd.notna(sc): scores.append((c,sc,cat))
        
        if not scores: continue
        scores.sort(key=lambda x:-x[1])
        
        # 3. 选择
        selected=[]
        if eq_ok:
            # 牛市: 5权益 + 1黄金
            eq_sel=[s for s in scores if s[2]=='eq'][:5]
            gold_sel=[s for s in scores if s[2]=='gold'][:1]
            bond_sel=[s for s in scores if s[2]=='bond'][:1]
            sel=eq_sel+gold_sel+bond_sel
            n=len(sel)
            for c,s,_ in sel[:8]:
                selected.append((c,1.0/n))
        else:
            # 熊市: 3黄金 + 3债券
            gold_sel=[s for s in scores if s[2]=='gold'][:3]
            bond_sel=[s for s in scores if s[2]=='bond'][:3]
            sel=gold_sel+bond_sel
            n=len(sel)
            for c,s,_ in sel:
                selected.append((c,1.0/n))
        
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
    cn=[]
    for v in pool['strategy_cn_rotation']['pools'].values(): cn.extend(v)
    data=load_pool(cn); print(f"Loaded {len(data)}")
    edf,trades=run(data,cn); p=perf(edf)
    print(f"\nAR: {p['annual_return']:+.2f}% | Sharpe: {p['sharpe']:.4f} | DD: {p['max_drawdown']:+.2f}% | Neg: {p['neg_years']}/{p['n_years']:.0f}")
    for y,r in sorted(p['annual_returns'].items()): print(f"  {y}: {r:+.2f}%")
    OUT_DIR.mkdir(parents=True,exist_ok=True)
    with open(OUT_DIR/'cn_rotation_v6.json','w',encoding='utf-8') as f:
        json.dump({'performance':p,'trades':trades,'equity':[{'date':str(r.date),'total':r.total} for _,r in edf.iterrows()]},f,ensure_ascii=False,indent=2)

if __name__=='__main__': main()
