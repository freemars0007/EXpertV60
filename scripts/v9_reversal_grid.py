# v9_reversal_grid.py - grid test reversal factor thresholds
import struct, warnings
warnings.filterwarnings('ignore')
from pathlib import Path; from collections import defaultdict
import numpy as np, pandas as pd

VIPDOC = Path('D:/tools/hlzq/vipdoc')
COST = 0.0015; START = pd.Timestamp('2018-01-01'); END = pd.Timestamp('2025-12-31')

CN_EQUITY = ['510300.SH','510500.SH','159915.SZ','510050.SH','159919.SZ','512880.SH','512690.SH','512100.SH','512010.SH','512480.SH','512800.SH','512660.SH','512720.SH','512170.SH','512890.SH','159995.SZ','512580.SH','159928.SZ','515880.SH']
CN_GOLD   = ['518880.SH','518800.SH','159934.SZ','159937.SZ','518600.SH']
CN_BOND   = ['511010.SH','511260.SH','511220.SH','511380.SH']
OS_EQ     = ['513100.SH','513500.SH','159941.SZ','159632.SZ','513520.SH','513300.SH']
ELASTIC_CANDIDATES = ['588000.SH','512480.SH','515880.SH','159915.SZ','512100.SH','159995.SZ','512660.SH','512720.SH','512880.SH','159819.SZ','515050.SH','516160.SH','159869.SZ','159808.SZ','516510.SH','512400.SH']
ALL = CN_EQUITY + CN_GOLD + CN_BOND + OS_EQ + ELASTIC_CANDIDATES
ELASTIC_ETFS = {'159915.SZ','512100.SH','512480.SH','512660.SH','512720.SH','159995.SZ','515880.SH','588000.SH','159819.SZ','515050.SH','516160.SH','159869.SZ','159808.SZ','516510.SH','512400.SH'}
CN_BULL_KEYS = {(1,1,1),(1,1,0),(1,0,1),(1,0,0)}

REGIME_MATRIX = {(1,1,1):{'os':0.45,'cn_eq':0.25,'cn_gold':0.25,'cn_bond':0.05},(1,1,0):{'os':0.55,'cn_eq':0.25,'cn_gold':0.10,'cn_bond':0.10},(1,0,1):{'os':0.15,'cn_eq':0.40,'cn_gold':0.40,'cn_bond':0.05},(1,0,0):{'os':0.10,'cn_eq':0.40,'cn_gold':0.30,'cn_bond':0.20},(0,1,1):{'os':0.40,'cn_eq':0.05,'cn_gold':0.50,'cn_bond':0.05},(0,1,0):{'os':0.45,'cn_eq':0.05,'cn_gold':0.35,'cn_bond':0.15},(0,0,1):{'os':0.05,'cn_eq':0.05,'cn_gold':0.80,'cn_bond':0.10},(0,0,0):{'os':0.05,'cn_eq':0.02,'cn_gold':0.35,'cn_bond':0.58}}

VAL_INDEX_MAP = {'510300.SH':'沪深300','510050.SH':'上证50','51919.SZ':'沪深300','510500.SH':'中证500','512880.SH':'中证500','512800.SH':'上证50','512010.SH':'上证50','512690.SH':'沪深300','512890.SH':'上证红利','159915.SZ':'创业板50','512100.SH':'中证1000','512660.SH':'中证1000','512720.SH':'中证1000','512170.SH':'创业板50','159995.SZ':'创业板50','512580.SH':'中证500','159928.SZ':'沪深300','515880.SH':'中证1000','512480.SH':'创业板50','588000.SH':'创业板50','159819.SZ':'创业板50','515050.SH':'中证500','516160.SH':'创业板50','159869.SZ':'中证1000','159808.SZ':'创业板50','516510.SH':'创业板50','512400.SH':'上证50'}

_val_master = None
def _load_val():
    global _val_master
    if _val_master is None:
        try: _val_master = pd.read_csv(Path('D:/EXpertbuddy/data/index_valuation_master.csv'), parse_dates=['date'])
        except: pass
    return _val_master

def get_pe_pct(date, code):
    vm = _load_val()
    if vm is None: return None
    idx = VAL_INDEX_MAP.get(code)
    if idx is None: return None
    d = vm[(vm['index']==idx)&(vm['date']==pd.Timestamp(date))]['PE_pct']
    if len(d)==0: return None
    return d.iloc[0]

def load(mkt, code):
    pfx = 'sh' if mkt=='SH' else 'sz'
    fp = VIPDOC / mkt.lower() / 'lday' / f'{pfx}{code}.day'
    if not fp.exists(): return None
    raw = fp.read_bytes(); n = len(raw)//32; dd = []
    for i in range(n):
        v = struct.unpack('8I', raw[i*32:(i+1)*32])
        if v[0] < 19000000: continue
        y,m,d = v[0]//10000,(v[0]//100)%100,v[0]%100
        dd.append({'date': pd.Timestamp(y,m,d), 'open': v[1]/100, 'high': v[2]/100, 'low': v[3]/100, 'close': v[4]/100, 'volume': v[5], 'amount': v[6]})
    return pd.DataFrame(dd).sort_values('date').set_index('date')

print('Loading...')
data = {}
for c in ALL:
    code, mkt = c.split('.'); df = load(mkt, code)
    if df is not None: data[c] = df
print(f'  Loaded {len(data)} ETFs')

all_d = sorted(set.union(*[set(df.index[df.index>=START]) for df in data.values()]))
weekly = [d for d in all_d if d.weekday()==4 and d>=START and d<=END]

def cn_breadth(dt,dd):
    abv,tot=0,0
    for c in CN_EQUITY:
        if c not in dd or dt not in dd[c].index: continue
        df=dd[c]; idx=df.index.get_loc(dt); nd=min(200,idx+1)
        if nd<60: continue
        ma=df.iloc[idx-nd+1:idx+1]['close'].mean()
        if df.iloc[idx]['close']>ma: abv+=1
        tot+=1
    return abv/max(tot,1),tot>0

def os_bull(dt,dd):
    r='513100.SH'
    if r not in dd or dt not in dd[r].index: return False,0
    df=dd[r]; idx=df.index.get_loc(dt); nd=min(200,idx+1)
    if nd<60: return True,0
    return df.iloc[idx]['close']>df.iloc[idx-nd+1:idx+1]['close'].mean(),0

def gold_bull(dt,dd):
    r='518880.SH'; dfx=dd.get(r)
    if dfx is None or dt not in dfx.index: return True
    idx=dfx.index.get_loc(dt); nd=min(200,idx+1)
    if nd<60: return True
    return dfx.iloc[idx]['close']>dfx.iloc[idx-nd+1:idx+1]['close'].mean()

def gold_weak(dt,dd):
    r='518880.SH'; dfg=dd.get(r)
    if dfg is None or dt not in dfg.index: return False
    idx=dfg.index.get_loc(dt)
    if idx<63: return False
    return dfg.iloc[idx]['close']/dfg.iloc[idx-63]['close']-1 < -0.03

def cn_vol_pct(dt,dd,win=252):
    r='510300.SH'; dfx=dd.get(r)
    if dfx is None or dt not in dfx.index: return 50.0
    idx=dfx.index.get_loc(dt)
    if idx<42: return 50.0
    cr=dfx.iloc[idx-20:idx+1]['close'].pct_change().dropna()
    cv=cr.std()*np.sqrt(252) if len(cr)>5 else 0.30
    hv=[]; w=min(idx,win)
    for i in range(21,w,21):
        s=idx-i
        if s>=20:
            r=dfx.iloc[s-20:s+1]['close'].pct_change().dropna()
            if len(r)>10: hv.append(r.std()*np.sqrt(252))
    if len(hv)<5: return 50.0
    return sum(1 for v in hv if v<cv)/len(hv)*100

def os_score(dt,c,dd):
    if c not in dd or dt not in dd[c].index: return -999
    df=dd[c]; idx=df.index.get_loc(dt); px=df.iloc[idx]['close']
    if idx<120: return -999
    m6=px/df.iloc[idx-126]['close']-1; m12=px/df.iloc[idx-252]['close']-1 if idx>=252 else m6
    base=m6*0.6+m12*0.4
    if idx>=220:
        ma220=df.iloc[idx-219:idx+1]['close'].mean(); bias=px/ma220-1
        if bias<-0.10: rev=-bias; rw=min(max(0,0.05-m6)/0.05,1.0); return base*(1-rw*0.3)+rev*rw*0.5
    return base

def eq_mom_rev(dt,c,dd, pe_max, amp_min, mom_min):
    """含反转因子的评分"""
    if c not in dd or dt not in dd[c].index: return -999
    df=dd[c]; idx=df.index.get_loc(dt); px=df.iloc[idx]['close']
    s,nf=0,0
    for lag,w in [(21,0.30),(63,0.30),(126,0.25),(252,0.15)]:
        if idx>=lag: s+=(px/df.iloc[idx-lag]['close']-1)*w; nf+=1
    mom=s/max(nf,1)*4 if nf>0 else 0
    vpq=lvm=liq=0
    if idx>=20 and 'volume' in df.columns:
        vol_ma20=df.iloc[idx-19:idx+1]['volume'].mean()
        vpq=(df.iloc[idx]['volume']/max(vol_ma20,1)-1)*(px/df.iloc[idx-20]['close']-1 if idx>=20 else 0)
        amps=[(df.iloc[j]['high']-df.iloc[j]['low'])/max(df.iloc[j]['close'],0.01) for j in range(idx-19,idx+1)]
        lvm=(1.0/max(np.mean(amps) if amps else 0.05,0.001))*0.01
    if idx>=20 and 'amount' in df.columns:
        liq=np.log1p(df.iloc[idx-19:idx+1]['amount'].mean()/1e8)*0.01
    # 估值因子
    score=mom*0.45+vpq*0.25+lvm*0.25+liq*0.15
    pct=get_pe_pct(dt,c)
    if pct is not None: score+=max(0,1-pct/100)*1.5*0.15
    # 反转因子: 低PE+高波+转涨
    if idx>=21:
        mom21=px/df.iloc[idx-21]['close']-1
        avg_amp=np.mean([(df.iloc[j]['high']-df.iloc[j]['low'])/max(df.iloc[j]['close'],0.01) for j in range(idx-19,idx+1)]) if idx>=19 else 0
        if pct is not None and pct<pe_max and avg_amp>amp_min and mom21>mom_min:
            score+=(1-pct/100)*2.0
    return score

def momentum_adjust(dt,dd,bw):
    cm=sum(1 for c in CN_EQUITY[:3] if eq_mom_rev(dt,c,dd,20,0.025,0.02)>0)/3
    def ob(d,c,dd_):
        if c not in dd_ or d not in dd_[c].index: return -999
        df=dd_[c]; idx=df.index.get_loc(d); px=df.iloc[idx]['close']
        if idx<120: return -999
        m6=px/df.iloc[idx-126]['close']-1; m12=px/df.iloc[idx-252]['close']-1 if idx>=252 else m6
        return m6*0.6+m12*0.4
    osm=sum(1 for c in ['513100.SH','513500.SH'] if ob(dt,c,dd)>0)/2
    w=dict(bw); dr=max(1e-10,w['os']+w['cn_eq'])
    w['os']+=0.05*osm-0.05*cm; w['os']=max(0.05,min(0.80,w['os'])); w['cn_eq']=dr-w['os']
    return w

def vol_parity(dt,dd,bw):
    cvl,ovl=[],[]
    for c in CN_EQUITY[:5]:
        if c in dd and dt in dd[c].index:
            df=dd[c]; idx=df.index.get_loc(dt)
            if idx>=63: rets=df.iloc[idx-62:idx+1]['close'].pct_change().dropna(); cvl.append(rets.std()*np.sqrt(252))
    for c in ['513100.SH','513500.SH']:
        if c in dd and dt in dd[c].index:
            df=dd[c]; idx=df.index.get_loc(dt)
            if idx>=63: rets=df.iloc[idx-62:idx+1]['close'].pct_change().dropna(); ovl.append(rets.std()*np.sqrt(252))
    if not cvl or not ovl: return bw
    adj=np.clip(np.mean(cvl)/max(np.mean(ovl),1e-10),0.7,1.3)
    w=dict(bw); w['os']*=adj; w['cn_eq']*=(2-adj)
    s=w['os']+w['cn_eq']+w.get('cn_gold',0)+w.get('cn_bond',0)
    for k in w: w[k]/=max(s,1e-10)
    return w

def correlation_cb(dt,dd,bw,eh):
    if len(eh)<63: return bw
    cr,o_=[],[]
    for d_ in eh[-63:]:
        for ref,lst in [('510300.SH',cr),('513100.SH',o_)]:
            if ref in dd and d_ in dd[ref].index:
                df=dd[ref]; idx=df.index.get_loc(d_)
                if idx>0: lst.append(df.iloc[idx]['close']/df.iloc[idx-1]['close']-1)
    mn=min(len(cr),len(o_))
    if mn<30: return bw
    corr=np.corrcoef(cr[:mn],o_[:mn])[0,1]
    w=dict(bw)
    if corr>0.70: w['os']=max(0.05,w['os']-0.06); w['cn_eq']=max(0.02,w['cn_eq']-0.04); w['cn_gold']=w.get('cn_gold',0.05)+0.10
    elif corr<-0.10: w['os']=min(0.80,w['os']+0.04); w['cn_eq']=min(0.40,w['cn_eq']+0.06); w['cn_gold']=max(0.05,w.get('cn_gold',0.05)-0.10)
    s=sum(w.values())
    for k in w: w[k]/=max(s,1e-10)
    return w

def dd_cb(tv,pk,bw):
    d=(tv/max(pk,1)-1) if pk>0 else 0
    if d>-0.10: return bw
    w=dict(bw); eq=w['os']+w['cn_eq']
    if d<-0.20: w['os']*=0.25; w['cn_eq']*=0.25
    elif d<-0.15: w['os']*=0.50; w['cn_eq']*=0.50
    reduced=eq-(w['os']+w['cn_eq'])
    w['cn_gold']=w.get('cn_gold',0.05)+reduced*0.70; w['cn_bond']=w.get('cn_bond',0.05)+reduced*0.30
    s=sum(w.values())
    for k in w: w[k]/=max(s,1e-10)
    return w

def run_rev(pe_max, amp_min, mom_min):
    cash=1000000; holdings={}; tby=defaultdict(int); equity=[]; peak=1000000
    for dt in weekly:
        cn_b,_=cn_breadth(dt,data); os_b,_=os_bull(dt,data); g_b=gold_bull(dt,data)
        cn_s=1 if cn_b>0.50 else 0
        if cn_s==0 and cn_b>0.30:
            p8=[e['cn_b'] for e in equity[-8:] if 'cn_b' in e]
            if p8 and any(p<0.15 for p in p8):
                if cn_b-min(p8)>0.15: cn_s=1
        os_s=1 if os_b else 0; g_s=1 if g_b else 0; k=(cn_s,os_s,g_s)
        bw=dict(REGIME_MATRIX.get(k,REGIME_MATRIX[(0,0,0)]))
        is_db=(k==(1,1,1))
        if is_db and gold_weak(dt,data):
            rl=bw['cn_gold']-0.10
            if rl>0: bw['cn_gold']=0.10; es=bw['os']+bw['cn_eq']; bw['os']+=rl*bw['os']/es; bw['cn_eq']+=rl*bw['cn_eq']/es
        dsf=[e['date'] for e in equity[-63:]] if equity else []
        w=momentum_adjust(dt,data,bw); w=vol_parity(dt,data,w); w=correlation_cb(dt,data,w,dsf)
        tvv=cash+sum(holdings.get(c,0)*data[c].loc[dt]['close'] for c in holdings if c in data and dt in data[c].index)
        peak=max(peak,tvv); w=dd_cb(tvv,peak,w)
        pvs=[]
        for pc in ['513100.SH','510300.SH','518880.SH']:
            if pc in data and dt in data[pc].index:
                pdf=data[pc]; pidx=pdf.index.get_loc(dt)
                if pidx>=14:
                    pr=pdf.iloc[pidx-13:pidx+1]['close'].pct_change().dropna()
                    if len(pr)>5: pvs.append(pr.std()*np.sqrt(252))
        if pvs:
            cv_=np.mean(pvs); vs=max(0.20,min(1.0,0.20/max(cv_,1e-10)))
            if vs<1.0:
                for k_ in ['os','cn_eq','cn_gold']: w[k_]=w.get(k_,0)*vs
        vp=cn_vol_pct(dt,data,252)
        if k in CN_BULL_KEYS and vp<30:
            take=min(w.get('cn_bond',0),0.03)
            if take>0: w['cn_bond']=max(0,w.get('cn_bond',0)-take); w['cn_eq']=w.get('cn_eq',0)+take
            s_=sum(w.values())
            for k_ in w: w[k_]/=max(s_,1e-10)
        if g_b and (cn_s==0 or os_s==0):
            gm=0; gr='518880.SH'
            if gr in data and dt in data[gr].index:
                dg=data[gr]; ig=dg.index.get_loc(dt)
                if ig>=63: gm=dg.iloc[ig]['close']/dg.iloc[ig-63]['close']-1
            if gm>0.05:
                cg=w.get('cn_gold',0)
                if cg<0.35:
                    dft=0.35-cg; w['cn_gold']=0.35
                    bt=min(w.get('cn_bond',0),dft*0.5); w['cn_bond']=max(0,w.get('cn_bond',0)-bt)
                    rem=dft-bt
                    if rem>0:
                        es_=w['os']+w['cn_eq']
                        if es_>rem: w['os']-=rem*w['os']/es_; w['cn_eq']-=rem*w['cn_eq']/es_
        # Adaptive pool
        dyn_cn = list(CN_EQUITY)
        if is_db:
            cands=[]
            for c in ELASTIC_CANDIDATES:
                if c in data and dt in data[c].index:
                    cs=eq_mom_rev(dt,c,data,pe_max,amp_min,mom_min)
                    if cs>-999: cands.append((c,cs))
            cands.sort(key=lambda x:-x[1])
            for c,_ in cands[:3]:
                if c not in dyn_cn: dyn_cn.append(c)
        # Selection
        scn,sos=[],[]
        for c in dyn_cn:
            s=eq_mom_rev(dt,c,data,pe_max,amp_min,mom_min)
            if s>-999:
                if is_db and c in ELASTIC_ETFS: s+=0.01
                scn.append((c,s))
        scn.sort(key=lambda x:-x[1])
        for c in OS_EQ:
            s=os_score(dt,c,data)
            if s>-999: sos.append((c,s))
        sos.sort(key=lambda x:-x[1])
        # Dynamic positions
        if k==(1,1,1): no,nc,ng,nb=2,4,2,1
        elif k in {(1,1,0),(1,0,1),(0,1,1)}: no,nc,ng,nb=2,4,2,1
        elif k in {(1,0,0),(0,1,0)}: no,nc,ng,nb=2,3,2,1
        else: no,nc,ng,nb=1,2,2,1
        sel=[]
        if w.get('os',0)>0:
            n=min(no,len(sos))
            if n>0: sel+=[(c,w['os']/n) for c,_ in sos[:n]]
        if w.get('cn_eq',0)>0:
            n=min(nc,len(scn))
            if n>0: sel+=[(c,w['cn_eq']/n) for c,_ in scn[:n]]
        if w.get('cn_gold',0)>0:
            ag=[c for c in CN_GOLD if c in data and dt in data[c].index]; n=min(2,len(ag))
            if n>0: sel+=[(c,w['cn_gold']/n) for c in ag[:n]]
        if w.get('cn_bond',0)>0:
            ab=[c for c in CN_BOND if c in data and dt in data[c].index]; n=min(1,len(ab))
            if n>0: sel+=[(c,w['cn_bond']/n) for c in ab[:n]]
        if not sel: continue
        ss=set(s[0] for s in sel)
        hv=sum(holdings.get(c,0)*data[c].loc[dt]['close'] for c in holdings if c in data and dt in data[c].index)
        tv=cash+hv
        for c,sh in list(holdings.items()):
            if c not in ss and c in data and dt in data[c].index:
                cash+=sh*data[c].loc[dt]['close']*(1-COST); tby[dt.year]+=1; del holdings[c]
        hv=sum(holdings.get(c,0)*data[c].loc[dt]['close'] for c in holdings if c in data and dt in data[c].index); tv=cash+hv
        for code,tgt_wt in sel:
            if code not in data or dt not in data[code].index: continue
            px=data[code].loc[dt]['close']; tg=tv*tgt_wt; cur=holdings.get(code,0)*px; diff=tg-cur
            if code in holdings and holdings[code]>0:
                aw=cur/tv if tv>0 else 0
                if abs(aw-tgt_wt)/max(tgt_wt,0.01)<0.30: continue
            mt=tv*0.06
            if diff>mt:
                sh=int(diff/px); cst=sh*px*(1+COST)
                if cst<=cash: cash-=cst; holdings[code]=holdings.get(code,0)+sh; tby[dt.year]+=1
            elif diff<-mt and holdings.get(code,0)>0:
                sh=min(int(-diff/px),holdings[code]); cash+=sh*px*(1-COST); holdings[code]-=sh; tby[dt.year]+=1
        tvf=cash+sum(holdings.get(c,0)*data[c].loc[dt]['close'] for c in holdings if c in data and dt in data[c].index)
        equity.append({'date':dt,'total':tvf,'cn_b':cn_b})
    edf=pd.DataFrame(equity); edf['date']=pd.to_datetime(edf['date'])
    if len(edf)<10: return {}
    ad=pd.date_range(edf['date'].min(),edf['date'].max(),freq='B')
    d=edf.set_index('date').reindex(ad).ffill(); d['ret']=d['total'].pct_change()
    ny=(d.index[-1]-d.index[0]).days/365.25
    tr_=d['total'].iloc[-1]/d['total'].iloc[0]-1; ar_=(1+tr_)**(1/ny)-1
    av_=d['ret'].std()*np.sqrt(252); dd_=(d['total']/d['total'].cummax()-1).min()
    ann_=d['ret'].resample('YE').apply(lambda x:(1+x).prod()-1 if len(x)>0 else 0)
    tt=sum(tby.values())
    r19=r25=0
    for y,v in zip(ann_.index,ann_.values):
        ys=str(y)[:4]
        if ys=='2019': r19=round(float(v)*100,2)
        if ys=='2025': r25=round(float(v)*100,2)
    return {'ar':round(ar_*100,2),'sh':round((ar_-0.02)/av_,4) if av_>0 else 0,'dd':round(dd_*100,2),'neg':int((ann_<0).sum()),'tpy':round(tt/ny,0),'r19':r19,'r25':r25}

# Grid
results=[]
for pe_max in [10, 15, 20, 25]:
    for amp_min in [0.020, 0.025, 0.030]:
        for mom_min in [0.01, 0.02, 0.03]:
            r=run_rev(pe_max, amp_min, mom_min)
            r['pe']=pe_max; r['amp']=amp_min; r['mom']=mom_min
            results.append(r)
            print(f'PE<{pe_max}% amp>{amp_min:.1%} mom>{mom_min:.0%} -> AR={r["ar"]:+6.2f}% SH={r["sh"]:.4f} DD={r["dd"]:+7.2f}% 19={r["r19"]:+6.2f}% 25={r["r25"]:+6.2f}% neg={r["neg"]}')

ars=[r['ar'] for r in results]; shs=[r['sh'] for r in results]; dds=[r['dd'] for r in results]
def nrm(v): return [(x-min(v))/max(1,max(v)-min(v)) for x in v]
for i,r in enumerate(results):
    r['score']=round(nrm(ars)[i]*0.30+nrm(shs)[i]*0.25+(1-nrm(dds)[i])*0.15+(1-r['neg']/8)*0.15+nrm([x['r19'] for x in results])[i]*0.10+nrm([x['r25'] for x in results])[i]*0.05,3)

results.sort(key=lambda r:-r['score'])
print(f'\nPE< amp> mom> {"AR":>7} {"Sharpe":>8} {"DD":>7} {"Neg":>4} {"2019":>7} {"2025":>7} {"Score":>6}')
for r in results[:10]:
    print(f'PE<{r["pe"]:>3}% amp>{r["amp"]:.1%} mom>{r["mom"]:.0%} {r["ar"]:+7.2f}% {r["sh"]:8.4f} {r["dd"]:+7.2f}% {r["neg"]:>4} {r["r19"]:+7.2f}% {r["r25"]:+7.2f}% {r["score"]:>6.3f}')

best=results[0]
print(f'\nBest: PE<{best["pe"]}% amp>{best["amp"]:.1%} mom>{best["mom"]:.0%} AR={best["ar"]:+.2f}%')
print(f'Baseline (no reversal): AR=13.07% 2019=16.15% 2025=16.22%')
