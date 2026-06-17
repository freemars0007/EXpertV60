# v9_grid.py - A+C+D combined grid: equity exposure + vol target + aggressive matrix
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
ALL = CN_EQUITY + CN_GOLD + CN_BOND + OS_EQ
ELASTIC_ETFS = {'159915.SZ','512100.SH','512480.SH','512660.SH','512720.SH','159995.SZ'}
CN_BULL_KEYS = {(1,1,1),(1,1,0),(1,0,1),(1,0,0)}

REGIME_BASE = {
    (1,1,1): {'os':0.45,'cn_eq':0.25,'cn_gold':0.25,'cn_bond':0.05},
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
    r='518880.SH'
    if r not in dd or dt not in dd[r].index: return True
    df=dd[r]; idx=df.index.get_loc(dt); nd=min(200,idx+1)
    if nd<60: return True
    return df.iloc[idx]['close']>df.iloc[idx-nd+1:idx+1]['close'].mean()

def gold_weak(dt,dd):
    r='518880.SH'; dfg=dd.get(r)
    if dfg is None or dt not in dfg.index: return False
    idx=dfg.index.get_loc(dt)
    if idx<63: return False
    return dfg.iloc[idx]['close']/dfg.iloc[idx-63]['close']-1 < -0.03

def eq_mom(dt,c,dd):
    if c not in dd or dt not in dd[c].index: return -999
    df=dd[c]; idx=df.index.get_loc(dt); px=df.iloc[idx]['close']; s,nf=0,0
    for lag,w in [(21,0.30),(63,0.30),(126,0.25),(252,0.15)]:
        if idx>=lag: s+=(px/df.iloc[idx-lag]['close']-1)*w; nf+=1
    return s/max(nf,1)*4 if nf>0 else -999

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

def momentum_adjust(dt,dd,bw):
    cm=sum(1 for c in CN_EQUITY[:3] if eq_mom(dt,c,dd)>0)/3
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

def run_v9(regime, vol_target, vol_floor, gold_enhance_min, gold_enhance_mom):
    cash=1000000; holdings={}; tby=defaultdict(int); equity=[]; peak=1000000
    for dt in weekly:
        cn_b,_=cn_breadth(dt,data); os_b,_=os_bull(dt,data); g_b=gold_bull(dt,data)
        cn_s=1 if cn_b>0.50 else 0
        if cn_s==0 and cn_b>0.30:
            p8=[e['cn_b'] for e in equity[-8:] if 'cn_b' in e]
            if p8 and any(p<0.15 for p in p8):
                if cn_b-min(p8)>0.15: cn_s=1
        os_s=1 if os_b else 0; g_s=1 if g_b else 0
        k=(cn_s,os_s,g_s)
        bw=dict(regime.get(k, regime[(0,0,0)]))
        if k==(1,1,1) and gold_weak(dt,data):
            rl=bw['cn_gold']-0.10
            if rl>0: bw['cn_gold']=0.10; es=bw['os']+bw['cn_eq']; bw['os']+=rl*bw['os']/es; bw['cn_eq']+=rl*bw['cn_eq']/es
        dsf=[e['date'] for e in equity[-63:]] if equity else []
        w=momentum_adjust(dt,data,bw); w=vol_parity(dt,data,w); w=correlation_cb(dt,data,w,dsf)
        tvv=cash+sum(holdings.get(c,0)*data[c].loc[dt]['close'] for c in holdings if c in data and dt in data[c].index)
        peak=max(peak,tvv); w=dd_cb(tvv,peak,w)
        if vol_target is not None:
            pvs=[]
            for pc in ['513100.SH','510300.SH','518880.SH']:
                if pc in data and dt in data[pc].index:
                    pdf=data[pc]; pidx=pdf.index.get_loc(dt)
                    if pidx>=14:
                        pr=pdf.iloc[pidx-13:pidx+1]['close'].pct_change().dropna()
                        if len(pr)>5: pvs.append(pr.std()*np.sqrt(252))
            if pvs:
                cv_=np.mean(pvs); vs=max(vol_floor,min(1.0,vol_target/max(cv_,1e-10)))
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
            if gm>gold_enhance_mom:
                cg=w.get('cn_gold',0)
                if cg<gold_enhance_min:
                    dft=gold_enhance_min-cg; w['cn_gold']=gold_enhance_min
                    bt=min(w.get('cn_bond',0),dft*0.5); w['cn_bond']=max(0,w.get('cn_bond',0)-bt)
                    rem=dft-bt
                    if rem>0:
                        es_=w['os']+w['cn_eq']
                        if es_>rem: w['os']-=rem*w['os']/es_; w['cn_eq']-=rem*w['cn_eq']/es_
        scn,sos=[],[]
        for c in CN_EQUITY:
            s=eq_mom(dt,c,data)
            if s>-900:
                if k==(1,1,1) and c in ELASTIC_ETFS: s+=0.01
                scn.append((c,s))
        scn.sort(key=lambda x:-x[1])
        for c in OS_EQ:
            s=os_score(dt,c,data)
            if s>-900: sos.append((c,s))
        sos.sort(key=lambda x:-x[1])
        sel=[]
        if w.get('os',0)>0: no=min(2,len(sos))
        if no>0: sel+=[(c,w['os']/no) for c,_ in sos[:no]]
        if w.get('cn_eq',0)>0: nc=min(4,len(scn))
        if nc>0: sel+=[(c,w['cn_eq']/nc) for c,_ in scn[:nc]]
        if w.get('cn_gold',0)>0:
            ag=[c for c in CN_GOLD if c in data and dt in data[c].index]; ng=min(2,len(ag))
            if ng>0: sel+=[(c,w['cn_gold']/ng) for c in ag[:ng]]
        if w.get('cn_bond',0)>0:
            ab=[c for c in CN_BOND if c in data and dt in data[c].index]; nb=min(1,len(ab))
            if nb>0: sel+=[(c,w['cn_bond']/nb) for c in ab[:nb]]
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
    r19=r20=r25=0
    for y,v in zip(ann_.index,ann_.values):
        ys=str(y)[:4]
        if ys=='2019': r19=round(float(v)*100,2)
        if ys=='2020': r20=round(float(v)*100,2)
        if ys=='2025': r25=round(float(v)*100,2)
    return {'ar':round(ar_*100,2),'sh':round((ar_-0.02)/av_,4) if av_>0 else 0,'dd':round(dd_*100,2),'neg':int((ann_<0).sum()),'tpy':round(tt/ny,0),'r19':r19,'r20':r20,'r25':r25}

# ===== Matrices =====
M_CURRENT = dict(REGIME_BASE)
M_AGGRESSIVE = dict(M_CURRENT)
M_AGGRESSIVE.update({(1,1,1): {'os':0.50,'cn_eq':0.30,'cn_gold':0.15,'cn_bond':0.05}, (1,1,0): {'os':0.55,'cn_eq':0.30,'cn_gold':0.05,'cn_bond':0.10}, (1,0,1): {'os':0.15,'cn_eq':0.50,'cn_gold':0.30,'cn_bond':0.05}, (1,0,0): {'os':0.10,'cn_eq':0.50,'cn_gold':0.20,'cn_bond':0.20}})
M_ULTRA = dict(M_CURRENT)
M_ULTRA.update({(1,1,1): {'os':0.50,'cn_eq':0.35,'cn_gold':0.10,'cn_bond':0.05}, (1,1,0): {'os':0.55,'cn_eq':0.35,'cn_gold':0.05,'cn_bond':0.05}, (1,0,1): {'os':0.15,'cn_eq':0.55,'cn_gold':0.25,'cn_bond':0.05}, (1,0,0): {'os':0.10,'cn_eq':0.60,'cn_gold':0.20,'cn_bond':0.10}})

matrices = [('v8_base', M_CURRENT, 0.35, 0.05), ('A_agg', M_AGGRESSIVE, 0.30, 0.05), ('D_ultra', M_ULTRA, 0.20, 0.03)]
vol_configs = [(None, 0.0), (0.20, 0.20), (0.22, 0.15), (0.25, 0.10)]

results = []
for m_name, mtx, g_min, g_mom in matrices:
    for vt, vf in vol_configs:
        r = run_v9(mtx, vt, vf, g_min, g_mom)
        r['name'] = f'{m_name}_vt{vt}_vf{vf}'
        r['mtx'] = m_name; r['vt'] = vt; r['vf'] = vf
        results.append(r)
        print(f'{r["name"]:>22} AR={r["ar"]:+6.2f}% SH={r["sh"]:.4f} DD={r["dd"]:+7.2f}% neg={r["neg"]} 19={r["r19"]:+6.2f}% 20={r["r20"]:+6.2f}% 25={r["r25"]:+6.2f}% T={r["tpy"]:.0f}/yr')

# Score: AR*0.30 + Sharpe*0.25 + (1+DD/100)*0.15 + (1-neg/8)*0.15 + 2019*0.05 + 2025*0.05 + trades*0.05
ars=[r['ar'] for r in results]; shs=[r['sh'] for r in results]; dds=[r['dd'] for r in results]
def nrm(v): return [(x-min(v))/max(1,max(v)-min(v)) for x in v]
for i,r in enumerate(results):
    r['score']=round(nrm(ars)[i]*0.30+nrm(shs)[i]*0.25+(1-nrm(dds)[i])*0.15+(1-r['neg']/8)*0.15+nrm([x['r19'] for x in results])[i]*0.05+nrm([x['r25'] for x in results])[i]*0.05+nrm([-x['tpy'] for x in results])[i]*0.05,3)

results.sort(key=lambda r:-r['score'])
print(f'\n{"Config":>22} {"AR":>7} {"Sharpe":>8} {"DD":>7} {"Neg":>4} {"2019":>7} {"2025":>7} {"T/yr":>5} {"Score":>6}')
for r in results[:12]:
    print(f'{r["name"]:>22} {r["ar"]:+7.2f}% {r["sh"]:8.4f} {r["dd"]:+7.2f}% {r["neg"]:>4} {r["r19"]:+7.2f}% {r["r25"]:+7.2f}% {r["tpy"]:>5.0f} {r["score"]:>6.3f}')

best = results[0]
print(f'\nBest: {best["name"]} AR={best["ar"]:+.2f}% Sharpe={best["sh"]:.4f} DD={best["dd"]:+.2f}%')
print(f'Target: 18.0%  Gap: {18.0-best["ar"]:.2f}% remaining')
