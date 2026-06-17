# etf_pool_test.py — test adding 2-6 ETFs
import struct, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np, pandas as pd

VIPDOC = Path('D:/tools/hlzq/vipdoc')
START, END = pd.Timestamp('2018-01-01'), pd.Timestamp('2025-12-31')
COST = 0.0015

# Base pools
CN_EQUITY_BASE = ['510300.SH','510500.SH','159915.SZ','510050.SH','159919.SZ',
                   '512880.SH','512690.SH','512100.SH','512010.SH','512480.SH',
                   '512800.SH','512660.SH','512720.SH','512170.SH','512890.SH',
                   '159995.SZ','512580.SH']
CN_GOLD = ['518880.SH','518800.SH','159934.SZ','159937.SZ','518600.SH']
CN_BOND = ['511010.SH','511260.SH','511220.SH','511380.SH']
OS_EQ_BASE = ['513100.SH','513500.SH','159941.SZ','159632.SZ','513520.SH','513300.SH']

# Candidate additions
CN_CANDIDATES = ['588000.SH','159819.SZ','159928.SZ','515880.SH']  # 科创50,AI,消费,通信
OS_CANDIDATES = ['513030.SH']  # 德国ETF

ELASTIC_ETFS = {'159915.SZ','512100.SH','512480.SH','512660.SH','512720.SH','159995.SZ'}
CN_BULL_KEYS = {(1,1,1),(1,1,0),(1,0,1),(1,0,0)}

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

def cn_breadth(dt, dd, cn_list):
    abv,tot=0,0
    for c in cn_list:
        if c not in dd or dt not in dd[c].index: continue
        df=dd[c]; idx=df.index.get_loc(dt); nd=min(200,idx+1)
        if nd<60: continue
        ma=df.iloc[idx-nd+1:idx+1]['close'].mean()
        if df.iloc[idx]['close']>ma: abv+=1; tot+=1
        else: tot+=1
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

def momentum_adjust(dt,dd,bw,cn_list):
    cm=sum(1 for c in cn_list[:3] if eq_mom(dt,c,dd)>0)/3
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

def vol_parity(dt,dd,bw,cn_list):
    cvl,ovl=[],[]
    for c in cn_list[:5]:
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

def run_config(name, cn_eq_list, os_eq_list, n_os, n_cn, n_gold, n_bond, lazy_band, min_trade):
    all_codes = set(cn_eq_list + CN_GOLD + CN_BOND + os_eq_list)
    local_data = {c: data[c] for c in all_codes if c in data}
    
    all_d = sorted(set.union(*[set(df.index[df.index>=START]) for df in local_data.values()]))
    rebal = [d for d in all_d if d.weekday()==4 and d>=START and d<=END]
    
    cash = 1000000; holdings = {}; tby = defaultdict(int); equity = []; peak = 1000000
    
    for dt in rebal:
        cn_b,_ = cn_breadth(dt,local_data,cn_eq_list)
        os_b,_ = os_bull(dt,local_data); g_b = gold_bull(dt,local_data)
        cn_sig=1 if cn_b>0.50 else 0
        if cn_sig==0 and cn_b>0.30:
            p8=[e['cn_b'] for e in equity[-8:] if 'cn_b' in e]
            if p8 and any(p<0.15 for p in p8):
                if cn_b-min(p8)>0.15: cn_sig=1
        os_sig=1 if os_b else 0; g_sig=1 if g_b else 0
        k=(cn_sig,os_sig,g_sig)
        bw=dict(REGIME_MATRIX.get(k,REGIME_MATRIX[(0,0,0)]))
        if k==(1,1,1) and gold_weak(dt,local_data):
            rl=bw['cn_gold']-0.10
            if rl>0:
                bw['cn_gold']=0.10; es=bw['os']+bw['cn_eq']
                bw['os']+=rl*bw['os']/es; bw['cn_eq']+=rl*bw['cn_eq']/es
        dsf=[e['date'] for e in equity[-63:]] if equity else []
        w=momentum_adjust(dt,local_data,bw,cn_eq_list); w=vol_parity(dt,local_data,w,cn_eq_list)
        w=correlation_cb(dt,local_data,w,dsf)
        tvv=cash+sum(holdings.get(c,0)*local_data[c].loc[dt]['close'] for c in holdings if c in local_data and dt in local_data[c].index)
        peak=max(peak,tvv); w=dd_cb(tvv,peak,w)
        
        pvs=[]
        for pc in ['513100.SH','510300.SH','518880.SH']:
            if pc in local_data and dt in local_data[pc].index:
                pdf=local_data[pc]; pidx=pdf.index.get_loc(dt)
                if pidx>=14:
                    pr=pdf.iloc[pidx-13:pidx+1]['close'].pct_change().dropna()
                    if len(pr)>5: pvs.append(pr.std()*np.sqrt(252))
        if pvs:
            cv_=np.mean(pvs); vs=max(0.20,min(1.0,0.20/max(cv_,1e-10)))
            if vs<1.0:
                for k_ in ['os','cn_eq','cn_gold']: w[k_]=w.get(k_,0)*vs
        
        vp=cn_vol_pct(dt,local_data,252)
        if k in CN_BULL_KEYS and vp<30:
            take=min(w.get('cn_bond',0),0.03)
            if take>0: w['cn_bond']=max(0,w.get('cn_bond',0)-take); w['cn_eq']=w.get('cn_eq',0)+take
            s_=sum(w.values())
            for k_ in w: w[k_]/=max(s_,1e-10)
        
        if g_b and (cn_sig==0 or os_sig==0):
            gm=0; gr='518880.SH'
            if gr in local_data and dt in local_data[gr].index:
                dg=local_data[gr]; ig=dg.index.get_loc(dt)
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
        
        scn,sos=[],[]
        for c in cn_eq_list:
            s=eq_mom(dt,c,local_data)
            if s>-900:
                if k==(1,1,1) and c in ELASTIC_ETFS: s+=0.01
                scn.append((c,s))
        scn.sort(key=lambda x:-x[1])
        for c in os_eq_list:
            s=os_score(dt,c,local_data)
            if s>-900: sos.append((c,s))
        sos.sort(key=lambda x:-x[1])
        
        sel=[]
        if w.get('os',0)>0:
            no=min(n_os,len(sos))
            if no>0: sel+=[(c,w['os']/no) for c,_ in sos[:no]]
        if w.get('cn_eq',0)>0:
            nc=min(n_cn,len(scn))
            if nc>0: sel+=[(c,w['cn_eq']/nc) for c,_ in scn[:nc]]
        if w.get('cn_gold',0)>0:
            ag=[c for c in CN_GOLD if c in local_data and dt in local_data[c].index]
            ng=min(n_gold,len(ag))
            if ng>0: sel+=[(c,w['cn_gold']/ng) for c in ag[:ng]]
        if w.get('cn_bond',0)>0:
            ab=[c for c in CN_BOND if c in local_data and dt in local_data[c].index]
            nb=min(n_bond,len(ab))
            if nb>0: sel+=[(c,w['cn_bond']/nb) for c in ab[:nb]]
        if not sel: continue
        
        ss=set(s[0] for s in sel)
        hv=sum(holdings.get(c,0)*local_data[c].loc[dt]['close'] for c in holdings if c in local_data and dt in local_data[c].index)
        tv=cash+hv
        for c,sh in list(holdings.items()):
            if c not in ss and c in local_data and dt in local_data[c].index:
                cash+=sh*local_data[c].loc[dt]['close']*(1-COST); tby[dt.year]+=1; del holdings[c]
        hv=sum(holdings.get(c,0)*local_data[c].loc[dt]['close'] for c in holdings if c in local_data and dt in local_data[c].index); tv=cash+hv
        for code,tgt_wt in sel:
            if code not in local_data or dt not in local_data[code].index: continue
            px=local_data[code].loc[dt]['close']; tg=tv*tgt_wt; cur=holdings.get(code,0)*px; diff=tg-cur
            if code in holdings and holdings[code]>0:
                aw=cur/tv if tv>0 else 0
                if abs(aw-tgt_wt)/max(tgt_wt,0.01)<lazy_band: continue
            mt=tv*min_trade
            if diff>mt:
                sh=int(diff/px); cst=sh*px*(1+COST)
                if cst<=cash: cash-=cst; holdings[code]=holdings.get(code,0)+sh; tby[dt.year]+=1
            elif diff<-mt and holdings.get(code,0)>0:
                sh=min(int(-diff/px),holdings[code]); cash+=sh*px*(1-COST); holdings[code]-=sh; tby[dt.year]+=1
        tv2=cash+sum(holdings.get(c,0)*local_data[c].loc[dt]['close'] for c in holdings if c in local_data and dt in local_data[c].index)
        equity.append({'date':dt,'total':tv2,'cn_b':cn_b,'n':len(holdings)})
    
    edf=pd.DataFrame(equity); edf['date']=pd.to_datetime(edf['date'])
    if len(edf)<10: return {}
    ad=pd.date_range(edf['date'].min(),edf['date'].max(),freq='B')
    d=edf.set_index('date').reindex(ad).ffill(); d['ret']=d['total'].pct_change()
    ny=(d.index[-1]-d.index[0]).days/365.25
    tr_=d['total'].iloc[-1]/d['total'].iloc[0]-1; ar_=(1+tr_)**(1/ny)-1
    av_=d['ret'].std()*np.sqrt(252); dd_=(d['total']/d['total'].cummax()-1).min()
    ann_=d['ret'].resample('YE').apply(lambda x:(1+x).prod()-1 if len(x)>0 else 0)
    tt=sum(tby.values()); avg_n=sum(r['n'] for r in equity)/len(equity)
    r19=r20=r25=0
    for y,v in zip(ann_.index,ann_.values):
        ys=str(y)[:4]
        if ys=='2019': r19=round(float(v)*100,2)
        if ys=='2020': r20=round(float(v)*100,2)
        if ys=='2025': r25=round(float(v)*100,2)
    return {'name':name,'n_etfs':len(all_codes),'ar':round(ar_*100,2),
            'sh':round((ar_-0.02)/av_,4) if av_>0 else 0,'dd':round(dd_*100,2),
            'neg':int((ann_<0).sum()),'tpy':round(tt/ny,0),'avg_n':round(avg_n,1),
            'r19':r19,'r20':r20,'r25':r25}

# Load all data
print('Loading all ETF data...')
all_codes = set(CN_EQUITY_BASE + CN_GOLD + CN_BOND + OS_EQ_BASE + CN_CANDIDATES + OS_CANDIDATES)
data = {}
for c in all_codes:
    code, mkt = c.split('.')
    df = load_day(mkt, code)
    if df is not None: data[c] = df
print(f'Loaded {len(data)} ETFs')

# Test configurations
configs = []

# Baseline (32 ETFs, current params)
configs.append(('baseline_32', CN_EQUITY_BASE, OS_EQ_BASE, 3, 5, 2, 1, 0.20, 0.04))
# Reduced baseline (32 ETFs, reduced holdings + wider band)
configs.append(('reduced_32', CN_EQUITY_BASE, OS_EQ_BASE, 2, 4, 2, 1, 0.30, 0.06))
# +2 CN (588000 + 159819)
cf2 = CN_EQUITY_BASE + ['588000.SH','159819.SZ']
configs.append(('+2_A', cf2, OS_EQ_BASE, 2, 4, 2, 1, 0.30, 0.06))
# +2 CN different (159928 + 515880)
cf2b = CN_EQUITY_BASE + ['159928.SZ','515880.SH']
configs.append(('+2_B', cf2b, OS_EQ_BASE, 2, 4, 2, 1, 0.30, 0.06))
# +1 CN +1 OS
cf1 = CN_EQUITY_BASE + ['588000.SH']
os1 = OS_EQ_BASE + ['513030.SH']
configs.append(('+1CN+1OS', cf1, os1, 2, 4, 2, 1, 0.30, 0.06))
# +4 (all CN + OS)
cf4 = CN_EQUITY_BASE + CN_CANDIDATES
os4 = OS_EQ_BASE + OS_CANDIDATES
configs.append(('+4_all', cf4, os4, 2, 4, 2, 1, 0.30, 0.06))

print(f'\n{"配置":>12} {"ETF":>4} {"年化":>7} {"Sharpe":>8} {"回撤":>7} {"负年":>4} {"2019":>7} {"2020":>7} {"2025":>7} {"均持仓":>5} {"交易":>5}')
print('-'*90)
results = []
for name, cnl, osl, no, nc, ng, nb, lb, mt in configs:
    r = run_config(name, cnl, osl, no, nc, ng, nb, lb, mt)
    results.append(r)
    print(f'{r["name"]:>12} {r["n_etfs"]:>4} {r["ar"]:+7.2f}% {r["sh"]:8.4f} {r["dd"]:+7.2f}% {r["neg"]:>4} {r["r19"]:+7.2f}% {r["r20"]:+7.2f}% {r["r25"]:+7.2f}% {r["avg_n"]:>5.1f} {r["tpy"]:>5.0f}')
