# p2_quick_test.py - inline P2 test
import struct, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd

VIPDOC = Path('D:/tools/hlzq/vipdoc')
START, END = pd.Timestamp('2018-01-01'), pd.Timestamp('2025-12-31')
COST = 0.0015

CN_EQUITY = ['510300.SH','510500.SH','159915.SZ','510050.SH','159919.SZ',
             '512880.SH','512690.SH','512100.SH','512010.SH','512480.SH',
             '512800.SH','512660.SH','512720.SH','512170.SH','512890.SH',
             '159995.SZ','512580.SH']
CN_GOLD   = ['518880.SH','518800.SH','159934.SZ','159937.SZ','518600.SH']
CN_BOND   = ['511010.SH','511260.SH','511220.SH','511380.SH']
OS_EQ     = ['513100.SH','513500.SH','159941.SZ','159632.SZ','513520.SH','513300.SH']
ALL_CODES = CN_EQUITY + CN_GOLD + CN_BOND + OS_EQ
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
    raw = fp.read_bytes(); n = len(raw)//32
    dd = []
    for i in range(n):
        v = struct.unpack('8I', raw[i*32:(i+1)*32])
        if v[0] < 19000000: continue
        y,m,d = v[0]//10000, (v[0]//100)%100, v[0]%100
        dd.append({'date': pd.Timestamp(y,m,d), 'close': v[4]/100})
    return pd.DataFrame(dd).sort_values('date').set_index('date')

print('Loading...')
data = {}
for c in ALL_CODES:
    code, mkt = c.split('.')
    df = load_day(mkt, code)
    if df is not None: data[c] = df
print(f'Loaded {len(data)} ETFs')

all_d = sorted(set.union(*[set(df.index[df.index>=START]) for df in data.values()]))
weekly = [d for d in all_d if d.weekday()==4 and START<=d<=END]

ref_df = data.get('510300.SH')
def vol_pct_fast(date, window_days):
    if ref_df is None or date not in ref_df.index: return 50.0
    idx = ref_df.index.get_loc(date)
    if idx < 42: return 50.0
    cur = ref_df.iloc[idx-20:idx+1]['close'].pct_change().dropna()
    cv = cur.std()*np.sqrt(252) if len(cur)>5 else 0.30
    hv = []; w = min(idx, window_days)
    for i in range(21, w, 21):
        s = idx - i
        if s >= 20:
            r = ref_df.iloc[s-20:s+1]['close'].pct_change().dropna()
            if len(r)>10: hv.append(r.std()*np.sqrt(252))
    if len(hv)<5: return 50.0
    return sum(1 for v in hv if v<cv)/len(hv)*100

def cn_breadth(dt, dd):
    abv,tot=0,0
    for c in CN_EQUITY:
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
    r='518880.SH'
    if r not in dd or dt not in dd[r].index: return True
    df=dd[r]; idx=df.index.get_loc(dt); nd=min(200,idx+1)
    if nd<60: return True
    return df.iloc[idx]['close']>df.iloc[idx-nd+1:idx+1]['close'].mean()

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
    m6=px/df.iloc[idx-126]['close']-1
    m12=px/df.iloc[idx-252]['close']-1 if idx>=252 else m6
    base=m6*0.6+m12*0.4
    if idx>=220:
        ma220=df.iloc[idx-219:idx+1]['close'].mean(); bias=px/ma220-1
        if bias<-0.10: rev=-bias; rw=min(max(0,0.05-m6)/0.05,1.0); return base*(1-rw*0.3)+rev*rw*0.5
    return base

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

def run_p2q(window_days, pct_threshold, boost_amount):
    cash=1000000; holdings={}; tby=defaultdict(int); equity=[]; peak=1000000
    for date in weekly:
        cn_b,_=cn_breadth(date,data); os_b,_=os_bull(date,data); g_b=gold_bull(date,data)
        cn_s=1 if cn_b>0.50 else 0
        if cn_s==0 and cn_b>0.30:
            past_8w=[e['cn_b'] for e in equity[-8:] if 'cn_b' in e]
            if past_8w and any(p<0.15 for p in past_8w):
                if cn_b-min(past_8w)>0.15: cn_s=1
        os_s=1 if os_b else 0; g_s=1 if g_b else 0
        base_w=dict(REGIME_MATRIX.get((cn_s,os_s,g_s),REGIME_MATRIX[(0,0,0)]))

        dates_so_far=[e['date'] for e in equity[-63:]] if equity else []
        w=momentum_adjust(date,data,base_w)
        w=vol_parity(date,data,w)
        w=correlation_cb(date,data,w,dates_so_far)

        # P2
        vp=vol_pct_fast(date,window_days)
        if (cn_s,os_s,g_s) in CN_BULL_KEYS and vp<pct_threshold:
            take=min(w.get('cn_bond',0),boost_amount)
            if take>0: w['cn_bond']=max(0,w.get('cn_bond',0)-take); w['cn_eq']=w.get('cn_eq',0)+take
            s_=sum(w.values())
            for k in w: w[k]/=max(s_,1e-10)

        tvv=cash+sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
        peak=max(peak,tvv); w=dd_cb(tvv,peak,w)

        pvs=[]
        for pc in ['513100.SH','510300.SH','518880.SH']:
            if pc in data and date in data[pc].index:
                pdf=data[pc]; pidx=pdf.index.get_loc(date)
                if pidx>=14:
                    prets=pdf.iloc[pidx-13:pidx+1]['close'].pct_change().dropna()
                    if len(prets)>5: pvs.append(prets.std()*np.sqrt(252))
        if pvs:
            cv=np.mean(pvs); vs=max(0.20,min(1.0,0.20/max(cv,1e-10)))
            if vs<1.0:
                for k in ['os','cn_eq','cn_gold']: w[k]=w.get(k,0)*vs

        if g_b and (cn_s==0 or os_s==0):
            gm=0; gr='518880.SH'
            if gr in data and date in data[gr].index:
                dg=data[gr]; ig=dg.index.get_loc(date)
                if ig>=63: gm=dg.iloc[ig]['close']/dg.iloc[ig-63]['close']-1
            if gm>0.05:
                cg=w.get('cn_gold',0)
                if cg<0.35:
                    deficit=0.35-cg; w['cn_gold']=0.35
                    bt=min(w.get('cn_bond',0),deficit*0.5); w['cn_bond']=max(0,w.get('cn_bond',0)-bt)
                    rem=deficit-bt
                    if rem>0:
                        es=w['os']+w['cn_eq']
                        if es>rem: w['os']-=rem*w['os']/es; w['cn_eq']-=rem*w['cn_eq']/es

        scn,sos=[],[]
        for c in CN_EQUITY:
            s=eq_mom(date,c,data)
            if s>-900: scn.append((c,s))
        scn.sort(key=lambda x:-x[1])
        for c in OS_EQ:
            s=os_score(date,c,data)
            if s>-900: sos.append((c,s))
        sos.sort(key=lambda x:-x[1])

        sel=[]
        if w.get('os',0)>0:
            no=min(3,len(sos))
            if no>0: sel+=[(c,w['os']/no) for c,_ in sos[:no]]
        if w.get('cn_eq',0)>0:
            nc=min(5,len(scn))
            if nc>0: sel+=[(c,w['cn_eq']/nc) for c,_ in scn[:nc]]
        if w.get('cn_gold',0)>0:
            ag=[c for c in CN_GOLD if c in data and date in data[c].index]
            ng=min(2,len(ag))
            if ng>0: sel+=[(c,w['cn_gold']/ng) for c in ag[:ng]]
        if w.get('cn_bond',0)>0:
            ab=[c for c in CN_BOND if c in data and date in data[c].index]
            nb=min(1,len(ab))
            if nb>0: sel+=[(c,w['cn_bond']/nb) for c in ab[:nb]]
        if not sel: continue

        ss=set(s[0] for s in sel)
        hv=sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
        tv=cash+hv
        for c,sh in list(holdings.items()):
            if c not in ss and c in data and date in data[c].index:
                cash+=sh*data[c].loc[date]['close']*(1-COST); tby[date.year]+=1; del holdings[c]
        hv=sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
        tv=cash+hv
        for code,tgt_wt in sel:
            if code not in data or date not in data[code].index: continue
            px=data[code].loc[date]['close']; tg=tv*tgt_wt; cur=holdings.get(code,0)*px; diff=tg-cur
            if code in holdings and holdings[code]>0:
                aw=cur/tv if tv>0 else 0
                if abs(aw-tgt_wt)/max(tgt_wt,0.01)<0.20: continue
            mt=tv*0.04
            if diff>mt:
                sh=int(diff/px); cst=sh*px*(1+COST)
                if cst<=cash: cash-=cst; holdings[code]=holdings.get(code,0)+sh; tby[date.year]+=1
            elif diff<-mt and holdings.get(code,0)>0:
                sh=min(int(-diff/px),holdings[code]); cash+=sh*px*(1-COST); holdings[code]-=sh; tby[date.year]+=1
        tvf=cash+sum(holdings.get(c,0)*data[c].loc[date]['close'] for c in holdings if c in data and date in data[c].index)
        equity.append({'date':date,'total':tvf,'cn_b':cn_b})

    edf=pd.DataFrame(equity); edf['date']=pd.to_datetime(edf['date'])
    if len(edf)<10: return {}
    ad=pd.date_range(edf['date'].min(),edf['date'].max(),freq='B')
    d=edf.set_index('date').reindex(ad).ffill(); d['ret']=d['total'].pct_change()
    ny=(d.index[-1]-d.index[0]).days/365.25
    tr=d['total'].iloc[-1]/d['total'].iloc[0]-1; ar=(1+tr)**(1/ny)-1
    av=d['ret'].std()*np.sqrt(252); ddv=(d['total']/d['total'].cummax()-1).min()
    ann=d['ret'].resample('YE').apply(lambda x:(1+x).prod()-1 if len(x)>0 else 0)
    tt=sum(tby.values())
    r19=r25=0
    for y,v in zip(ann.index,ann.values):
        ys=str(y)[:4]
        if ys=='2019': r19=round(float(v)*100,2)
        if ys=='2025': r25=round(float(v)*100,2)
    return {'ar':round(ar*100,2),'sh':round((ar-0.02)/av,4) if av>0 else 0,
            'dd':round(ddv*100,2),'neg':int((ann<0).sum()),
            'tpy':round(tt/ny,0),'r19':r19,'r25':r25}

print('Baseline (P2 off):')
bl=run_p2q(126, 100, 0)
print(f'  AR={bl["ar"]:+.2f}% SH={bl["sh"]:.4f} DD={bl["dd"]:+.2f}% 19={bl["r19"]:+.2f}% 25={bl["r25"]:+.2f}%')

tests = [(126,25,0.05),(126,30,0.05),(252,30,0.05),(126,25,0.03),(252,25,0.05),(252,30,0.03)]
print(f'\n{"Win":>5} {"Pct<":>5} {"Boost":>6} {"AR":>7} {"Sharpe":>8} {"DD":>7} {"2019":>7} {"2025":>7} {"T/yr":>5}')
for w,p,b in tests:
    r=run_p2q(w,p,b)
    print(f'{w:>5}d {p:>4}% {b:>5.0%} {r["ar"]:+7.2f}% {r["sh"]:8.4f} {r["dd"]:+7.2f}% {r["r19"]:+7.2f}% {r["r25"]:+7.2f}% {r["tpy"]:>5.0f}')
