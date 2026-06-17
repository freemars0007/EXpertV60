# thursday_verify.py — 翰林回测：周四随机偏移 + 2025月度拆解
import struct, random, warnings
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
ALL = CN_EQUITY + CN_GOLD + CN_BOND + OS_EQ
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
        dd.append({'date': pd.Timestamp(y,m,d), 'close': v[4]/100, 'volume': v[5]})
    return pd.DataFrame(dd).sort_values('date').set_index('date')

print('Loading...')
data = {}
for c in ALL:
    code, mkt = c.split('.')
    df = load_day(mkt, code)
    if df is not None: data[c] = df
print(f'  Loaded {len(data)} ETFs')

all_d = sorted(set.union(*[set(df.index[df.index>=START]) for df in data.values()]))
all_biz = [d for d in all_d if d>=START and d<=END]

# Thursday dates
thu_dates = [d for d in all_biz if d.weekday()==3]

# Signal functions (same as v7)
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

def gold_weak(dt,dd):
    r='518880.SH'; df=dd.get(r)
    if df is None or dt not in df.index: return False
    idx=df.index.get_loc(dt)
    if idx<63: return False
    return df.iloc[idx]['close']/df.iloc[idx-63]['close']-1 < -0.03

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
    r='510300.SH'; df=dd.get(r)
    if df is None or dt not in df.index: return 50.0
    idx=df.index.get_loc(dt);   
    if idx<42: return 50.0
    cr=df.iloc[idx-20:idx+1]['close'].pct_change().dropna()
    cv=cr.std()*np.sqrt(252) if len(cr)>5 else 0.30
    hv=[]; w=min(idx,win)
    for i in range(21,w,21):
        s=idx-i
        if s>=20:
            r=df.iloc[s-20:s+1]['close'].pct_change().dropna()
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

def run_dates(dates, track_monthly=False):
    cash=1000000; holdings={}; tby=defaultdict(int); equity=[]; peak=1000000
    month_vals = {}  # {YYYY-MM: cumulative_return%}
    
    for date in dates:
        cn_b,_=cn_breadth(date,data); os_b,_=os_bull(date,data); g_b=gold_bull(date,data)
        cn_s=1 if cn_b>0.50 else 0
        if cn_s==0 and cn_b>0.30:
            past_8w=[e['cn_b'] for e in equity[-8:] if 'cn_b' in e]
            if past_8w and any(p<0.15 for p in past_8w):
                if cn_b-min(past_8w)>0.15: cn_s=1
        os_s=1 if os_b else 0; g_s=1 if g_b else 0
        key=(cn_s,os_s,g_s)
        base_w=dict(REGIME_MATRIX.get(key,REGIME_MATRIX[(0,0,0)]))
        
        if key==(1,1,1) and gold_weak(date,data):
            release=base_w['cn_gold']-0.10
            if release>0:
                base_w['cn_gold']=0.10
                eq_s=base_w['os']+base_w['cn_eq']
                base_w['os']+=release*base_w['os']/eq_s
                base_w['cn_eq']+=release*base_w['cn_eq']/eq_s
        
        dates_so_far=[e['date'] for e in equity[-63:]] if equity else []
        w=momentum_adjust(date,data,base_w)
        w=vol_parity(date,data,w)
        w=correlation_cb(date,data,w,dates_so_far)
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
            cv_=np.mean(pvs); vs=max(0.20,min(1.0,0.20/max(cv_,1e-10)))
            if vs<1.0:
                for k in ['os','cn_eq','cn_gold']: w[k]=w.get(k,0)*vs
        
        vp=cn_vol_pct(date,data,252)
        if key in CN_BULL_KEYS and vp<30:
            take=min(w.get('cn_bond',0),0.03)
            if take>0: w['cn_bond']=max(0,w.get('cn_bond',0)-take); w['cn_eq']=w.get('cn_eq',0)+take
            s_=sum(w.values())
            for k in w: w[k]/=max(s_,1e-10)
        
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
                        es_=w['os']+w['cn_eq']
                        if es_>rem: w['os']-=rem*w['os']/es_; w['cn_eq']-=rem*w['cn_eq']/es_
        
        scn,sos=[],[]
        for c in CN_EQUITY:
            s=eq_mom(date,c,data)
            if s>-900:
                if key==(1,1,1) and c in ELASTIC_ETFS: s+=0.01
                scn.append((c,s))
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
        
        if track_monthly:
            yyyymm = str(date.date())[:7]
            month_vals[yyyymm] = tvf
    
    edf=pd.DataFrame(equity); edf['date']=pd.to_datetime(edf['date'])
    if len(edf)<10: return {}
    ad=pd.date_range(edf['date'].min(),edf['date'].max(),freq='B')
    d=edf.set_index('date').reindex(ad).ffill(); d['ret']=d['total'].pct_change()
    ny=(d.index[-1]-d.index[0]).days/365.25
    tr=d['total'].iloc[-1]/d['total'].iloc[0]-1; ar=(1+tr)**(1/ny)-1
    av=d['ret'].std()*np.sqrt(252); ddv=(d['total']/d['total'].cummax()-1).min()
    ann=d['ret'].resample('YE').apply(lambda x:(1+x).prod()-1 if len(x)>0 else 0)
    tt=sum(tby.values())
    # Monthly returns
    monthly_ret = None
    if track_monthly:
        mdf = edf.set_index('date').resample('ME').last()
        mdf['monthly_ret'] = mdf['total'].pct_change()
        monthly_ret = {str(d_)[:7]: round(float(v)*100,2) 
                       for d_, v in zip(mdf.index, mdf['monthly_ret'].fillna(0))}
    return {'ar':round(ar*100,2),'sh':round((ar-0.02)/av,4) if av>0 else 0,
            'dd':round(ddv*100,2),'neg':int((ann<0).sum()),'tpy':round(tt/ny,0),
            'monthly': monthly_ret}

# ===== TEST 1: Random offset =====
print('\n' + '='*60)
print('测试1: 周四 ±2天 随机偏移 ×20')
print('='*60)

random.seed(42)
results_off = []
thu_dates_set = set(thu_dates)

for trial in range(20):
    selected = []
    for th in thu_dates:
        # Random offset -2 to +2 business days (skip weekends)
        candidates = []
        for offset in range(-2, 3):
            idx = all_biz.index(th) + offset
            if 0 <= idx < len(all_biz):
                d = all_biz[idx]
                # weekday check: must be Tue-Fri (0=Mon, avoid Mon and weekends)
                if d.weekday() in [1,2,3,4]:  # Tue, Wed, Thu, Fri
                    candidates.append(d)
        # Pick random from candidates
        selected.append(random.choice(candidates))
    selected = sorted(set(selected))
    p = run_dates(selected)
    p['trial'] = trial; p['n'] = len(selected)
    results_off.append(p)

off_ars = [r['ar'] for r in results_off]
off_shs = [r['sh'] for r in results_off]
off_dds = [r['dd'] for r in results_off]
off_negs = [r['neg'] for r in results_off]

print(f"\n{'Trial':>6} {'N':>4} {'AR':>7} {'Sharpe':>8} {'DD':>7} {'Neg':>4}")
print('-'*42)
for r in sorted(results_off, key=lambda x: -x['ar']):
    print(f"{r['trial']:>6} {r['n']:>4} {r['ar']:+7.2f}% {r['sh']:8.4f} {r['dd']:+7.2f}% {r['neg']:>4}")

print(f"\n统计:")
print(f"  AR:  均值={np.mean(off_ars):+.2f}%  标准差={np.std(off_ars):.2f}%  最低={min(off_ars):+.2f}%  最高={max(off_ars):+.2f}%")
print(f"  Sharpe: 均值={np.mean(off_shs):.4f}  标准差={np.std(off_shs):.4f}  最低={min(off_shs):.4f}")
print(f"  DD:  均值={np.mean(off_dds):+.2f}%  最差={min(off_dds):+.2f}%")

# Compare to Friday
fri_dates = [d for d in all_biz if d.weekday()==4]
fri_r = run_dates(fri_dates)
print(f"\n对比: 周五固定  AR={fri_r['ar']:+.2f}%  Sharpe={fri_r['sh']:.4f}  DD={fri_r['dd']:+.2f}%")
print(f"      周四固定  AR=15.06% (from previous run)")
print(f"      随机均值  AR={np.mean(off_ars):+.2f}% > 周五 {fri_r['ar']:+.2f}% ? {'是' if np.mean(off_ars)>fri_r['ar'] else '否'}")
print(f"      随机最低  AR={min(off_ars):+.2f}%")

# Check: how many random trials beat Friday?
beat_fri = sum(1 for a in off_ars if a > fri_r['ar'])
print(f"      超过周五的试验: {beat_fri}/20 ({beat_fri/20*100:.0f}%)")

# ===== TEST 2: 2025 Monthly Decomposition =====
print('\n' + '='*60)
print('测试2: 2025年月度收益拆解（周四 vs 周五）')
print('='*60)

thu_r = run_dates(thu_dates, track_monthly=True)
fri_r = run_dates(fri_dates, track_monthly=True)

months = sorted(set(list(thu_r.get('monthly',{}).keys()) + list(fri_r.get('monthly',{}).keys())))
months_2025 = [m for m in months if m.startswith('2025')]

print(f"\n{'月份':>8} {'周四':>7} {'周五':>7} {'差值':>7} {'说明'}")
print('-'*50)
cum_thu = 0; cum_fri = 0
for m in months_2025:
    th = thu_r['monthly'].get(m, 0)
    fr = fri_r['monthly'].get(m, 0)
    diff = th - fr
    cum_thu += th; cum_fri += fr
    note = ''
    if abs(diff) > 2: note = ' *** 显著差异' if abs(diff) > 2 else ''
    if diff > 1: note = ' 周四胜'
    elif diff < -1: note = ' 周五胜'
    print(f'{m:>8} {th:+7.2f}% {fr:+7.2f}% {diff:+7.2f}%{note}')

print(f"\n2025累计: 周四={cum_thu:+.2f}%  周五={cum_fri:+.2f}%  差值={cum_thu-cum_fri:+.2f}%")

# ===== TEST 3: VOLUME CHECK =====
print('\n' + '='*60)
print('测试3: 周四尾盘流动性（核心ETF近一年日均量）')
print('='*60)

# Check volume for key ETFs on Thursdays vs Fridays in 2024-2025
key_etfs = ['510300.SH', '513100.SH', '518880.SH', '159915.SZ']
for code in key_etfs:
    if code not in data: continue
    df = data[code]
    # Filter 2024-2025
    df24_25 = df.loc['2024-01-01':'2025-12-31']
    
    thu_vol = df24_25[df24_25.index.weekday==3]['volume'].mean()
    fri_vol = df24_25[df24_25.index.weekday==4]['volume'].mean()
    all_vol = df24_25['volume'].mean()
    
    # Estimate value traded (volume is in lots * 100 shares)
    name = {'510300.SH':'沪深300','513100.SH':'纳指ETF','518880.SH':'黄金ETF','159915.SZ':'创业板'}.get(code, code)
    print(f"  {name}({code}): 周四均量={thu_vol:,.0f}手  周五均量={fri_vol:,.0f}手  全域均量={all_vol:,.0f}手  周四/全域={thu_vol/all_vol*100:.1f}%")
