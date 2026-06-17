# perfect_rotation.py - calculate theoretical best/worst rotation return
import struct, pandas as pd
from pathlib import Path
import numpy as np

vipdoc = Path('D:/tools/hlzq/vipdoc')
codes = ['513100.SH','159915.SZ','510300.SH','518880.SH']

def load(mkt, code):
    pfx = 'sh' if mkt=='SH' else 'sz'
    fp = vipdoc / mkt.lower() / 'lday' / f'{pfx}{code}.day'
    if not fp.exists(): return None
    raw = fp.read_bytes(); n = len(raw)//32; dd = []
    for i in range(n):
        v = struct.unpack('8I', raw[i*32:(i+1)*32])
        if v[0] < 20170000: continue
        y,m,d = v[0]//10000, (v[0]//100)%100, v[0]%100
        dd.append({'date': pd.Timestamp(y,m,d), 'close': v[4]/100})
    return pd.DataFrame(dd).sort_values('date').set_index('date')

data = {}
for c in codes:
    code, mkt = c.split('.')
    df = load(mkt, code)
    if df is not None: data[c] = df

# Annual returns
annual = {}
for c in codes:
    df = data[c]
    annual[c] = {}
    for y in range(2017, 2026):
        try:
            yr = df.loc[str(y)]
            if len(yr) > 0:
                ret = yr.iloc[-1]['close'] / yr.iloc[0]['close'] - 1
                annual[c][y] = ret
        except:
            pass

names = {'513100.SH':'Nasdaq','159915.SZ':'ChiNext','510300.SH':'HS300','518880.SH':'Gold'}
print(f"{'Year':>6} {'Nasdaq':>9} {'ChiNext':>9} {'HS300':>9} {'Gold':>9} {'Best':>9} {'Worst':>9}")
print('-'*65)

best_rets, worst_rets, equal_rets = [], [], []
for y in range(2017, 2026):
    vals = {c: annual[c].get(y, 0) for c in codes}
    best = max(vals.values())
    worst = min(vals.values())
    eq = 0
    for c in codes: eq += 1 + vals[c]
    eq = eq / 4 - 1
    
    best_rets.append(best)
    worst_rets.append(worst)
    equal_rets.append(eq)
    
    print(f"{y:>6} ", end="")
    for c in codes: print(f"{vals[c]*100:+8.2f}%", end="")
    print(f" {best*100:+8.2f}% {worst*100:+8.2f}%")

# Cumulative
def compound(rets):
    v = 1.0
    for r in rets: v *= (1 + r)
    return v

tb = compound(best_rets)
tw = compound(worst_rets)
te = compound(equal_rets)
ny = 9

print(f"\n{'Result':>6} {'---':>9} {'---':>9} {'---':>9} {'---':>9}", end="")
print(f" {tb*100-100:+8.2f}% {tw*100-100:+8.2f}%")

cagr_b = (tb)**(1/ny)-1
cagr_w = (tw)**(1/ny)-1
cagr_e = (te)**(1/ny)-1
print(f"{'CAGR':>6} {'---':>9} {'---':>9} {'---':>9} {'---':>9}", end="")
print(f" {cagr_b*100:+8.2f}% {cagr_w*100:+8.2f}%")

print(f"\nEqual-weight (rebalance yearly): total={te*100-100:+.2f}%, CAGR={cagr_e*100:+.2f}%")
print(f"Perfect rotation (pick best yearly): CAGR={cagr_b*100:+.2f}%")
print(f"Worst rotation (pick worst yearly): CAGR={cagr_w*100:+.2f}%")
