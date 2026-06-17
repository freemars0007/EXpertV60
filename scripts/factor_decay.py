"""
Factor decay half-life analysis
Measure: how fast does IC decay from signal generation day?
"""
import struct, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd

warnings.filterwarnings('ignore')
VIPDOC = Path("D:/tools/hlzq/vipdoc")
START, END = pd.Timestamp('2018-01-01'), pd.Timestamp('2025-12-31')

CN_EQUITY = ['510300.SH','510500.SH','159915.SZ','510050.SH','159919.SZ',
             '512880.SH','512690.SH','512100.SH','512010.SH','512480.SH',
             '512800.SH','512660.SH','512720.SH','512170.SH','512890.SH',
             '159995.SZ','512580.SH']
OS_EQ     = ['513100.SH','513500.SH','159941.SZ','159632.SZ','513520.SH','513300.SH']

def load_day(mkt, code):
    pfx = 'sh' if mkt == 'SH' else 'sz'
    fp = VIPDOC / mkt.lower() / 'lday' / f'{pfx}{code}.day'
    if not fp.exists(): return None
    raw = fp.read_bytes(); n = len(raw)//32; dd = []
    for i in range(n):
        v = struct.unpack('8I', raw[i*32:(i+1)*32])
        if v[0] < 19000000: continue
        y,m,d = v[0]//10000, (v[0]//100)%100, v[0]%100
        dd.append({'date': pd.Timestamp(y,m,d), 'close': v[4]/100, 'high': v[2]/100, 'low': v[3]/100})
    return pd.DataFrame(dd).sort_values('date').set_index('date')

print("Loading data...")
data = {}
for c in CN_EQUITY + OS_EQ:
    code, mkt = c.split('.')
    df = load_day(mkt, code)
    if df is not None: data[c] = df
print(f"  {len(data)} ETFs")

# ---- factor computation ----
def calc_factor(df, factor_name):
    close, high, low = df['close'], df['high'], df['low']
    
    if factor_name == 'trend_quality':
        ma200 = close.rolling(200, min_periods=60).mean()
        tr = pd.concat([high-low, (high-close.shift(1)).abs(), (low-close.shift(1)).abs()], axis=1).max(axis=1)
        atr20 = tr.rolling(20, min_periods=10).mean()
        return (close - ma200) / (atr20 + 1e-10)
    
    elif factor_name == 'roc_120':
        return close.pct_change(120)
    
    elif factor_name == 'ma200_dev':
        ma200 = close.rolling(200, min_periods=60).mean()
        return close / (ma200 + 1e-10) - 1
    
    elif factor_name == 'trend_persist':
        ma200 = close.rolling(200, min_periods=60).mean()
        return ma200.pct_change(63) * (close > ma200).rolling(120).mean()
    
    return pd.Series(np.nan, index=df.index)

def calc_factor_panel(factor_name, etf_list):
    """Cross-sectional daily factor values"""
    panel = {}
    for c in etf_list:
        if c in data:
            fac = calc_factor(data[c], factor_name)
            panel[c] = fac.dropna()
    return panel

def calc_ic_decay(panel, max_horizon=60):
    """Calculate IC at horizons 1..max_horizon"""
    common_dates = set.intersection(*[set(fac.index) for fac in panel.values()])
    common_dates = sorted(common_dates)
    
    horizon_ics = defaultdict(list)
    
    for d in common_dates:
        fvs = []
        for c, fac in panel.items():
            if d in fac.index:
                fvs.append(fac.loc[d])
        
        if len(fvs) < 5: continue
        
        fv_rank = pd.Series(fvs).rank()
        
        for h in range(1, max_horizon + 1):
            if d + pd.Timedelta(days=h) not in common_dates:
                # Find next available trading day within h+3 days
                future_dates = [fd for fd in common_dates if fd > d and fd <= d + pd.Timedelta(days=h+3)]
                if not future_dates: continue
                fd = future_dates[min(h-1, len(future_dates)-1)]
            else:
                fd = d + pd.Timedelta(days=h)
            
            fw_ret = []
            for c in panel:
                if c in data and d in data[c].index and fd in data[c].index:
                    ret = data[c].loc[fd, 'close'] / data[c].loc[d, 'close'] - 1
                    fw_ret.append(ret)
            
            if len(fw_ret) != len(fvs): continue
            
            fw_rank = pd.Series(fw_ret).rank()
            ic = fv_rank.corr(fw_rank)
            if pd.notna(ic):
                horizon_ics[h].append(ic)
    
    result = {}
    for h, ics in horizon_ics.items():
        avg_ic = np.mean(ics)
        result[h] = round(float(avg_ic), 6) if not np.isnan(avg_ic) else 0
    
    return result

def find_half_life(ic_dict):
    """Find horizon where IC drops to half of max"""
    max_ic = max(abs(v) for v in ic_dict.values())
    if max_ic < 0.001: return None, None
    
    max_h = max(ic_dict.keys())
    for h in sorted(ic_dict.keys()):
        if abs(ic_dict[h]) <= max_ic * 0.5:
            # Interpolate
            prev_h = h - 1
            if prev_h in ic_dict and abs(ic_dict[prev_h]) > max_ic * 0.5:
                # Linear interpolation
                t = (max_ic * 0.5 - abs(ic_dict[h])) / (abs(ic_dict[prev_h]) - abs(ic_dict[h]) + 1e-10)
                return round(prev_h + t * (h - prev_h), 1), max_ic
            return float(h), max_ic
    return None, max_ic

def main():
    print("\nFactor Decay Half-Life Analysis")
    print("=" * 60)
    
    factors = {
        'trend_quality': ('CN', CN_EQUITY, '趋势质量'),
        'roc_120': ('CN', CN_EQUITY, '120日动量'),
        'ma200_dev': ('OS', OS_EQ, 'MA200乖离'),
        'trend_persist': ('OS', OS_EQ, '趋势持续性'),
    }
    
    for fname, (pool_name, etf_list, description) in factors.items():
        print(f"\n{fname} ({description}) [{pool_name} pool]:")
        panel = calc_factor_panel(fname, etf_list)
        ic_decay = calc_ic_decay(panel, max_horizon=30)
        hl, max_ic = find_half_life(ic_decay)
        
        if hl:
            print(f"  Max IC: {max_ic:.5f}")
            print(f"  Half-life: {hl:.1f} trading days ({hl/5:.1f} weeks)")
            
            # Determine optimal frequency
            if hl < 5:
                verdict = "DAILY/WEEKLY — signal decays fast, need frequent rebalance"
            elif hl < 8:
                verdict = "WEEKLY — half-life ~1-1.5 weeks supports weekly rebalance"
            elif hl < 12:
                verdict = "BI-WEEKLY — signal persists ~2 weeks, bi-weekly is optimal"
            else:
                verdict = "MONTHLY or longer — signal is very persistent"
            print(f"  Verdict: {verdict}")
        else:
            print(f"  Signal too weak to determine half-life")
        
        # Show IC curve
        if ic_decay:
            points = list(range(1, 6))
            for h in points:
                ic_val = ic_decay.get(h, 0)
                bar = '#' * max(1, int(abs(ic_val) * 500))
                print(f"  T+{h:2d}: IC={ic_val:+.5f} {bar}")
    
    print(f"\n{'='*60}")
    print("SUMMARY: Which frequency does the signal support?")
    print(f"{'='*60}")
    
    # Average half-life across CN factors
    cn_hls = []
    for fname in ['trend_quality', 'roc_120']:
        panel = calc_factor_panel(fname, CN_EQUITY)
        ic_decay = calc_ic_decay(panel, max_horizon=30)
        hl, _ = find_half_life(ic_decay)
        if hl: cn_hls.append(hl)
    
    os_hls = []
    for fname in ['ma200_dev', 'trend_persist']:
        panel = calc_factor_panel(fname, OS_EQ)
        ic_decay = calc_ic_decay(panel, max_horizon=30)
        hl, _ = find_half_life(ic_decay)
        if hl: os_hls.append(hl)
    
    if cn_hls:
        print(f"  CN factors avg half-life: {np.mean(cn_hls):.1f} days ({np.mean(cn_hls)/5:.1f} weeks)")
    if os_hls:
        print(f"  OS factors avg half-life: {np.mean(os_hls):.1f} days ({np.mean(os_hls)/5:.1f} weeks)")
    
    overall = cn_hls + os_hls
    if overall:
        avg_hl = np.mean(overall)
        print(f"  Overall avg half-life: {avg_hl:.1f} days ({avg_hl/5:.1f} weeks)")
        if avg_hl >= 10:
            print("  => BI-WEEKLY is supported: signals remain effective for 2+ weeks")
        elif avg_hl >= 7:
            print("  => WEEKLY is optimal: signals decay within ~1.5 weeks")
        else:
            print("  => DAILY is needed: signals are very short-lived")

if __name__ == '__main__':
    main()
