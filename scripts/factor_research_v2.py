"""
V60 因子研发 v2 — 包含V17基准因子对比，综合排名选因子
计算: 周频截面Spearman IC + 相关性 + 衰减
"""
import struct
import json
import warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

VIPDOC = Path("D:/tools/hlzq/vipdoc")
OUT_DIR = Path("D:/EXpertbuddy/data")

# ============================================================
# 1. 数据加载
# ============================================================

def load_day_file(mkt: str, code: str) -> pd.DataFrame | None:
    pfx = 'sh' if mkt == 'SH' else 'sz'
    fpath = VIPDOC / mkt.lower() / 'lday' / f'{pfx}{code}.day'
    if not fpath.exists():
        return None
    try:
        raw = fpath.read_bytes()
        n = len(raw) // 32
        data = []
        for i in range(n):
            vals = struct.unpack('8I', raw[i*32:(i+1)*32])
            date = vals[0]
            if date < 19000000 or date > 21000000:
                continue
            y, m, d = date // 10000, (date // 100) % 100, date % 100
            data.append({
                'date': pd.Timestamp(y, m, d),
                'open': vals[1] / 100.0, 'high': vals[2] / 100.0,
                'low': vals[3] / 100.0, 'close': vals[4] / 100.0,
                'volume': vals[5], 'amount': vals[6],
            })
        df = pd.DataFrame(data)
        df = df.sort_values('date').set_index('date')
        return df
    except Exception as e:
        return None


def load_pool(codes):
    data = {}
    for c in codes:
        code, mkt = c.split('.')
        df = load_day_file(mkt, code)
        if df is not None:
            data[c] = df
    return data


# ============================================================
# 2. 因子计算（单ETF + 含V17基准）
# ============================================================

def calc_all_factors(df: pd.DataFrame) -> pd.DataFrame:
    """计算全部因子，包含V17基准"""
    close, high, low, vol = df['close'], df['high'], df['low'], df['volume']
    log_ret = np.log(close / close.shift(1))
    
    fac = pd.DataFrame(index=df.index)
    
    # 均线
    ma20 = close.rolling(20).mean()
    ma200 = close.rolling(200).mean()
    
    # ATR
    tr = pd.concat([high-low, (high-close.shift(1)).abs(), (low-close.shift(1)).abs()], axis=1).max(axis=1)
    atr20 = tr.rolling(20).mean()
    
    # --- V17基准因子 ---
    fac['roc_60'] = close.pct_change(60)           # 动量60日
    fac['roc_120'] = close.pct_change(120)          # 动量120日
    fac['hv_60'] = log_ret.rolling(60).std() * np.sqrt(252)  # 波动率60日
    fac['rsi_14'] = (close.diff().clip(0,None).rolling(14).mean() / 
                     (close.diff().abs().rolling(14).mean() + 1e-10) * 100)
    
    # --- 新候选因子 ---
    # CN1: 趋势质量
    fac['trend_quality'] = (close - ma200) / (atr20 + 1e-10)
    
    # CN2: Parkinson波动率
    hl_ln = np.log(high / (low + 1e-10))
    fac['parkinson_vol'] = np.sqrt((hl_ln**2 / (4*np.log(2))).rolling(20).mean())
    
    # CN3: 量价背离度
    vol_ma20 = vol.rolling(20).mean()
    mom20 = close.pct_change(20)
    fac['v_p_divergence'] = mom20.rolling(63).corr(vol.rolling(63).apply(lambda x: x.mean())).fillna(0)
    
    # CN4: 相对强弱 (63日)
    fac['relative_strength'] = close.pct_change(63)
    
    # CN5: 缩量突破
    is_break = close >= close.rolling(20).max().shift(1)
    v_ratio = vol / (vol_ma20 + 1e-10)
    fac['low_vol_break'] = (is_break * (2.0 - v_ratio.clip(0, 3))).rolling(5).mean()
    
    # CN6: 多周期共振
    ma10 = close.rolling(10).mean()
    ma60 = close.rolling(60).mean()
    score = ((ma10>ma20).astype(int) + (ma20>ma60).astype(int) + (ma60>ma200).astype(int)
             - (ma10<ma20).astype(int) - (ma20<ma60).astype(int) - (ma60<ma200).astype(int))
    fac['ma_resonance'] = score.rolling(5).mean()
    
    # OS1: 跨市场动量
    fac['cross_mom'] = close.pct_change(20)*0.5 + close.pct_change(63)*0.3 + close.pct_change(120)*0.2
    
    # OS2: 波动率调整动量
    fac['vol_adj_mom'] = close.pct_change(63) / (log_ret.rolling(63).std()*np.sqrt(252) + 1e-10)
    
    # OS3: MA200乖离
    fac['ma200_dev'] = close/(ma200+1e-10) - 1
    
    # OS4: 趋势持续性
    fac['trend_persist'] = ma200.pct_change(63) * (close>ma200).rolling(120).mean()
    
    return fac


# ============================================================
# 3. 周频截面IC分析
# ============================================================

def analyze_pool(pool_data: dict, factor_names: list[str]) -> dict:
    """周频截面IC + 滚动IC + 衰减"""
    
    # 确定共同日期范围
    all_dates = sorted(set.union(*(set(df.index) for df in pool_data.values())))
    print(f"  Date range: {all_dates[0]} ~ {all_dates[-1]}, {len(all_dates)} trading days")
    
    # 选择周五
    fridays = [d for d in all_dates if d.weekday() == 4]
    print(f"  Fridays: {len(fridays)}")
    
    # 计算所有因子
    all_facs = {code: calc_all_factors(df) for code, df in pool_data.items()}
    
    # 需要同时存在的代码
    available = set(pool_data.keys())
    
    # 截面分析
    results = {}
    for fname in factor_names:
        panel = []
        for i, d in enumerate(fridays[:-1]):
            nxt = fridays[i+1]  # 下一周五
            fws = []
            vals = []
            for code in available:
                facs = all_facs.get(code)
                prices = pool_data.get(code)
                if facs is None or prices is None:
                    continue
                if d not in facs.index or d not in prices.index:
                    continue
                if nxt not in prices.index:
                    continue
                fv = facs.loc[d, fname]
                if pd.isna(fv):
                    continue
                fw = prices.loc[nxt, 'close'] / prices.loc[d, 'close'] - 1
                vals.append(fv)
                fws.append(fw)
            
            if len(vals) < 5:
                continue
            
            # Spearman IC
            rv = pd.Series(vals).rank()
            rf = pd.Series(fws).rank()
            ic = rv.corr(rf)
            panel.append({'date': d, 'ic': ic, 'n': len(vals)})
        
        if len(panel) < 50:
            continue
        
        pdf = pd.DataFrame(panel)
        ics = pdf['ic'].dropna()
        
        if len(ics) < 30:
            continue
        
        ic_mean = ics.mean()
        ic_std = ics.std()
        ir = ic_mean / (ic_std + 1e-10)
        pos = (ics > 0).mean()
        
        # 滚动52周IC
        roll_ic = ics.rolling(52, min_periods=20).mean()
        recent = roll_ic.iloc[-1] if len(roll_ic) > 0 else np.nan
        
        # 滚动IC负值比
        roll_neg = (roll_ic < 0).mean() if len(roll_ic) > 0 else 0
        
        results[fname] = {
            'ic_mean': round(float(ic_mean), 5),
            'ic_std': round(float(ic_std), 5),
            'ic_ir': round(float(ir), 5),
            'ic_pos': round(float(pos), 5),
            'recent_ic': round(float(recent), 5) if pd.notna(recent) else None,
            'roll_neg_ratio': round(float(roll_neg), 5),
            'n_weeks': len(ics),
        }
    
    return results


def calc_factor_correlation(pool_data, factor_names, all_facs):
    """计算因子间截面平均值的相关性"""
    # 对每个因子，计算每周截面平均值
    weeks = [d for d in sorted(set.union(*(set(df.index) for df in pool_data.values()))) 
             if d.weekday() == 4]
    
    fac_weekly = {f: [] for f in factor_names}
    for d in weeks:
        for fname in factor_names:
            vals = []
            for code, facs in all_facs.items():
                if d in facs.index and code in pool_data and d in pool_data[code].index:
                    v = facs.loc[d, fname]
                    if pd.notna(v):
                        vals.append(v)
            if vals:
                fac_weekly[fname].append(np.mean(vals))
            else:
                fac_weekly[fname].append(np.nan)
    
    df_corr = pd.DataFrame(fac_weekly).corr()
    return df_corr


# ============================================================
# 4. 主流程
# ============================================================

def main():
    with open(OUT_DIR / 'etf_candidate_pool.json', encoding='utf-8') as f:
        pool = json.load(f)
    
    cn_codes = []
    for cat, codes in pool['strategy_cn_rotation']['pools'].items():
        cn_codes.extend(codes)
    os_codes = pool['strategy_os_trend']['pools']['跨境']
    
    print("Loading data...")
    cn_data = load_pool(cn_codes)
    os_data = load_pool(os_codes)
    print(f"  CN: {len(cn_data)}/{len(cn_codes)} ETFs loaded")
    print(f"  OS: {len(os_data)}/{len(os_codes)} ETFs loaded")
    
    # CN因子列表 (新因子 + V17基准)
    cn_factors = ['roc_60', 'roc_120', 'hv_60', 'rsi_14',   # V17基准
                  'trend_quality', 'parkinson_vol', 'v_p_divergence', 
                  'relative_strength', 'low_vol_break', 'ma_resonance']
    
    # OS因子列表
    os_factors = ['roc_60', 'roc_120', 'hv_60',             # 基准
                  'cross_mom', 'vol_adj_mom', 'ma200_dev', 'trend_persist']
    
    print("\n" + "=" * 70)
    print("CN-Rotation Factor IC Analysis")
    print("=" * 70)
    cn_results = analyze_pool(cn_data, cn_factors)
    
    print("\n" + "=" * 70)
    print("OS-Trend Factor IC Analysis")
    print("=" * 70)
    os_results = analyze_pool(os_data, os_factors)
    
    # 排名
    def print_ranking(title, results):
        ranked = sorted(results.items(), key=lambda x: -x[1]['ic_ir'])
        print(f"\n{title}")
        print(f"{'Factor':25s} {'IC':>8s} {'IR':>7s} {'Pos%':>6s} {'Neg%':>6s} {'Recent':>8s} {'N':>5s}")
        print("-" * 75)
        for name, stats in ranked:
            neg = stats.get('roll_neg_ratio', 0)
            recent = stats.get('recent_ic', 'N/A')
            recent_str = f"{recent:+.4f}" if isinstance(recent, (int,float)) and pd.notna(recent) else "-"
            print(f"{name:25s} {stats['ic_mean']:+8.4f} {stats['ic_ir']:+7.4f} "
                  f"{stats['ic_pos']:6.1%} {neg:6.1%} {recent_str:>8s} {stats['n_weeks']:5d}")
    
    print_ranking("CN-Rotation Factor Ranking", cn_results)
    print_ranking("OS-Trend Factor Ranking", os_results)
    
    # 相关性
    cn_all_facs = {code: calc_all_factors(df) for code, df in cn_data.items()}
    cn_corr = calc_factor_correlation(cn_data, cn_factors, cn_all_facs)
    print(f"\nCN Factor Correlation:")
    print(cn_corr.round(3).to_string())
    
    os_all_facs = {code: calc_all_factors(df) for code, df in os_data.items()}
    os_corr = calc_factor_correlation(os_data, os_factors, os_all_facs)
    print(f"\nOS Factor Correlation:")
    print(os_corr.round(3).to_string())
    
    # 保存
    final = {'CN-Rotation': cn_results, 'OS-Trend': os_results}
    with open(OUT_DIR / 'factor_results_v2.json', 'w', encoding='utf-8') as f:
        json.dump(final, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nSaved: {OUT_DIR / 'factor_results_v2.json'}")


if __name__ == '__main__':
    main()
