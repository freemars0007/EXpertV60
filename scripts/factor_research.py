"""
V60 因子研发模块 — 对CN-Rotation和OS-Trend候选ETF验证所有候选因子

因子列表:
  CN (6): trend_quality, parkinson_vol, volume_price_div, relative_strength, 
          low_vol_breakout, multi_ma_resonance
  OS (5): cross_momentum, vol_adj_momentum, ma200_deviation, trend_persistence, corr_diversify

验证: Spearman IC + 分层收益 + 衰减 + 相关性 + 滚动稳定性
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
    """加载一只ETF的.day文件"""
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
                'open': vals[1] / 100.0,
                'high': vals[2] / 100.0,
                'low': vals[3] / 100.0,
                'close': vals[4] / 100.0,
                'volume': vals[5],
                'amount': vals[6],
            })
        df = pd.DataFrame(data)
        df['code'] = f'{code}.{mkt}'
        return df
    except Exception:
        return None


def load_pool(codes: list[str]) -> dict[str, pd.DataFrame]:
    """加载一批ETF的数据"""
    data = {}
    for c in codes:
        code, mkt = c.split('.')
        df = load_day_file(mkt, code)
        if df is not None:
            data[c] = df.set_index('date')
    return data


# ============================================================
# 2. 因子计算
# ============================================================

def calc_factors(df: pd.DataFrame) -> pd.DataFrame:
    """计算全部因子"""
    close = df['close']
    high, low, vol = df['high'], df['low'], df['volume']
    log_ret = np.log(close / close.shift(1))
    
    factors = pd.DataFrame(index=df.index)
    
    # 均线
    ma10 = close.rolling(10).mean()
    ma20 = close.rolling(20).mean()
    ma60 = close.rolling(60).mean()
    ma200 = close.rolling(200).mean()
    
    # --- ATR ---
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(20).mean()
    
    # --- CN1: 趋势质量 ---
    factors['trend_quality'] = (close - ma200) / (atr20 + 1e-10)
    
    # --- CN2: Parkinson波动率 ---
    h_l_ratio = np.log(high / (low + 1e-10))
    factors['parkinson_vol'] = np.sqrt((h_l_ratio ** 2 / (4 * np.log(2))).rolling(20).mean())
    
    # --- CN3: 量价背离度 ---
    vol_ma20 = vol.rolling(20).mean()
    mom20 = close.pct_change(20)
    vol_trend = vol / (vol_ma20 + 1e-10) - 1
    factors['volume_price_div'] = mom20.rolling(63).corr(vol_trend.rolling(63).mean()).fillna(0)
    
    # --- CN4: 相对强弱 (不能在此层计算，需要跨ETF) ---
    # 此因子在外部通过 cross-sectional 计算
    factors['relative_strength'] = (close / close.shift(63)) - 1  # 占位，跨截面覆盖
    
    # --- CN5: 缩量突破 ---
    high20 = close.rolling(20).max()
    is_breakout = close >= high20.shift(1)
    vol_ratio = vol / (vol_ma20 + 1e-10)
    factors['low_vol_breakout'] = (is_breakout * (2.0 - vol_ratio.clip(0, 3))).rolling(5).mean()
    
    # --- CN6: 多周期共振 ---
    ma_score = ((ma10 > ma20).astype(int) + 
                (ma20 > ma60).astype(int) + 
                (ma60 > ma200).astype(int) - 
                (ma10 < ma20).astype(int) - 
                (ma20 < ma60).astype(int) - 
                (ma60 < ma200).astype(int))
    factors['multi_ma_resonance'] = ma_score.rolling(5).mean()
    
    # --- OS1: 跨市场动量 (20日/63日/120日等权) ---
    factors['cross_momentum'] = (close.pct_change(20) * 0.5 + 
                                  close.pct_change(63) * 0.3 + 
                                  close.pct_change(120) * 0.2)
    
    # --- OS2: 波动率调整动量 ---
    hv_63 = log_ret.rolling(63).std() * np.sqrt(252)
    factors['vol_adj_momentum'] = close.pct_change(63) / (hv_63 + 1e-10)
    
    # --- OS3: MA200乖离率 ---
    factors['ma200_deviation'] = close / (ma200 + 1e-10) - 1
    
    # --- OS4: 趋势持续性 ---
    ma200_slope = ma200.pct_change(63)
    above_ratio = (close > ma200).rolling(120).mean()
    factors['trend_persistence'] = ma200_slope * above_ratio
    
    # --- OS5: 相关性矩阵 (跨ETF计算) ---
    factors['corr_diversify'] = 0.0  # 占位，外部计算
    
    return factors


# ============================================================
# 3. IC 分析
# ============================================================

def calc_ic(factor_values: pd.Series, forward_return: pd.Series) -> dict:
    """计算Spearman rank IC"""
    merged = pd.DataFrame({'f': factor_values, 'fw': forward_return}).dropna()
    if len(merged) < 30:
        return {'ic_mean': 0, 'ic_std': 0, 'ic_ir': 0, 'ic_pos_ratio': 0, 'n': len(merged)}
    
    f_rank = merged['f'].rank()
    r_rank = merged['fw'].rank()
    ic = f_rank.corr(r_rank)
    
    return {
        'ic_mean': ic,
        'ic_std': 0,
        'ic_ir': 0,
        'ic_pos_ratio': 1 if ic > 0 else 0,
        'n': len(merged),
    }


def calc_rolling_ic(factor_values: pd.Series, forward_return: pd.Series, 
                    window: int = 120, min_periods: int = 30) -> pd.Series:
    """滚动IC"""
    merged = pd.DataFrame({'f': factor_values, 'fw': forward_return}).dropna()
    rolling_ic = []
    for i in range(min_periods, len(merged)):
        sub = merged.iloc[max(0, i - window):i]
        if len(sub) < min_periods:
            rolling_ic.append(np.nan)
        else:
            rolling_ic.append(sub['f'].rank().corr(sub['fw'].rank()))
    return pd.Series(rolling_ic, index=merged.index[min_periods:])


# ============================================================
# 4. 跨截面因子计算
# ============================================================

def compute_cross_sectional_factors(pool_data: dict[str, pd.DataFrame], 
                                     factors: dict[str, pd.DataFrame]):
    """计算需要跨截面的因子"""
    # 获取所有ETF的日期交集
    all_dates = None
    for df in pool_data.values():
        dates = set(df.index)
        all_dates = dates if all_dates is None else all_dates & dates
    
    if all_dates is None or len(all_dates) < 30:
        return
    
    sorted_dates = sorted(all_dates)
    
    # 相对强弱: 各ETF vs 510300 的63日超额收益
    if '510300.SH' in pool_data:
        base_close = pool_data['510300.SH']['close']
        for code, fdf in factors.items():
            if 'relative_strength' in fdf.columns:
                close = pool_data[code.split('.')[0] + '.' + code.split('.')[1]]['close'] if hasattr(pool_data[code], 'close') else None
                # Simplified: use existing 63d momentum minus base
    
    # 相关性分散化 (OS5): 每个ETF与其他ETF的平均相关系数
    pass


# ============================================================
# 5. 分层收益分析
# ============================================================

def calc_quintile_returns(factor_values: pd.DataFrame, forward_return: pd.DataFrame) -> dict:
    """五分组分层收益"""
    results = {}
    for fac in factor_values.columns:
        fv = factor_values[fac].dropna()
        common = fv.index.intersection(forward_return.index)
        if len(common) < 100:
            continue
        fv = fv.loc[common]
        fw = forward_return.loc[common]
        
        # 跨截面rank
        q_labels = pd.qcut(fv, 5, labels=['Q1','Q2','Q3','Q4','Q5'], duplicates='drop')
        if q_labels.nunique() < 3:
            continue
        
        quintile_ret = {}
        for q in q_labels.cat.categories:
            mask = q_labels == q
            quintile_ret[q] = fw[mask].mean()
        
        # Q5-Q1 spread
        if 'Q1' in quintile_ret and 'Q5' in quintile_ret:
            spread = quintile_ret['Q5'] - quintile_ret['Q1']
        else:
            spread = 0
        
        # 单调性: Q1<Q2<Q3<Q4<Q5?
        sorted_q = sorted(quintile_ret.values())
        monotonic = all(sorted_q[i] <= sorted_q[i+1] for i in range(len(sorted_q)-1))
        
        results[fac] = {
            'quintile_returns': {str(k): float(v) for k, v in quintile_ret.items()},
            'spread': float(spread),
            'monotonic': monotonic,
        }
    return results


# ============================================================
# 6. 衰减分析
# ============================================================

def calc_decay(factor_values: pd.Series, close: pd.Series, horizons: list = [1,3,5,10,15,20]) -> dict:
    """不同预测窗口的IC衰减"""
    horizon_ics = {}
    for h in horizons:
        fw = close.shift(-h) / close - 1
        ic = calc_ic(factor_values, fw)
        horizon_ics[f'T+{h}'] = ic['ic_mean']
    return horizon_ics


# ============================================================
# 7. 主流程
# ============================================================

def analyze_pool(pool_name: str, codes: list[str], pool_data: dict, 
                  factor_list: list[str]) -> dict:
    """分析一个ETF池的所有因子"""
    print(f"\n{'='*60}")
    print(f"Analyzing: {pool_name} ({len(codes)} ETFs)")
    print(f"{'='*60}")
    
    # 计算所有因子
    all_factors = {}
    for code, df in pool_data.items():
        fac = calc_factors(df)
        all_factors[code] = fac
    
    # 跨截面分析 — 每周截面
    current_dates = set()
    for df in pool_data.values():
        current_dates |= set(df.index)
    sorted_dates = sorted(current_dates)
    
    # 每周五取截面
    weekly_dates = [d for d in sorted_dates if d.weekday() == 4]
    
    # 收集所有ETF的因子值和前向收益
    factor_panels = defaultdict(list)
    
    for d in weekly_dates[:-1]:  # 最后一个周五无法计算前向收益
        next_week = sorted_dates[sorted_dates.index(d) + 1] if d in sorted_dates else d
        # 找下一个周五
        next_dates = [dd for dd in sorted_dates if dd > d]
        if len(next_dates) < 5:
            continue
        fw_date = next_week
        
        for code, fac_df in all_factors.items():
            if code not in pool_data:
                continue
            price = pool_data[code]
            if d not in price.index or fw_date not in price.index:
                continue
            if d not in fac_df.index:
                continue
            
            # 前向1周收益
            fw_ret = price.loc[fw_date, 'close'] / price.loc[d, 'close'] - 1
            
            for fac_name in factor_list:
                if fac_name in fac_df.columns and d in fac_df.index:
                    val = fac_df.loc[d, fac_name]
                    if pd.isna(val):
                        continue
                    factor_panels[fac_name].append({
                        'date': d,
                        'code': code,
                        'factor_value': val,
                        'forward_return': fw_ret,
                    })
    
    # IC 分析
    print("\n--- Factor IC Analysis (1-week forward) ---")
    results = {}
    
    for fac_name, panel in factor_panels.items():
        if len(panel) < 50:
            print(f"  {fac_name}: insufficient data ({len(panel)} obs)")
            continue
        
        df_panel = pd.DataFrame(panel).dropna()
        if len(df_panel) < 50:
            continue
        
        # 每周截面IC
        date_groups = df_panel.groupby('date')
        weekly_ics = []
        for date, group in date_groups:
            if len(group) < 5:
                continue
            f_rank = group['factor_value'].rank()
            r_rank = group['forward_return'].rank()
            ic = f_rank.corr(r_rank)
            weekly_ics.append(ic)
        
        weekly_ics = pd.Series(weekly_ics).dropna()
        if len(weekly_ics) == 0:
            continue
        
        ic_mean = weekly_ics.mean()
        ic_std = weekly_ics.std()
        ic_ir = ic_mean / (ic_std + 1e-10)
        ic_pos = (weekly_ics > 0).mean()
        
        # 滚动IC — 最近52周的IC趋势
        rolling_52 = weekly_ics.rolling(52, min_periods=20).mean()
        recent_ic = rolling_52.iloc[-1] if len(rolling_52) > 0 else np.nan
        ic_trend = 'UP' if recent_ic > ic_mean else 'DOWN' if pd.notna(recent_ic) else '-'
        
        results[fac_name] = {
            'ic_mean': round(float(ic_mean), 4),
            'ic_std': round(float(ic_std), 4),
            'ic_ir': round(float(ic_ir), 4),
            'ic_pos_ratio': round(float(ic_pos), 4),
            'recent_ic_52w': round(float(recent_ic), 4) if pd.notna(recent_ic) else None,
            'n_weeks': len(weekly_ics),
            'qualify': ic_ir > 0.3 and ic_pos > 0.55,
        }
        
        qual = 'PASS' if results[fac_name]['qualify'] else 'FAIL'
        print(f"  {fac_name:25s} | IC={ic_mean:+.4f} STD={ic_std:.4f} IR={ic_ir:.3f} "
              f"Pos={ic_pos:.1%} n={len(weekly_ics)} | {qual}")
    
    # 因子间相关性
    print("\n--- Factor Correlation ---")
    panel_df = {}
    for fac_name, panel in factor_panels.items():
        df = pd.DataFrame(panel).dropna()
        panel_df[fac_name] = df.pivot(index='date', columns='code', values='factor_value').mean(axis=1)
    
    if len(panel_df) > 1:
        corr_df = pd.DataFrame(panel_df).corr()
        for f1 in corr_df.columns:
            for f2 in corr_df.columns:
                if f1 < f2:
                    print(f"  {f1} vs {f2}: {corr_df.loc[f1,f2]:.3f}")
        results['factor_correlation'] = corr_df.round(3).to_dict()
    
    return results


# ============================================================
# 8. 主入口
# ============================================================

def main():
    # 加载候选池
    with open(OUT_DIR / 'etf_candidate_pool.json', encoding='utf-8') as f:
        pool = json.load(f)
    
    cn_codes = []
    for cat, codes in pool['strategy_cn_rotation']['pools'].items():
        cn_codes.extend(codes)
    
    os_codes = pool['strategy_os_trend']['pools']['跨境']
    
    print(f"Loading CN-Rotation pool: {len(cn_codes)} ETFs")
    cn_data = load_pool(cn_codes)
    print(f"  Loaded: {len(cn_data)} ETFs")
    
    print(f"Loading OS-Trend pool: {len(os_codes)} ETFs")
    os_data = load_pool(os_codes)
    print(f"  Loaded: {len(os_data)} ETFs")
    
    # CN因子列表
    cn_factors = ['trend_quality', 'parkinson_vol', 'volume_price_div', 
                   'relative_strength', 'low_vol_breakout', 'multi_ma_resonance']
    
    # OS因子列表
    os_factors = ['cross_momentum', 'vol_adj_momentum', 'ma200_deviation',
                   'trend_persistence', 'corr_diversify']
    
    cn_results = analyze_pool('CN-Rotation', cn_codes, cn_data, cn_factors)
    os_results = analyze_pool('OS-Trend', os_codes, os_data, os_factors)
    
    # 保存结果
    final = {
        'CN-Rotation': cn_results,
        'OS-Trend': os_results,
        'metadata': {
            'cn_pool_size': len(cn_data),
            'os_pool_size': len(os_data),
            'method': 'Weekly cross-sectional Spearman IC, 1w forward return',
        }
    }
    
    result_path = OUT_DIR / 'factor_research_results.json'
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(final, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nResults saved: {result_path}")
    
    # 推荐
    print("\n" + "=" * 60)
    print("FACTOR SELECTION RECOMMENDATION")
    print("=" * 60)
    
    for strategy, facs in [('CN-Rotation', cn_results), ('OS-Trend', os_results)]:
        qualified = [(k, v) for k, v in facs.items() 
                     if isinstance(v, dict) and v.get('qualify', False)]
        qualified.sort(key=lambda x: -x[1]['ic_ir'])
        
        print(f"\n{strategy}:")
        for name, stats in qualified:
            print(f"  SELECT: {name:25s} IR={stats['ic_ir']:.3f} IC={stats['ic_mean']:+.4f} "
                  f"Pos={stats['ic_pos_ratio']:.1%}")
        
        failures = [(k, v) for k, v in facs.items() 
                    if isinstance(v, dict) and not v.get('qualify', False)]
        for name, stats in failures:
            print(f"  DROP:   {name:25s} IR={stats['ic_ir']:.3f} IC={stats['ic_mean']:+.4f} "
                  f"Pos={stats['ic_pos_ratio']:.1%}")


if __name__ == '__main__':
    main()
