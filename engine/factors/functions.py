"""因子计算引擎 — 矩阵化预计算

原则:
1. 所有因子只使用当前日期及之前数据 → 无前视偏差
2. 因子输出为 DataFrame, index=date, columns=code → 矩阵运算
3. 单因子函数可独立测试
"""
import numpy as np
import pandas as pd
from functools import lru_cache


# ============================================================
# 单因子计算函数 (纯函数, 可独立测试)
# ============================================================

def compute_returns(close: pd.Series, log: bool = False) -> pd.Series:
    """日收益率"""
    r = np.log(close / close.shift(1)) if log else close.pct_change()
    return r.fillna(0)


def compute_ma(close: pd.Series, window: int, min_periods: int = None) -> pd.Series:
    """简单移动均线 (只看当前和过去)"""
    return close.rolling(window=window, min_periods=min_periods or max(1, window // 3)).mean()


def compute_momentum_4win(close: pd.Series, weights: dict[int, float], scale: float = 4.0) -> pd.Series:
    """4窗口加权动量 (对齐v9逻辑)

    v9等效: sum((close/shifted-1)*w over available lags) / n_available * scale
    等价于: 可用窗口的加权平均收益 × 4

    Args:
        close: 价格序列
        weights: {lag_days: weight}, e.g. {21:0.30, 63:0.30, 126:0.25, 252:0.15}
        scale: 缩放因子 (v9用4.0)
    """
    mom = pd.Series(0.0, index=close.index)
    nf = pd.Series(0, index=close.index, dtype=int)

    for lag, w in weights.items():
        shifted = close.shift(lag)
        valid = shifted > 0
        mom[valid] += (close[valid] / shifted[valid] - 1) * w
        nf[valid] += 1

    # v9: s / max(nf, 1) * scale
    nf = nf.replace(0, 1)
    return mom / nf * scale


def compute_momentum(close: pd.Series, lag: int) -> pd.Series:
    """单一窗口动量 = 当天/滞后天 - 1"""
    shifted = close.shift(lag)
    return close / shifted.where(shifted > 0, np.nan) - 1


def compute_vqp(close: pd.Series, volume: pd.Series, window: int = 20) -> pd.Series:
    """量价冲击因子 (Volume-Price-Impact)

    VQP = (当日量/20日均量 - 1) × (20日动量)
    量增+价涨 → 正分; 量缩+价跌 → 负分
    """
    vol_ma = volume.rolling(window=window, min_periods=5).mean()
    vol_ratio = volume / vol_ma.where(vol_ma > 0, np.nan) - 1
    price_change = close / close.shift(window).where(close.shift(window) > 0, np.nan) - 1
    return vol_ratio * price_change


def compute_lvm(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 20, scale: float = 0.01) -> pd.Series:
    """低波动得分 (Low Volatility Merit)

    计算日内振幅的倒数 → 振幅越低, 得分越高
    LVM = 1 / mean(amplitude) × scale
    """
    amplitude = (high - low) / close.where(close > 0, 0.01)
    avg_amp = amplitude.rolling(window=window, min_periods=5).mean()
    return (1.0 / avg_amp.where(avg_amp > 0.001, 0.001)) * scale


def compute_liquidity(amount: pd.Series, window: int = 20, scale: float = 0.01) -> pd.Series:
    """流动性得分: log(20日均成交额/1e8) × scale"""
    avg_amount = amount.rolling(window=window, min_periods=5).mean()
    return np.log1p(avg_amount / 1e8) * scale


def compute_historical_volatility(close: pd.Series, window: int = 63, ann: bool = True) -> pd.Series:
    """历史波动率 (对数收益率)"""
    log_ret = np.log(close / close.shift(1))
    hv = log_ret.rolling(window=window, min_periods=20).std()
    if ann:
        hv *= np.sqrt(252)
    return hv


def compute_ma200_deviation(close: pd.Series) -> pd.Series:
    """MA200乖离率"""
    ma200 = compute_ma(close, 200, min_periods=60)
    return close / ma200.where(ma200 > 0, np.nan) - 1


def compute_ma200_above(close: pd.Series) -> pd.Series:
    """是否在MA200之上"""
    ma200 = compute_ma(close, 200, min_periods=60)
    return (close > ma200).astype(int)


def compute_trend_persistence(close: pd.Series) -> pd.Series:
    """趋势持续性 = MA200的63日变化率 × (MA200上方天数占比)"""
    ma200 = compute_ma(close, 200, min_periods=60)
    ma200_change = ma200.pct_change(63)
    above_ratio = compute_ma200_above(close).rolling(120, min_periods=30).mean()
    return ma200_change * above_ratio


def compute_ma_bias(close: pd.Series, window: int = 220) -> pd.Series:
    """MA220乖离率"""
    ma = compute_ma(close, window, min_periods=60)
    return close / ma.where(ma > 0, np.nan) - 1


def compute_pe_score(pe_pct: pd.Series, scale: float = 1.5) -> pd.Series:
    """PE分位 → 估值得分 (分位越低, 得分越高)"""
    return np.maximum(0, 1 - pe_pct / 100) * scale


def compute_breadth(close_df: pd.DataFrame, window: int = 200, min_k_bars: int = 60) -> pd.Series:
    """市场广度: MA200线上标的占比
    
    Args:
        close_df: DataFrame, columns=code, index=date, values=close
    """
    breadth = pd.Series(index=close_df.index, dtype=float)
    
    for i in range(len(close_df)):
        idx = close_df.index[i]
        nd = min(window, i + 1)
        if nd < min_k_bars:
            breadth.iloc[i] = np.nan
            continue
        
        # 只用当前及之前的数据计算MA
        window_data = close_df.iloc[i - nd + 1 : i + 1]
        mas = window_data.mean()
        
        # 当前价格 vs MA
        current_prices = close_df.iloc[i]
        above = current_prices > mas
        breadth.iloc[i] = above.sum() / len(above)
    
    return breadth


def compute_vol_percentile(close: pd.Series, window: int = 252, step: int = 21, min_samples: int = 5) -> pd.Series:
    """波动率滚动分位: 当前21日波动率在历史252日中的百分位
    
    只使用 <= 当前日期的历史数据
    """
    vol_pct = pd.Series(index=close.index, dtype=float)
    log_ret = np.log(close / close.shift(1))
    
    for i in range(len(close)):
        if i < 42:  # 需要至少2个完整的21日窗口
            vol_pct.iloc[i] = 50.0
            continue
        
        # 当前21日波动率
        cur_ret = log_ret.iloc[i - 20 : i + 1].dropna()
        if len(cur_ret) < 5:
            vol_pct.iloc[i] = 50.0
            continue
        cur_vol = cur_ret.std() * np.sqrt(252)
        
        # 历史波动率采样
        hist_vols = []
        w = min(i, window)
        for j in range(21, w, step):
            s = i - j
            if s >= 20:
                r = log_ret.iloc[s - 20 : s + 1].dropna()
                if len(r) > 10:
                    hist_vols.append(r.std() * np.sqrt(252))
        
        if len(hist_vols) < min_samples:
            vol_pct.iloc[i] = 50.0
        else:
            vol_pct.iloc[i] = sum(1 for v in hist_vols if v < cur_vol) / len(hist_vols) * 100
    
    return vol_pct


def compute_long_momentum(close: pd.Series, mode: str = 'months') -> pd.Series:
    """长端动量复合 (用户提议)
    
    Args:
        mode: 'days' = 按交易日 (1,3,5,20,60)
              'months' = 按月 (21,63,105,420,1260)
    权重: mom1×0.8 + mom3×0.6 + mom5×1.0 + mom20×2.0 + mom60×1.2
    """
    if mode == 'days':
        weights = {1: 0.8, 3: 0.6, 5: 1.0, 20: 2.0, 60: 1.2}
    else:
        weights = {21: 0.8, 63: 0.6, 105: 1.0, 420: 2.0, 1260: 1.2}
    total_w = sum(weights.values())
    mom = pd.Series(0.0, index=close.index)
    for lag, w in weights.items():
        shifted = close.shift(lag)
        valid = shifted > 0
        mom[valid] += (close[valid] / shifted[valid] - 1) * w
    return mom / total_w


def compute_correlation(close_a: pd.Series, close_b: pd.Series, window: int = 63, min_samples: int = 30) -> pd.Series:
    """两个系列的滚动相关性 (只看过去)"""
    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()
    corr = ret_a.rolling(window=window, min_periods=min_samples).corr(ret_b)
    return corr


# ============================================================
# 新因子: 风险调整动量 + 趋势质量
# ============================================================

def compute_risk_adjusted_momentum(close: pd.Series, window: int = 63) -> pd.Series:
    """风险调整动量 RAM = 窗口收益率 / 窗口年化波动率
    
    自动惩罚高波动标的, 奖励平稳上行趋势
    """
    ret = close / close.shift(window) - 1
    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(window=window, min_periods=20).std() * np.sqrt(252)
    ram = ret / vol.where(vol > 0.05, 0.05)  # 防止除以零
    return ram


def compute_trend_quality(close: pd.Series) -> pd.Series:
    """趋势质量: 综合趋势持续性 + 稳定性
    
    = 0.35 * MA200上方天数占比(120日)
    + 0.35 * MA50偏离度(标准化)
    + 0.30 * 回撤惩罚(63日)
    
    输出 0~1 连续值, 越高 = 趋势越健康
    """
    ma50 = close.rolling(50, min_periods=20).mean()
    ma200 = close.rolling(200, min_periods=60).mean()
    
    # 1. MA200上方占比 (120日)
    above_200 = (close > ma200).rolling(120, min_periods=30).mean()
    
    # 2. MA50偏离 (用20日std标准化)
    dev = (close - ma50) / close
    std20 = close.pct_change().rolling(20).std()
    norm_dev = dev / std20.where(std20 > 0.001, 0.001)
    # sigmoid: 0到1
    norm_score = 1.0 / (1.0 + np.exp(-2.0 * norm_dev))
    
    # 3. 63日回撤惩罚
    peak_63 = close.rolling(63, min_periods=20).max()
    dd_63 = close / peak_63 - 1
    dd_penalty = 1.0 / (1.0 + np.exp(15 * (dd_63 + 0.10)))  # sigmoid, DD<-10%时急剧下降
    
    tq = 0.35 * above_200 + 0.35 * norm_score + 0.30 * dd_penalty
    return tq.clip(0, 1)  # 限制在 0-1


def compute_sector_momentum(close: pd.Series, peer_returns: pd.Series, window: int = 63) -> pd.Series:
    """行业动量: 超额收益 vs 同类中位数 (改进版CSM)
    
    与csm的区别: 使用中位数而非均值, 对异常值更稳健
    """
    own_ret = close / close.shift(window) - 1
    excess = own_ret - peer_returns
    return excess


# ============================================================
# 用户新因子: mom_score / trend_score / vol_score / break_score
# ============================================================

def compute_mom_score(close: pd.Series) -> pd.Series:
    """动量得分: 加权复合(1/3/5/20/60日) → Clip[-1,1] → Scale[0,1]
    
    raw = mom1×0.8 + mom3×0.6 + mom5×1.0 + mom20×2.0 + mom60×1.2
    clip: [-1, 1] → scale: (clip+1)/2 → [0, 1]
    """
    weights = {1: 0.8, 3: 0.6, 5: 1.0, 20: 2.0, 60: 1.2}
    total_w = sum(weights.values())
    raw = pd.Series(0.0, index=close.index)
    for lag, w in weights.items():
        shifted = close.shift(lag)
        valid = shifted > 0
        raw[valid] += (close[valid] / shifted[valid] - 1) * w
    raw = raw / total_w
    clipped = raw.clip(-1.0, 1.0)
    return (clipped + 1.0) / 2.0  # scale to [0,1]


def compute_trend_score(close: pd.Series) -> pd.Series:
    """趋势得分: 价格在三条均线上方的占比
    
    = (price>MA20 + price>MA60 + price>MA200) / 3 → [0, 1]
    """
    ma20 = close.rolling(20, min_periods=10).mean()
    ma60 = close.rolling(60, min_periods=30).mean()
    ma200 = close.rolling(200, min_periods=60).mean()
    above20 = (close > ma20).astype(float)
    above60 = (close > ma60).astype(float)
    above200 = (close > ma200).astype(float)
    return (above20 + above60 + above200) / 3.0


def compute_vol_score(close: pd.Series) -> pd.Series:
    """波动调整动量: mom60 / 60日年化波动率 → Clip[-2,2] → Scale[0,1]
    
    等价于 RAM(60日) 但带裁剪和归一化
    """
    mom60 = close / close.shift(60) - 1
    log_ret = np.log(close / close.shift(1))
    vol60 = log_ret.rolling(60, min_periods=20).std() * np.sqrt(252)
    raw = mom60 / vol60.where(vol60 > 0.05, 0.05)
    clipped = raw.clip(-2.0, 2.0)
    return (clipped + 2.0) / 4.0  # scale to [0,1]


def compute_break_score(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """突破得分: 当日振幅 / 20日均振幅 → Clip[0.2, 1.0]
    
    振幅 = (high-low)/close, 捕捉波动率扩张(突破信号)
    """
    amp = (high - low) / close
    avg_amp = amp.rolling(20, min_periods=10).mean()
    raw = amp / avg_amp.where(avg_amp > 0.0001, 0.0001)
    return raw.clip(0.2, 1.0)


def compute_weighted_slope(close: pd.Series, window: int = 25) -> pd.Series:
    """25日加权斜率动量 (次方量化思路)
    
    对log(price)做加权线性回归, 近期数据权重更高.
    权重: w[i] = exp(-alpha * (window-i)) / sum(exp(...))
    alpha控制衰减速度, 默认0.08.
    
    斜率 > 0: 近期趋势向上, 线性度好
    输出经过缩放: 斜率 / 波动率 → 近似SR
    """
    import numpy as np
    log_p = np.log(close)
    result = pd.Series(np.nan, index=close.index)
    
    alpha = 0.08  # 衰减系数
    t = np.arange(window, dtype=float)
    weights = np.exp(-alpha * (window - 1 - t))
    weights /= weights.sum()
    weighted_t = (t * weights).sum()
    weighted_t2 = (t * t * weights).sum()
    denom = weighted_t2 - weighted_t ** 2
    
    if denom <= 0:
        return result
    
    for i in range(window - 1, len(close)):
        y = log_p.iloc[i - window + 1:i + 1].values
        if np.any(np.isnan(y)):
            continue
        weighted_y = (y * weights).sum()
        weighted_ty = (t * y * weights).sum()
        slope = (weighted_ty - weighted_t * weighted_y) / denom
        # 用窗口波动率缩放到合理范围
        vol = np.std(np.diff(y))
        if vol > 0:
            result.iloc[i] = slope / max(vol, 1e-10)
        else:
            result.iloc[i] = slope
    
    return result.fillna(0)
