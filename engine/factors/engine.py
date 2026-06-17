"""因子引擎 — 批量预计算所有ETF的所有因子

单次计算, 全局复用 — 避免信号/权重/组合层重复计算同一因子.
所有因子计算严格使用 <= 当前日期的数据.
"""
import pandas as pd
import numpy as np
from typing import Optional
from .functions import (
    compute_returns, compute_ma, compute_momentum_4win,
    compute_vqp, compute_lvm, compute_liquidity,
    compute_historical_volatility, compute_ma200_deviation,
    compute_ma200_above, compute_ma_bias, compute_pe_score,
    compute_breadth, compute_vol_percentile, compute_correlation,
    compute_momentum, compute_risk_adjusted_momentum, compute_trend_quality,
    compute_long_momentum,
    compute_mom_score, compute_trend_score, compute_vol_score, compute_break_score,
    compute_weighted_slope,
)


class FactorEngine:
    """因子预计算引擎
    
    为所有ETF预计算因子表 → 后续各层按 code + date 查询，无需重复计算
    """

    def __init__(self, config: dict, data_engine):
        """
        Args:
            config: 策略配置字典
            data_engine: DataEngine 实例
        """
        self.cfg = config
        self.data_engine = data_engine
        self._factors: dict[str, pd.DataFrame] = {}  # code → factor_df
        self._breadth: Optional[pd.Series] = None
        self._vol_pct: Optional[pd.Series] = None
        self._cn_os_corr: Optional[pd.Series] = None
        self._built = False

    def build(self, data: dict[str, pd.DataFrame] = None, codes: list[str] = None) -> None:
        """构建所有因子

        Args:
            data: ETF数据字典, 若为None则从DataEngine加载
            codes: 需要计算的代码列表, 若为None则计算所有
        """
        if data is None:
            data = self.data_engine.load_all(warm_up=True)

        if codes is None:
            codes = list(data.keys())

        fcfg = self.cfg['factors']
        scfg = self.cfg['scoring']

        for code in codes:
            if code not in data:
                continue

            df = data[code]
            fac = pd.DataFrame(index=df.index)
            close = df['close']

            # 1. 动量因子 (4窗口加权, 含scale)
            fac['momentum'] = compute_momentum_4win(
                close, fcfg['eq_momentum']['weights'],
                scale=fcfg['eq_momentum']['scale']
            )
            fac['momentum_scaled'] = fac['momentum']

            # 2. 量价冲击 VQP
            if 'volume' in df.columns:
                fac['vqp'] = compute_vqp(close, df['volume'], fcfg['vqp']['volume_window'])

            # 3. 低波动得分 LVM
            if 'high' in df.columns and 'low' in df.columns:
                fac['lvm'] = compute_lvm(
                    df['high'], df['low'], close,
                    fcfg['lvm']['amp_window'], fcfg['lvm']['scale']
                )

            # 4. 流动性
            if 'amount' in df.columns:
                fac['liquidity'] = compute_liquidity(
                    df['amount'],
                    fcfg['liquidity']['amount_window'],
                    fcfg['liquidity']['scale']
                )

            # 5. MA200相关
            fac['ma200_dev'] = compute_ma200_deviation(close)
            fac['above_ma200'] = compute_ma200_above(close)

            # 6. 单窗口动量 (供OS/CN选择)
            fac['mom_21'] = compute_momentum(close, 21)
            fac['mom_63'] = compute_momentum(close, 63)
            fac['mom_126'] = compute_momentum(close, 126)
            fac['mom_252'] = compute_momentum(close, 252)

            # 7. 波动率
            fac['hv_63'] = compute_historical_volatility(close, 63)

            # 8. ATR(14) 止盈止损
            if 'high' in df.columns and 'low' in df.columns:
                tr1 = df['high'] - df['low']
                tr2 = abs(df['high'] - close.shift(1))
                tr3 = abs(df['low'] - close.shift(1))
                tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
                fac['atr14'] = tr.rolling(14, min_periods=7).mean()

            # 8. 新因子: 风险调整动量 RAM
            fac['ram'] = compute_risk_adjusted_momentum(close, 63)

            # 9. 新因子: 趋势质量 TQ
            fac['trend_quality'] = compute_trend_quality(close)

            # 10. 长端动量
            fac['long_mom_d'] = compute_long_momentum(close, mode='days')
            fac['long_mom_m'] = compute_long_momentum(close, mode='months')

            # 11. 用户新因子集
            fac['mom_score'] = compute_mom_score(close)
            fac['trend_score'] = compute_trend_score(close)
            fac['vol_score'] = compute_vol_score(close)
            if 'high' in df.columns and 'low' in df.columns:
                fac['break_score'] = compute_break_score(df['high'], df['low'], close)

            # 13. 25日加权斜率动量
            fac['wslope'] = compute_weighted_slope(close, 25)

            # 12. MA220乖离 (供OS反转使用)
            fac['ma220_bias'] = compute_ma_bias(close, 220)

            self._factors[code] = fac

        # 市场级因子
        self._build_market_factors(data)

        # 截面动量 (Cross-Sectional Momentum)
        self._build_cross_sectional(data)

        self._built = True

    def _build_market_factors(self, data: dict[str, pd.DataFrame]):
        """构建市场级因子: 广度、波动率分位、相关性"""
        pool = self.data_engine.pool

        # CN广度
        cn_codes = [c for c in pool['cn_equity'] if c in data]
        if cn_codes:
            close_df = pd.DataFrame({c: data[c]['close'] for c in cn_codes})
            close_df = close_df.dropna(axis=1, how='all')
            self._breadth = compute_breadth(
                close_df,
                self.cfg['signals']['cn_breadth_ma_window'],
                self.cfg['signals']['cn_breadth_min_samples']
            )

        # CN波动率分位 (用510300作为代理) — 兼容简化配置
        ref_cn = '510300.SH'
        vs_cfg = self.cfg.get('vol_sentiment', {'window': 252, 'step': 21})
        if ref_cn in data:
            self._vol_pct = compute_vol_percentile(
                data[ref_cn]['close'],
                vs_cfg['window'],
                vs_cfg['step']
            )

        # CN-OS 相关性
        ref_os = '513100.SH'
        if ref_cn in data and ref_os in data:
            self._cn_os_corr = compute_correlation(
                data[ref_cn]['close'],
                data[ref_os]['close'],
                self.cfg['adjustments']['correlation_cb']['window'],
                self.cfg['adjustments']['correlation_cb']['min_samples']
            )

    def _build_cross_sectional(self, data: dict[str, pd.DataFrame]):
        """截面动量: ETF相对同类中位数的超额收益"""
        pool = self.data_engine.pool
        csm_window = self.cfg['factors'].get('csm', {}).get('window', 63)

        # CN池 = cn_equity + elastic_candidates (弹性池也属于CN权益)
        cn_pool = list(pool['cn_equity']) + [c for c in pool.get('elastic_candidates', []) if c not in pool['cn_equity']]

        for pool_name, codes in [('cn', cn_pool), ('os', pool['os_equity'])]:
            available = [c for c in codes if c in data]
            if len(available) < 3:
                continue

            mom_df = pd.DataFrame(index=data[available[0]].index)
            for c in available:
                close = data[c]['close']
                mom_df[c] = close / close.shift(csm_window) - 1

            median_mom = mom_df.median(axis=1)

            for c in available:
                if c not in self._factors:
                    continue
                csm = mom_df[c] - median_mom
                self._factors[c]['csm'] = csm

    # --- 查询接口 ---

    def get_factor(self, date: pd.Timestamp, code: str, factor_name: str) -> float:
        """获取某个因子在某日期的值"""
        if not self._built:
            raise RuntimeError("FactorEngine 未构建, 请先调用 build()")
        if code not in self._factors:
            return np.nan
        fac = self._factors[code]
        if date not in fac.index:
            return np.nan
        val = fac.loc[date, factor_name]
        return float(val) if not pd.isna(val) else np.nan

    def eq_score(self, date: pd.Timestamp, code: str, regime: str = None) -> float:
        """CN权益综合评分 (体制感知因子权重)

        Args:
            date: 评估日期
            code: ETF代码
            regime: 体制名 (dual_bull/cn_lead/os_lead/defense), None则用默认权重
        """
        if not self._built:
            raise RuntimeError("FactorEngine 未构建")

        scfg = self.cfg['scoring']
        if regime and regime in scfg.get('eq_weights', {}):
            w = scfg['eq_weights'][regime]
        else:
            w = scfg.get('eq_weights_default', scfg.get('eq_weights', 
                {'wslope': 0.20, 'mom_score': 0.15, 'trend_score': 0.25, 'vol_score': 0.15, 'valuation': 0.25}))

        # 25日加权斜率
        ws = self.get_factor(date, code, 'wslope')
        ws = ws if not np.isnan(ws) else 0.0

        # 原动量得分
        ms = self.get_factor(date, code, 'mom_score')
        ms = ms if not np.isnan(ms) else 0.5

        # 趋势得分
        ts = self.get_factor(date, code, 'trend_score')
        ts = ts if not np.isnan(ts) else 0.33

        # 波动调整动量
        vs = self.get_factor(date, code, 'vol_score')
        vs = vs if not np.isnan(vs) else 0.5

        # VQP
        vqp = self.get_factor(date, code, 'vqp')
        vqp = vqp if not np.isnan(vqp) else 0.0

        # 估值
        pe_pct = self.data_engine.get_pe_pct(date, code)
        val = (1 - pe_pct / 100) * scfg['valuation_scale'] if pe_pct is not None else 0
        val = max(0, val)

        return (ws * w.get('wslope', 0.20) + ms * w.get('mom_score', 0.15) +
                ts * w.get('trend_score', 0.25) + vs * w.get('vol_score', 0.15) +
                vqp * w.get('vqp', 0.05) + val * w.get('valuation', 0.20))

    def os_score(self, date: pd.Timestamp, code: str) -> float:
        """跨境ETF分数: 动量 + MA220 BIAS反转"""
        mom6 = self.get_factor(date, code, 'mom_126')
        mom12 = self.get_factor(date, code, 'mom_252')

        if np.isnan(mom6):
            return -999.0

        if np.isnan(mom12):
            mom12 = mom6

        fcfg = self.cfg['factors']['os_momentum']
        base = mom6 * fcfg['mom6_weight'] + mom12 * fcfg['mom12_weight']

        bias = self.get_factor(date, code, 'ma220_bias')
        if not np.isnan(bias) and bias < fcfg['bias_reversal_threshold']:
            rev = -bias
            rev_w = max(0, fcfg['momentum_cap'] - mom6) / fcfg['momentum_cap']
            rev_w = min(rev_w, 1.0)
            return base * (1 - rev_w * 0.3) + rev * rev_w * 0.5

        return base

    def score_ranking(self, date: pd.Timestamp, codes: list[str], mode: str = 'eq',
                      regime: str = None, min_score: float = None) -> list[tuple[str, float]]:
        """批量打分并排序 (含质量过滤器)

        Args:
            mode: 'eq' 或 'os'
            regime: 体制名 (eq模式)
            min_score: 最低得分阈值, None则用配置默认
        """
        if min_score is None:
            min_score = self.cfg['scoring'].get('min_score', -999)

        if mode == 'eq':
            scores = [(c, self.eq_score(date, c, regime)) for c in codes]
        elif mode == 'os':
            scores = [(c, self.os_score(date, c)) for c in codes]
        else:
            raise ValueError(f"未知模式: {mode}")

        valid = [(c, s) for c, s in scores if s > -900 and s > min_score]
        valid.sort(key=lambda x: -x[1])
        return valid

    # --- 市场信号 ---

    def get_breadth(self, date: pd.Timestamp) -> tuple[float, bool]:
        """获取CN广度"""
        if self._breadth is None:
            return 0.0, False
        if date not in self._breadth.index:
            return 0.0, False
        v = self._breadth.loc[date]
        return float(v), not pd.isna(v)

    def get_vol_pct(self, date: pd.Timestamp) -> float:
        """获取CN波动率分位"""
        if self._vol_pct is None:
            return 50.0
        if date not in self._vol_pct.index:
            return 50.0
        return float(self._vol_pct.loc[date])

    def get_cn_os_corr(self, date: pd.Timestamp) -> float:
        """获取CN-OS相关性"""
        if self._cn_os_corr is None:
            return 0.0
        if date not in self._cn_os_corr.index:
            return 0.0
        return float(self._cn_os_corr.loc[date])

    @property
    def is_built(self) -> bool:
        return self._built
