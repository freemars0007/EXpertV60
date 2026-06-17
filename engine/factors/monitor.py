"""因子质量监控 — IC跟踪 + 衰减分析

目标: 自动检测哪些因子在失效、哪些在增强
指标:
- Rank IC (Spearman): 因子值与前向收益的秩相关
- IC decay: IC在各期限(1/5/10/21/63日)的衰减曲线
- Rolling IC: 12月滚动窗口的IC趋势
- 半衰期: IC衰减至峰值50%所需的日数

用法:
    from engine.factors.monitor import FactorMonitor
    fm = FactorMonitor(factor_engine, data)
    report = fm.analyze_all()    # 全量分析
    report = fm.rolling_ic(code)  # 单ETF滚动IC
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from dataclasses import dataclass, field


@dataclass
class FactorReport:
    """单因子分析报告"""
    name: str
    mean_ic: float          # 12月滚动IC均值
    ic_std: float           # IC标准差
    ic_ir: float            # IC信息比率 = mean/Std
    recent_ic: float        # 最近3月IC
    trend: str              # "rising" / "stable" / "decaying"
    decay_horizons: dict    # {horizon_days: IC}
    half_life: int          # 衰减半衰期(天)
    grade: str              # A/B/C/D


class FactorMonitor:
    """因子质量监控器"""

    HORIZONS = [1, 5, 10, 21, 63]   # 前向收益期限
    ROLLING_WINDOW = 252            # 12月滚动窗口

    def __init__(self, factor_engine, data: dict[str, pd.DataFrame]):
        self.fe = factor_engine
        self.data = data
        self.codes = list(data.keys())

    def analyze_all(self, code: str = None) -> dict[str, FactorReport]:
        """全量因子分析

        Returns: {factor_name: FactorReport}
        """
        codes = [code] if code else self.codes[:10]  # 默认前10只
        all_reports = {}

        factor_names = ['momentum_scaled', 'vqp', 'lvm', 'ma200_dev', 'csm']
        for fn in factor_names:
            ics = self._compute_rolling_ic(fn, codes)
            if ics is None or len(ics.dropna()) < 10:
                continue
            all_reports[fn] = self._grade_factor(fn, ics)

        return all_reports

    def _compute_rolling_ic(self, factor_name: str, codes: list[str]) -> pd.Series:
        """计算截面滚动IC序列 (每月一次, 跨ETF排名)"""
        available = [c for c in codes if c in self.data]
        if len(available) < 5:
            return None

        # 收集所有日期 (取每周五)
        all_dates = sorted(set.union(*[set(self.data[c].index) for c in available]))
        fridays = [d for d in all_dates if d.weekday() == 4]
        
        monthly_dates = []
        last_ym = None
        for d in fridays:
            ym = (d.year, d.month)
            if ym != last_ym:
                monthly_dates.append(d)
                last_ym = ym

        # 每月的截面IC
        cross_ics = []
        for d in monthly_dates:
            fvs = []
            frs = []
            for c in available:
                df = self.data[c]
                if d not in df.index:
                    continue
                try:
                    fv = self.fe.get_factor(d, c, factor_name)
                except (KeyError, RuntimeError):
                    continue
                if pd.isna(fv):
                    continue
                # 21日前向收益
                idx = df.index.get_loc(d)
                if idx + 21 >= len(df):
                    continue
                fwd = df.iloc[idx + 21]['close'] / df.iloc[idx]['close'] - 1
                fvs.append(fv)
                frs.append(fwd)

            if len(fvs) >= 5:
                ic, _ = spearmanr(fvs, frs)
                if not np.isnan(ic):
                    cross_ics.append({'date': d, 'ic': ic, 'n': len(fvs)})

        if len(cross_ics) < 10:
            return None

        ic_df = pd.DataFrame(cross_ics).set_index('date')
        
        # 12月滚动均值
        rolling = ic_df['ic'].rolling(window=12, min_periods=6).mean()
        return rolling.dropna()

    def _grade_factor(self, name: str, rolling_ics: pd.Series) -> FactorReport:
        """对因子打分评级"""
        ics = rolling_ics.dropna()
        mean_ic = float(ics.mean())
        ic_std = float(ics.std())
        ic_ir = mean_ic / ic_std if ic_std > 0 else 0

        if len(ics) >= 63:
            recent = float(ics.iloc[-63:].mean())
        else:
            recent = mean_ic

        # 趋势: 比较最近3月 vs 全部
        if len(ics) > 126:
            early = float(ics.iloc[:63].mean())
            if recent > early * 1.3:
                trend = "rising"
            elif recent < early * 0.5:
                trend = "decaying"
            else:
                trend = "stable"
        else:
            trend = "stable"

        # 评级
        if abs(mean_ic) > 0.05 and ic_ir > 0.3:
            grade = 'A'
        elif abs(mean_ic) > 0.03 and ic_ir > 0.15:
            grade = 'B'
        elif abs(mean_ic) > 0.01:
            grade = 'C'
        else:
            grade = 'D'

        return FactorReport(
            name=name, mean_ic=round(mean_ic, 4), ic_std=round(ic_std, 4),
            ic_ir=round(ic_ir, 4), recent_ic=round(recent, 4), trend=trend,
            decay_horizons={}, half_life=0, grade=grade,
        )

    def decay_analysis(self, code: str, factor_name: str) -> dict:
        """单ETF单因子的衰减分析"""
        if code not in self.data:
            return {}

        df = self.data[code]
        close = df['close']
        ic_by_horizon = {}

        for h in self.HORIZONS:
            fwd = close.shift(-h) / close - 1
            fvs = []
            frs = []
            for i, date in enumerate(df.index):
                try:
                    fv = self.fe.get_factor(date, code, factor_name)
                except (KeyError, RuntimeError):
                    continue
                if pd.isna(fv):
                    continue
                if i + h >= len(df):
                    continue
                fr = fwd.iloc[i]
                if pd.isna(fr):
                    continue
                fvs.append(fv)
                frs.append(fr)

            if len(fvs) >= 30:
                ic, _ = spearmanr(fvs, frs)
                ic_by_horizon[h] = round(ic, 4) if not np.isnan(ic) else 0
            else:
                ic_by_horizon[h] = 0

        # 估计半衰期: IC降到峰值50%的horizon
        peak = max(ic_by_horizon.values())
        half_life = 0
        if peak > 0:
            for h in sorted(ic_by_horizon.keys()):
                if ic_by_horizon[h] <= peak * 0.5:
                    half_life = h
                    break

        return {'horizons': ic_by_horizon, 'peak_ic': round(peak, 4), 'half_life': half_life}

    def print_report(self, reports: dict[str, FactorReport]):
        """格式化输出因子质量报告"""
        print(f"\n{'='*70}")
        print(f"  因子质量报告 (12月滚动IC)")
        print(f"{'='*70}")
        print(f"  {'因子':<18} {'均值IC':>8} {'IC Std':>8} {'IC IR':>8} {'近期IC':>8} {'趋势':>10} {'评级':>6}")
        print(f"  {'-'*18} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*10} {'-'*6}")
        for name, r in reports.items():
            trend_sym = {'rising': '↑', 'stable': '→', 'decaying': '↓'}.get(r.trend, '?')
            print(f"  {name:<18} {r.mean_ic:>8.4f} {r.ic_std:>8.4f} {r.ic_ir:>8.4f} "
                  f"{r.recent_ic:>8.4f} {trend_sym + r.trend:>10} {r.grade:>6}")
