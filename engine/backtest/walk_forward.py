"""Walk-Forward 过拟合验证引擎

核心思想:
1. 将数据切分为多个 IS(训练) + OOS(验证) 窗口
2. 每窗口在 IS 上网格搜索最优参数, 在 OOS 上测试
3. 对比 IS vs OOS 绩效, 计算 WFE / 稳定性 / 过拟合指标

过拟合判定标准:
- WFE < 0.5: 严重过拟合, 策略不可用
- WFE 0.5-0.7: 中等过拟合风险, 需要参数简化
- WFE 0.7-0.85: 轻度风险, 可用但需监控
- WFE > 0.85: 策略稳健, 过拟合风险低
- OOS年化标准差 > 收益率/2: 绩效不稳定
- IS Sharpe > OOS Sharpe × 2: 样本内过度优化

严禁: 用全样本数据做参数搜索, OOS数据不能参与任何训练
"""
import json
import copy
import numpy as np
import pandas as pd
from pathlib import Path
from itertools import product
from dataclasses import dataclass, field

from ..config import load_config
from ..data import DataEngine
from ..factors import FactorEngine
from ..signals import (
    SignalChain, RegimeDetector, GoldWeaknessSignal,
    VolSentimentSignal, GoldBullMomentumSignal,
)
from ..weights import (
    WeightPipeline, RegimeBaseWeighter, MomentumAdjuster,
    VolParityAdjuster, CorrelationBreaker,
    DrawdownBreaker, VolAdaptiveAdjuster,
    GoldWeaknessAdjuster, VolSentimentAdjuster, GoldBullBoostAdjuster,
)
from ..portfolio import PortfolioConstructor, RebalanceRule
from ..backtest import BacktestEngine, PerformanceAnalyzer


@dataclass
class FoldResult:
    """单个 Walk-Forward 折叠的结果"""
    fold_id: int
    is_start: str
    is_end: str
    oos_start: str
    oos_end: str
    is_annual_return: float
    is_sharpe: float
    is_max_dd: float
    oos_annual_return: float
    oos_sharpe: float
    oos_max_dd: float
    best_params: dict
    is_trades: int
    oos_trades: int
    oos_returns: list[float] = field(default_factory=list)


class WalkForwardRunner:
    """Walk-Forward 验证运行器

    用法:
        runner = WalkForwardRunner(cfg, is_years=3, oos_years=1, step_years=1)
        report = runner.run(param_grid)
        runner.print_report(report)
    """

    def __init__(self, cfg: dict = None, is_years: int = 3, oos_years: int = 1, step_years: int = 1):
        if cfg is None:
            cfg = load_config()
        self.cfg = cfg
        self.is_years = is_years
        self.oos_years = oos_years
        self.step_years = step_years

        self.start = pd.Timestamp(cfg['backtest']['start_date'])
        self.end = pd.Timestamp(cfg['backtest']['end_date'])

        # 一次性加载数据和因子 (全量, 因子预计算无前视偏差)
        print("Loading data + factors (one-time)...")
        self.de = DataEngine(cfg)
        self.data = self.de.load_all(warm_up=True)
        print(f"  {len(self.data)} ETFs loaded")

        self.fe = FactorEngine(cfg, self.de)
        self.fe.build(self.data)
        print("  Factors built")

        self.analyzer = PerformanceAnalyzer()

    def generate_folds(self) -> list[dict]:
        """生成 IS/OOS 窗口定义"""
        folds = []
        is_delta = pd.DateOffset(years=self.is_years)
        oos_delta = pd.DateOffset(years=self.oos_years)
        step_delta = pd.DateOffset(years=self.step_years)

        current = self.start
        fold_id = 0
        while current + is_delta + oos_delta <= self.end:
            is_start = current
            is_end = current + is_delta
            oos_start = is_end
            oos_end = is_end + oos_delta

            folds.append({
                'fold_id': fold_id,
                'is_start': is_start,
                'is_end': is_end,
                'oos_start': oos_start,
                'oos_end': oos_end,
            })

            current += step_delta
            fold_id += 1

        return folds

    def run(self, param_grid: dict[str, list] = None) -> list[FoldResult]:
        """执行 Walk-Forward 验证

        Args:
            param_grid: 参数搜索空间, e.g. {
                'gold_weakness.mom_threshold': [-0.02, -0.03, -0.05],
                'vol_adaptive.target_vol': [0.18, 0.20, 0.22],
                'gold_boost.min_weight': [0.30, 0.35, 0.40],
            }
        Returns:
            list[FoldResult]: 每个折叠的 IS/OOS 结果
        """
        if param_grid is None:
            # 默认网格
            param_grid = {
                'vol_adaptive.target_vol': [0.18, 0.20, 0.22],
                'gold_weakness.mom_threshold': [-0.02, -0.03, -0.05],
                'gold_boost.min_weight': [0.30, 0.35, 0.40],
            }

        folds = self.generate_folds()
        print(f"\nWalk-Forward: {len(folds)} folds, IS={self.is_years}y, OOS={self.oos_years}y")
        print(f"Param grid: {len(param_grid)} params × {'×'.join(str(len(v)) for v in param_grid.values())} combos")

        results = []
        for fold in folds:
            fid = fold['fold_id']
            print(f"\n--- Fold {fid+1}/{len(folds)}: IS {fold['is_start'].date()}→{fold['is_end'].date()}, "
                  f"OOS {fold['oos_start'].date()}→{fold['oos_end'].date()} ---")

            # 网格搜索 IS
            best_params, best_is = self._grid_search_is(
                fold['is_start'], fold['is_end'], param_grid
            )

            # 用最优参数测试 OOS
            oos_perf = self._test_oos(
                fold['oos_start'], fold['oos_end'], best_params
            )

            fold_result = FoldResult(
                fold_id=fid,
                is_start=str(fold['is_start'].date()),
                is_end=str(fold['is_end'].date()),
                oos_start=str(fold['oos_start'].date()),
                oos_end=str(fold['oos_end'].date()),
                is_annual_return=best_is['annual_return'],
                is_sharpe=best_is['sharpe'],
                is_max_dd=best_is['max_drawdown'],
                oos_annual_return=oos_perf['annual_return'],
                oos_sharpe=oos_perf['sharpe'],
                oos_max_dd=oos_perf['max_drawdown'],
                best_params=best_params,
                is_trades=best_is['total_trades'],
                oos_trades=oos_perf['total_trades'],
                oos_returns=oos_perf.get('annual_returns', {}),
            )
            results.append(fold_result)

        return results

    def _grid_search_is(self, is_start, is_end, param_grid) -> tuple[dict, dict]:
        """在 IS 窗口上网格搜索最优参数"""
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())

        best_score = -999
        best_params = {}
        best_perf = {}
        total_combos = np.prod([len(v) for v in param_values])

        n_tested = 0
        for combo in product(*param_values):
            n_tested += 1
            params = dict(zip(param_names, combo))

            # 应用参数到配置
            test_cfg = self._apply_params(params)

            # 运行回测
            perf = self._run_single_backtest(test_cfg, is_start, is_end)

            # 评分: Sharpe + 惩罚负收益年
            score = perf.get('sharpe', 0)
            if perf.get('neg_years', 0) > 0:
                score *= 0.7  # 有负年降低分数
            if perf.get('max_drawdown', 0) < -20:
                score *= 0.8  # 回撤过大降低分数

            if score > best_score:
                best_score = score
                best_params = params
                best_perf = perf

            if n_tested % 9 == 0:
                print(f"  Grid progress: {n_tested}/{total_combos}")

        print(f"  Best IS params: {best_params}")
        print(f"  Best IS perf: AR={best_perf['annual_return']:.2f}%, "
              f"Sharpe={best_perf['sharpe']:.4f}, DD={best_perf['max_drawdown']:.2f}%")
        return best_params, best_perf

    def _test_oos(self, oos_start, oos_end, params) -> dict:
        """用最优参数在 OOS 测试"""
        test_cfg = self._apply_params(params)
        perf = self._run_single_backtest(test_cfg, oos_start, oos_end)
        print(f"  OOS perf: AR={perf['annual_return']:.2f}%, "
              f"Sharpe={perf['sharpe']:.4f}, DD={perf['max_drawdown']:.2f}%")
        return perf

    def _apply_params(self, params: dict) -> dict:
        """将参数应用到配置副本"""
        test_cfg = copy.deepcopy(self.cfg)
        for param_path, value in params.items():
            # 支持点分隔路径: 'gold_weakness.mom_threshold'
            parts = param_path.split('.')
            target = test_cfg
            for part in parts[:-1]:
                target = target[part]
            target[parts[-1]] = value
        return test_cfg

    def _run_single_backtest(self, cfg: dict, start_date, end_date) -> dict:
        """运行单次回测 (指定日期范围)"""
        # 修改日期范围
        cfg = copy.deepcopy(cfg)
        cfg['backtest']['start_date'] = str(start_date.date())
        cfg['backtest']['end_date'] = str(end_date.date())

        # 构建策略管道
        de = self.de  # 复用 DataEngine
        fe = self.fe  # 复用 FactorEngine

        signal_chain = SignalChain([
            RegimeDetector(cfg),
            GoldWeaknessSignal(cfg),
            VolSentimentSignal(cfg),
            GoldBullMomentumSignal(cfg),
        ])

        weight_pipeline = WeightPipeline([
            RegimeBaseWeighter(cfg),
            GoldWeaknessAdjuster(cfg),
            MomentumAdjuster(cfg),
            VolParityAdjuster(cfg),
            CorrelationBreaker(cfg),
            DrawdownBreaker(cfg),
            VolAdaptiveAdjuster(cfg),
            VolSentimentAdjuster(cfg),
            GoldBullBoostAdjuster(cfg),
        ])

        builder = PortfolioConstructor(cfg, fe, de)
        rebalance_rule = RebalanceRule(cfg)
        backtest = BacktestEngine(cfg, de, fe, signal_chain, weight_pipeline, builder, rebalance_rule)

        equity_df, trades_by_year = backtest.run(self.data)
        total_trades = sum(trades_by_year.values())
        perf = self.analyzer.analyze(equity_df, total_trades)
        perf['annual_trades'] = {k: v for k, v in trades_by_year.items()}
        return perf

    def compile_report(self, results: list[FoldResult]) -> dict:
        """汇编 Walk-Forward 综合报告"""
        n = len(results)

        is_returns = [r.is_annual_return for r in results]
        oos_returns = [r.oos_annual_return for r in results]
        is_sharpes = [r.is_sharpe for r in results]
        oos_sharpes = [r.oos_sharpe for r in results]
        is_dds = [r.is_max_dd for r in results]
        oos_dds = [r.oos_max_dd for r in results]

        # WFE
        mean_is_sharpe = np.mean(is_sharpes)
        mean_oos_sharpe = np.mean(oos_sharpes)
        wfe = mean_oos_sharpe / mean_is_sharpe if mean_is_sharpe > 0 else 0

        # OOS 稳定性
        oos_return_std = np.std(oos_returns)
        oos_sharpe_std = np.std(oos_sharpes)

        # IS-OOS 差异
        sharpe_gap = mean_is_sharpe - mean_oos_sharpe
        return_gap = np.mean(is_returns) - np.mean(oos_returns)

        # 过拟合风险等级
        if wfe > 0.85 and oos_return_std < abs(np.mean(oos_returns)) * 0.5:
            overfit_risk = 'LOW'
            risk_color = 'green'
        elif wfe > 0.65 and oos_return_std < abs(np.mean(oos_returns)):
            overfit_risk = 'MODERATE'
            risk_color = 'yellow'
        elif wfe > 0.45:
            overfit_risk = 'HIGH'
            risk_color = 'orange'
        else:
            overfit_risk = 'CRITICAL'
            risk_color = 'red'

        # 折叠细节
        fold_details = []
        for r in results:
            fold_details.append({
                'fold': r.fold_id + 1,
                'is_period': f"{r.is_start}→{r.is_end}",
                'oos_period': f"{r.oos_start}→{r.oos_end}",
                'is_ar': round(r.is_annual_return, 2),
                'is_sharpe': round(r.is_sharpe, 4),
                'is_dd': round(r.is_max_dd, 2),
                'oos_ar': round(r.oos_annual_return, 2),
                'oos_sharpe': round(r.oos_sharpe, 4),
                'oos_dd': round(r.oos_max_dd, 2),
                'wfe': round(r.oos_sharpe / r.is_sharpe, 4) if r.is_sharpe > 0 else 0,
                'best_params': r.best_params,
                'is_trades': r.is_trades,
                'oos_trades': r.oos_trades,
            })

        return {
            'overfit_risk': overfit_risk,
            'risk_color': risk_color,
            'wfe': round(wfe, 4),
            'n_folds': n,
            'summary': {
                'is_mean_ar': round(np.mean(is_returns), 2),
                'oos_mean_ar': round(np.mean(oos_returns), 2),
                'is_mean_sharpe': round(mean_is_sharpe, 4),
                'oos_mean_sharpe': round(mean_oos_sharpe, 4),
                'is_mean_dd': round(np.mean(is_dds), 2),
                'oos_mean_dd': round(np.mean(oos_dds), 2),
                'sharpe_gap': round(sharpe_gap, 4),
                'return_gap': round(return_gap, 2),
                'oos_return_std': round(oos_return_std, 2),
                'oos_sharpe_std': round(oos_sharpe_std, 4),
                'is_sharpe_std': round(np.std(is_sharpes), 4),
            },
            'folds': fold_details,
            'all_oos_sharpes': [round(s, 4) for s in oos_sharpes],
            'all_oos_returns': [round(r, 2) for r in oos_returns],
        }

    def print_report(self, report: dict):
        """打印 Walk-Forward 报告"""
        s = report['summary']
        print(f"\n{'=' * 70}")
        print(f"  Walk-Forward 过拟合验证报告")
        print(f"{'=' * 70}")
        print(f"  折叠次数:    {report['n_folds']}")
        print(f"  WFE:         {report['wfe']:.4f}  (OOS Sharpe / IS Sharpe)")
        print(f"  过拟合风险:  {report['overfit_risk']}")
        print(f"\n  {'指标':<18} {'IS均值':>10} {'OOS均值':>10} {'差异':>10}")
        print(f"  {'年化收益 %':<18} {s['is_mean_ar']:>10.2f} {s['oos_mean_ar']:>10.2f} {s['return_gap']:>10.2f}")
        print(f"  {'Sharpe':<18} {s['is_mean_sharpe']:>10.4f} {s['oos_mean_sharpe']:>10.4f} {s['sharpe_gap']:>10.4f}")
        print(f"  {'最大回撤 %':<18} {s['is_mean_dd']:>10.2f} {s['oos_mean_dd']:>10.2f} {s['is_mean_dd']-s['oos_mean_dd']:>10.2f}")
        print(f"  {'回报标准差':<18} {'':>10} {s['oos_return_std']:>10.2f} {'':>10}")
        print(f"  {'Sharpe标准差':<18} {s['is_sharpe_std']:>10.4f} {s['oos_sharpe_std']:>10.4f} {'':>10}")

        print(f"\n  {'Fold':<6} {'IS区间':<22} {'OOS区间':<22} {'IS AR%':>7} {'OOS AR%':>7} {'IS Sh':>6} {'OOS Sh':>6} {'WFE':>6}")
        print(f"  {'-'*6} {'-'*22} {'-'*22} {'-'*7} {'-'*7} {'-'*6} {'-'*6} {'-'*6}")
        for fd in report['folds']:
            print(f"  {fd['fold']:<6} {fd['is_period']:<22} {fd['oos_period']:<22} "
                  f"{fd['is_ar']:>7.2f} {fd['oos_ar']:>7.2f} "
                  f"{fd['is_sharpe']:>6.2f} {fd['oos_sharpe']:>6.2f} {fd['wfe']:>6.2f}")

        # 参数稳定性
        print(f"\n  参数稳定性:")
        param_keys = list(report['folds'][0]['best_params'].keys())
        for pk in param_keys:
            values = [fd['best_params'][pk] for fd in report['folds']]
            unique = set(values)
            stable = "STABLE" if len(unique) <= 2 else "UNSTABLE"
            print(f"    {pk}: {values} → {stable} ({len(unique)} unique)")

        # 结论
        print(f"\n  {'='*70}")
        print(f"  结论: 过拟合风险 = {report['overfit_risk']}")
        print(f"  {'='*70}")
