"""Walk-Forward Purity Test — 固定参数, 纯验证, 不优化

对比简化版 v10-simple 的 Walk-Forward 稳健性
"""
import sys, json
from pathlib import Path
import pandas as pd
sys.path.insert(0, 'D:/EXpertbuddy')

from engine.config import load_config
from engine.data import DataEngine
from engine.factors import FactorEngine
from engine.signals import SignalChain, SimpleRegimeDetector, GoldModulationSignal
from engine.weights import (
    WeightPipeline, SimpleRegimeBaseWeighter, GoldModulationAdjuster,
    MomentumAdjuster, VolParityAdjuster, CorrelationBreaker,
    DrawdownBreaker, VolAdaptiveAdjuster,
)
from engine.portfolio import PortfolioConstructor, RebalanceRule
from engine.backtest import BacktestEngine, PerformanceAnalyzer
import numpy as np


def run_fold(cfg, de, fe, start_date, end_date):
    """单次回测"""
    cfg = cfg.copy()
    cfg['backtest'] = cfg['backtest'].copy()
    cfg['backtest']['start_date'] = str(start_date.date())
    cfg['backtest']['end_date'] = str(end_date.date())

    sc = SignalChain([SimpleRegimeDetector(cfg), GoldModulationSignal(cfg)])
    wp = WeightPipeline([
        SimpleRegimeBaseWeighter(cfg), GoldModulationAdjuster(cfg),
        MomentumAdjuster(cfg), VolParityAdjuster(cfg),
        CorrelationBreaker(cfg), DrawdownBreaker(cfg), VolAdaptiveAdjuster(cfg),
    ])
    builder = PortfolioConstructor(cfg, fe, de)
    rb = RebalanceRule(cfg)
    bt = BacktestEngine(cfg, de, fe, sc, wp, builder, rb)

    data = de.load_all(warm_up=True)
    edf, tby = bt.run(data)
    pa = PerformanceAnalyzer()
    return pa.analyze(edf, sum(tby.values()))


def main():
    print("=" * 70)
    print("  Walk-Forward Purity Test — Fixed Params, No Optimization")
    print("=" * 70)

    cfg = load_config("strategy_config_simple")
    de = DataEngine(cfg)
    fe = FactorEngine(cfg, de)
    data = de.load_all(warm_up=True)
    fe.build(data)
    print(f"Data + Factors ready ({len(data)} ETFs)")

    # 4 folds: 3y IS, 1y OOS, 1y step
    folds = [
        ("2018-01-01", "2021-01-01", "2021-01-01", "2022-01-01"),
        ("2019-01-01", "2022-01-01", "2022-01-01", "2023-01-01"),
        ("2020-01-01", "2023-01-01", "2023-01-01", "2024-01-01"),
        ("2021-01-01", "2024-01-01", "2024-01-01", "2025-01-01"),
    ]

    results = []
    for i, (is_s, is_e, oos_s, oos_e) in enumerate(folds):
        is_perf = run_fold(cfg, de, fe, pd.Timestamp(is_s), pd.Timestamp(is_e))
        oos_perf = run_fold(cfg, de, fe, pd.Timestamp(oos_s), pd.Timestamp(oos_e))

        wfe = oos_perf['sharpe'] / is_perf['sharpe'] if is_perf['sharpe'] > 0 else 0
        print(f"\nFold {i+1}: IS {is_s[:4]}-{is_e[:4]} AR={is_perf['annual_return']:.1f}% Sh={is_perf['sharpe']:.2f} "
              f"→ OOS {oos_s[:4]}-{oos_e[:4]} AR={oos_perf['annual_return']:.1f}% Sh={oos_perf['sharpe']:.2f} WFE={wfe:.2f}")

        results.append({
            'fold': i+1, 'is_period': f"{is_s[:4]}-{is_e[:4]}", 'oos_period': f"{oos_s[:4]}-{oos_e[:4]}",
            'is_ar': is_perf['annual_return'], 'is_sharpe': is_perf['sharpe'], 'is_dd': is_perf['max_drawdown'],
            'oos_ar': oos_perf['annual_return'], 'oos_sharpe': oos_perf['sharpe'], 'oos_dd': oos_perf['max_drawdown'],
            'wfe': round(wfe, 4),
        })

    is_sharpes = [r['is_sharpe'] for r in results]
    oos_sharpes = [r['oos_sharpe'] for r in results]
    oos_returns = [r['oos_ar'] for r in results]

    mean_is = np.mean(is_sharpes)
    mean_oos = np.mean(oos_sharpes)
    wfe_all = mean_oos / mean_is if mean_is > 0 else 0
    oos_std = np.std(oos_returns)
    oos_s_std = np.std(oos_sharpes)

    # Risk classification
    if wfe_all > 0.8 and oos_std < abs(np.mean(oos_returns)) * 0.5:
        risk = "LOW"
    elif wfe_all > 0.6:
        risk = "MODERATE"
    elif wfe_all > 0.4:
        risk = "HIGH"
    else:
        risk = "CRITICAL"

    print(f"\n{'='*70}")
    print(f"  Purity WFA Summary (Fixed Params)")
    print(f"{'='*70}")
    print(f"  WFE:            {wfe_all:.4f}")
    print(f"  OOS Return Std: {oos_std:.1f}%")
    print(f"  OOS Sharpe Std: {oos_s_std:.4f}")
    print(f"  Overfit Risk:   {risk}")
    print(f"\n  {'Fold':<6} {'IS':<14} {'OOS':<14} {'IS Sh':>7} {'OOS Sh':>7} {'WFE':>7}")
    for r in results:
        print(f"  {r['fold']:<6} {r['is_period']:<14} {r['oos_period']:<14} "
              f"{r['is_sharpe']:>7.3f} {r['oos_sharpe']:>7.3f} {r['wfe']:>7.3f}")
    print(f"  {'Avg':<6} {'':<14} {'':<14} {mean_is:>7.3f} {mean_oos:>7.3f} {wfe_all:>7.3f}")

    # Save
    from pathlib import Path
    out = Path("D:/EXpertbuddy/output/v60_simple_wfa_purity.json")
    with open(out, 'w', encoding='utf-8') as f:
        json.dump({
            'risk': risk, 'wfe': round(wfe_all, 4), 'n_folds': 4,
            'oos_return_std': round(oos_std, 2), 'oos_sharpe_std': round(oos_s_std, 4),
            'is_mean_sharpe': round(mean_is, 4), 'oos_mean_sharpe': round(mean_oos, 4),
            'folds': results, 'all_oos_sharpes': [round(s,4) for s in oos_sharpes],
        }, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {out}")
    return risk


if __name__ == '__main__':
    main()
