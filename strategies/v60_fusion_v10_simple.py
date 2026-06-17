"""V60 Fusion v10 Simplified — 4状态 + 统一黄金调节器

P1: 8→4状态体制矩阵 (CN×OS, 去Gold维度)
P2: 合并P1+P2+GoldBoost为单一 GoldModulationAdjuster

完整流程: 加载simplified配置 → 4状态回测
"""
import json
from pathlib import Path
import pandas as pd

from engine.config import load_config
from engine.data import DataEngine
from engine.factors import FactorEngine
from engine.signals import (
    SignalChain, SimpleRegimeDetector, GoldModulationSignal,
)
from engine.weights import (
    WeightPipeline, SimpleRegimeBaseWeighter, GoldModulationAdjuster,
    MomentumAdjuster, VolParityAdjuster, CorrelationBreaker,
    DrawdownBreaker, VolAdaptiveAdjuster,
)
from engine.portfolio import PortfolioConstructor, RebalanceRule
from engine.backtest import BacktestEngine, PerformanceAnalyzer

OUT_DIR = Path("D:/EXpertbuddy/output")


def build_simple_strategy(config_name: str = "strategy_config_simple"):
    cfg = load_config(config_name)
    de = DataEngine(cfg)
    fe = FactorEngine(cfg, de)

    signal_chain = SignalChain([
        SimpleRegimeDetector(cfg),
        GoldModulationSignal(cfg),
    ])

    weight_pipeline = WeightPipeline([
        SimpleRegimeBaseWeighter(cfg),
        GoldModulationAdjuster(cfg),
        MomentumAdjuster(cfg),
        VolParityAdjuster(cfg),
        CorrelationBreaker(cfg),
        DrawdownBreaker(cfg),
        VolAdaptiveAdjuster(cfg),
    ])

    builder = PortfolioConstructor(cfg, fe, de)
    rebalance_rule = RebalanceRule(cfg)
    backtest = BacktestEngine(cfg, de, fe, signal_chain, weight_pipeline, builder, rebalance_rule)
    return backtest, fe, de


def main():
    print("=" * 60)
    print("V60 Fusion v10 Simplified — 4-state regime")
    print("=" * 60)

    backtest, fe, de = build_simple_strategy()

    print("\n[1/3] Loading data...")
    data = de.load_all(warm_up=True)
    print(f"  {len(data)} ETFs loaded")

    print("\n[2/3] Building factors...")
    fe.build(data)
    print("  Factors built")

    print("\n[3/3] Running backtest...")
    equity_df, trades_by_year = backtest.run(data)

    analyzer = PerformanceAnalyzer()
    total_trades = sum(trades_by_year.values())
    p = analyzer.analyze(equity_df, total_trades)

    print(f"\n{'=' * 60}")
    print("V60 Fusion v10 Simplified Performance")
    print(f"{'=' * 60}")
    print(f"  Annual Return:  {p['annual_return']:+.2f}%")
    print(f"  Annual Vol:     {p['annual_vol']:.2f}%")
    print(f"  Sharpe:         {p['sharpe']:.4f}")
    print(f"  Sortino:        {p['sortino']:.4f}")
    print(f"  Calmar:         {p['calmar']:.4f}")
    print(f"  Max Drawdown:   {p['max_drawdown']:+.2f}%")
    print(f"  Neg Years:      {p['neg_years']}/{p['n_years']:.0f}")
    print(f"  Total Trades:   {total_trades} ({total_trades / p['n_years']:.0f}/yr)")
    print(f"  Final Value:    {p['final_value']:,.0f}")

    print(f"\n  Annual Returns (Trades):")
    for y, r in sorted(p['annual_returns'].items()):
        yr = int(y[:4])
        t = trades_by_year.get(yr, 0)
        flag = "  <--" if r < 0 else ""
        print(f"    {y}: {r:+.2f}%  ({t} trades){flag}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result = {
        'version': 'v10-simple',
        'performance': p,
        'trades': total_trades,
        'annual_trades': {str(k): v for k, v in trades_by_year.items()},
        'config': {
            'etf_count': len(data),
            'rebalance': 'weekly',
            'start': str(backtest.start.date()),
            'end': str(backtest.end.date()),
        },
        'equity': [{'date': str(r.date), 'total': r.total, 'n': r.n}
                   for _, r in equity_df.iterrows()],
    }

    out_path = OUT_DIR / 'v60_fusion_v10_simple_result.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {out_path}")
    return p


if __name__ == '__main__':
    main()
