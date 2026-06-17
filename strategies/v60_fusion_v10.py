"""V60 Fusion v10 — 六层解耦架构版

完整回测: 加载配置 → 数据 → 因子 → 信号 → 权重 → 组合 → 执行
"""
import json
from pathlib import Path
import pandas as pd

from engine.config import load_config
from engine.data import DataEngine
from engine.factors import FactorEngine
from engine.signals import (
    SignalChain, RegimeDetector, GoldWeaknessSignal,
    VolSentimentSignal, GoldBullMomentumSignal,
)
from engine.weights import (
    WeightPipeline, RegimeBaseWeighter, MomentumAdjuster,
    VolParityAdjuster, CorrelationBreaker,
    DrawdownBreaker, VolAdaptiveAdjuster,
    GoldWeaknessAdjuster, VolSentimentAdjuster, GoldBullBoostAdjuster,
)
from engine.portfolio import PortfolioConstructor, RebalanceRule
from engine.backtest import BacktestEngine, PerformanceAnalyzer

OUT_DIR = Path("D:/EXpertbuddy/output")


def build_strategy():
    """构建完整的策略流水线"""
    cfg = load_config()

    # L1: 数据层
    de = DataEngine(cfg)

    # L2: 因子层
    fe = FactorEngine(cfg, de)

    # L3: 信号层
    signal_chain = SignalChain([
        RegimeDetector(cfg),
        GoldWeaknessSignal(cfg),
        VolSentimentSignal(cfg),
        GoldBullMomentumSignal(cfg),
    ])

    # L4: 权重层 (与v9完全对齐的9步管道)
    weight_pipeline = WeightPipeline([
        RegimeBaseWeighter(cfg),
        GoldWeaknessAdjuster(cfg),      # P1: 双牛黄金弱势
        MomentumAdjuster(cfg),
        VolParityAdjuster(cfg),
        CorrelationBreaker(cfg),
        DrawdownBreaker(cfg),
        VolAdaptiveAdjuster(cfg),
        VolSentimentAdjuster(cfg),      # P2: 波动率情绪
        GoldBullBoostAdjuster(cfg),      # 黄金增强
    ])

    # L5: 组合层
    builder = PortfolioConstructor(cfg, fe, de)
    rebalance = RebalanceRule(cfg)

    # L6: 回测层
    backtest = BacktestEngine(cfg, de, fe, signal_chain, weight_pipeline, builder, rebalance)

    return backtest, fe, de


def main():
    print("=" * 60)
    print("V60 Fusion v10 — 六层解耦架构")
    print("=" * 60)

    backtest, fe, de = build_strategy()

    # 加载数据
    print("\n[1/3] 加载数据...")
    data = de.load_all(warm_up=True)
    print(f"  {len(data)} ETFs 加载完成")

    # 预计算因子
    print("\n[2/3] 构建因子引擎...")
    fe.build(data)
    print(f"  因子构建完成")

    # 执行回测
    print("\n[3/3] 执行回测...")
    equity_df, trades_by_year = backtest.run(data)

    # 绩效分析
    analyzer = PerformanceAnalyzer()
    total_trades = sum(trades_by_year.values())
    p = analyzer.analyze(equity_df, total_trades)

    # 输出
    print(f"\n{'=' * 60}")
    print("V60 Fusion v10 Performance")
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

    # 保存结果
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result = {
        'version': 'v10',
        'performance': p,
        'trades': total_trades,
        'annual_trades': {str(k): v for k, v in trades_by_year.items()},
        'config': {
            'etf_count': len(data),
            'rebalance': 'weekly',
            'start': str(backtest.start.date()),
            'end': str(backtest.end.date()),
            'cost_per_side': backtest.bt_cfg['cost_per_side'],
        },
        'equity': [{'date': str(r.date), 'total': r.total, 'n': r.n}
                   for _, r in equity_df.iterrows()],
    }

    out_path = OUT_DIR / 'v60_fusion_v10_result.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {out_path}")

    return p


if __name__ == '__main__':
    main()
