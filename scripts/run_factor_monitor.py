"""因子IC + 衰减分析 — 执行脚本"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from engine.config import load_config
from engine.data import DataEngine
from engine.factors import FactorEngine, FactorMonitor


def main():
    print("=" * 60)
    print("  Factor IC Monitor — 因子质量检测")
    print("=" * 60)

    cfg = load_config("strategy_config_canonical")
    de = DataEngine(cfg)
    fe = FactorEngine(cfg, de)

    print("\n[1/2] Loading data...")
    data = de.load_all(warm_up=True)
    print(f"  {len(data)} ETFs")

    print("\n[2/2] Building factors + analyzing IC...")
    fe.build(data)
    
    fm = FactorMonitor(fe, data)
    reports = fm.analyze_all()
    fm.print_report(reports)

    # 衰减分析 (对最高IC因子)
    print(f"\n{'='*60}")
    print(f"  衰减分析 (510300.SH)")
    print(f"{'='*60}")
    for fn in ['momentum_scaled', 'vqp', 'lvm', 'ma200_dev']:
        decay = fm.decay_analysis('510300.SH', fn)
        if decay:
            print(f"  {fn}: peak_ic={decay['peak_ic']:.4f}, half_life={decay['half_life']}d")
            print(f"    horizons: {decay['horizons']}")

    # 评级总结
    print(f"\n{'='*60}")
    print(f"  因子评级汇总")
    print(f"{'='*60}")
    grades = {fn: r.grade for fn, r in reports.items()}
    for fn, g in sorted(grades.items(), key=lambda x: x[1]):
        r = reports[fn]
        action = {'A': '核心因子', 'B': '保留监控', 'C': '考虑降权', 'D': '建议淘汰'}
        print(f"  {fn}: {g} — {action.get(g, '?')} | IC={r.mean_ic:.4f} IR={r.ic_ir:.4f} {r.trend}")


if __name__ == '__main__':
    main()
