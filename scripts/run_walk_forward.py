"""Walk-Forward 过拟合验证 — 执行脚本

验证 V60 Fusion v10 策略是否存在过拟合
"""
import sys, json
from pathlib import Path
sys.path.insert(0, 'D:/EXpertbuddy')

from engine.config import load_config
from engine.backtest import WalkForwardRunner


def main():
    print("=" * 70)
    print("  V60 Fusion v10 — Walk-Forward 过拟合验证")
    print("=" * 70)

    cfg = load_config()

    # 参数搜索网格 (3个关键参数)
    param_grid = {
        'vol_adaptive.target_vol': [0.16, 0.18, 0.20, 0.22],
        'gold_weakness.mom_threshold': [-0.02, -0.03, -0.05],
        'gold_boost.min_weight': [0.30, 0.35, 0.40],
    }

    # 初始化 WFA 运行器 (3年IS + 1年OOS)
    runner = WalkForwardRunner(cfg, is_years=3, oos_years=1, step_years=1)

    # 生成折叠
    folds = runner.generate_folds()
    print(f"\n折叠定义:")
    for f in folds:
        print(f"  Fold {f['fold_id']+1}: IS [{f['is_start'].date()} → {f['is_end'].date()}]  "
              f"OOS [{f['oos_start'].date()} → {f['oos_end'].date()}]")

    # 执行 WFA
    print(f"\n开始 Walk-Forward (4 params × 3 val × 3 val × 3 val = 108 combos/fold)")
    results = runner.run(param_grid)

    # 汇编报告
    report = runner.compile_report(results)
    runner.print_report(report)

    # 保存报告
    out_dir = Path("D:/EXpertbuddy/output")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "v60_fusion_v10_walk_forward.json"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nReport saved: {out_path}")

    return report


if __name__ == '__main__':
    main()
