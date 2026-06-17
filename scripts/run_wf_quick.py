"""Walk-Forward 快速验证 — 3参数 × 3值 = 27组合 × 5折叠"""
import sys, json
from pathlib import Path
sys.path.insert(0, 'D:/EXpertbuddy')

from engine.config import load_config
from engine.backtest import WalkForwardRunner


def main():
    print("WFA Quick Run...")
    cfg = load_config()

    param_grid = {
        'vol_adaptive.target_vol': [0.16, 0.20, 0.24],
        'gold_weakness.mom_threshold': [-0.02, -0.03, -0.05],
        'gold_boost.min_weight': [0.30, 0.35, 0.40],
    }

    runner = WalkForwardRunner(cfg, is_years=3, oos_years=1, step_years=1)
    
    folds = runner.generate_folds()
    print(f"Folds: {len(folds)}")
    for f in folds:
        print(f"  F{f['fold_id']+1}: IS [{f['is_start'].date()}->{f['is_end'].date()}]  OOS [{f['oos_start'].date()}->{f['oos_end'].date()}]")

    results = runner.run(param_grid)
    report = runner.compile_report(results)
    runner.print_report(report)

    out_dir = Path("D:/EXpertbuddy/output")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "v60_fusion_v10_walk_forward.json"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {out_path}")
    return report


if __name__ == '__main__':
    main()
