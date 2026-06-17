"""Parquet 缓存预热 — 一次性构建，所有回测零 .day 解析开销

用法: python scripts/prewarm_cache.py
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from engine.config import load_config
from engine.data import VipdocSource, DataCache


def main():
    print("Parquet Cache Pre-warmer")
    print("=" * 50)

    cfg = load_config()
    pool_cfg = cfg['pool']

    # 收集所有代码
    all_codes = set()
    for group in ['cn_equity', 'cn_gold', 'cn_bond', 'os_equity', 'elastic_candidates']:
        all_codes.update(pool_cfg.get(group, []))

    print(f"Total codes: {len(all_codes)}")

    # 源
    vipdoc_root = "D:/tools/hlzq/vipdoc"
    source = VipdocSource(vipdoc_root)
    cache_dir = Path(__file__).parent.parent / "data" / "cache_parquet"
    cache = DataCache(source, str(cache_dir))

    # 预热
    t0 = time.time()
    built = 0
    skipped = 0
    failed = 0

    for code in sorted(all_codes):
        cache_path = cache._cache_path(code)
        if cache_path.exists():
            skipped += 1
            continue

        df = cache.load(code)
        if df is not None:
            built += 1
            print(f"  {code}: {len(df)} rows, {df.index[0].date()} → {df.index[-1].date()}")
        else:
            failed += 1
            print(f"  {code}: FAILED")

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s: {built} built, {skipped} skipped, {failed} failed")
    print(f"Cache dir: {cache_dir}")


if __name__ == '__main__':
    main()
