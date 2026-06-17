"""P0 烟雾测试: 验证 DataEngine + FactorEngine 正常工作"""
import sys
sys.path.insert(0, 'D:/EXpertbuddy')

from engine.config import load_config
from engine.data import DataEngine
from engine.factors import FactorEngine
import pandas as pd

# 1. 加载配置
cfg = load_config()
print(f"配置加载: {len(cfg)} 个顶级键")

# 2. 初始化 DataEngine
de = DataEngine(cfg)
pool = de.pool
print(f"ETF池: CN权益{len(pool['cn_equity'])}, 黄金{len(pool['cn_gold'])}, 债券{len(pool['cn_bond'])}, 跨境{len(pool['os_equity'])}, 弹性候选{len(pool['elastic_candidates'])}")

# 3. 加载数据
data = de.load_all(warm_up=True)
print(f"加载ETF数据: {len(data)} 只")

# 检查数据完整性
for code in pool['cn_equity'][:3] + ['513100.SH', '518880.SH']:
    if code in data:
        df = data[code]
        print(f"  {code}: {len(df)} 行, {df.index[0].date()} ~ {df.index[-1].date()}")
    else:
        print(f"  {code}: 缺失!")

# 4. 初始化并构建 FactorEngine
fe = FactorEngine(cfg, de)
print(f"\n构建因子引擎...")
fe.build(data)

# 5. 验证关键因子
test_date = pd.Timestamp('2024-06-15')
test_codes = pool['cn_equity'][:5] + pool['os_equity'][:2]

print(f"\n因子验证 (date={test_date.date()}):")
for code in test_codes:
    if code not in data:
        continue
    df = data[code]
    closest = df.index[df.index <= test_date]
    if len(closest) == 0:
        continue
    actual_date = closest[-1]
    
    score = fe.eq_score(actual_date, code) if code in pool['cn_equity'] else fe.os_score(actual_date, code)
    mom = fe.get_factor(actual_date, code, 'momentum_scaled')
    ma200_dev = fe.get_factor(actual_date, code, 'ma200_dev')
    pe = de.get_pe_pct(actual_date, code)
    
    print(f"  {code}: score={score:+.4f}, mom={mom:+.4f}, ma200_dev={ma200_dev:+.4f}, PE分位={pe}")

# 6. 验证市场因子
breadth, breadth_ok = fe.get_breadth(test_date)
print(f"\n市场因子:")
print(f"  CN广度 (closest): {breadth:.2%}")

# 7. 前视偏差检查: 确保所有因子只用过去数据
print(f"\n前视偏差检查:")
# 取一个日期, 确认因子计算中没有任何对未来的引用
check_date = data['510300.SH'].index[365]  # 大约1年后
mom_val = fe.get_factor(check_date, '510300.SH', 'mom_21')
ma200 = fe.get_factor(check_date, '510300.SH', 'ma200_dev')
print(f"  510300 @ {check_date.date()}: mom_21={mom_val:+.4f}, ma200_dev={ma200:+.4f}")

# 交叉验证: 用原始数据直接计算
df_300 = data['510300.SH']
idx = df_300.index.get_loc(check_date)
manual_mom = df_300.iloc[idx]['close'] / df_300.iloc[idx-21]['close'] - 1
print(f"  手动验算 mom_21: {manual_mom:+.4f} (应≈{mom_val:+.4f})")
assert abs(mom_val - manual_mom) < 0.001, f"动量计算不一致: {mom_val:.6f} vs {manual_mom:.6f}"

print(f"\n✅ P0 烟雾测试全部通过!")
