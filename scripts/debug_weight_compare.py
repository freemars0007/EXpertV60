"""对比v9和v10在关键日期的权重差异"""
import sys
sys.path.insert(0, 'D:/EXpertbuddy')
import pandas as pd
import numpy as np

# v10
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

cfg = load_config()
de = DataEngine(cfg)
fe = FactorEngine(cfg, de)
data = de.load_all(warm_up=True)
fe.build(data)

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

# 测试几个关键日期
test_dates = [
    '2020-04-17',  # COVID恢复初期
    '2020-11-20',  # 牛市中期
    '2021-03-12',  # 高位震荡
    '2022-03-11',  # 熊市
    '2024-06-14',  # AI牛市
]

history = []
for date_str in test_dates:
    date = pd.Timestamp(date_str)
    # 找到最近的周五
    if date not in data['510300.SH'].index:
        print(f"  {date_str}: 无数据, 跳过")
        continue
    
    context = {
        'factor_engine': fe,
        'data_engine': de,
        'state_history': history,
    }
    
    # 信号
    signal_results = signal_chain.evaluate_all(date, context)
    regime_sig = signal_results.get('regime')
    regime_key = tuple(regime_sig.value) if regime_sig else (0,0,0)
    cn_breadth, _ = fe.get_breadth(date)
    
    # 权重
    tv = 1_000_000  # simulate
    context['signal_results'] = signal_results
    context['state'] = {'total_value': tv, 'peak': tv}
    
    w = weight_pipeline.process(date, context)
    
    # 打印
    print(f"\n{date_str} | CN广度={cn_breadth:.1%} | 体制={regime_key}")
    print(f"  信号: GW={signal_results.get('gold_weakness').triggered}, "
          f"VS={signal_results.get('vol_sentiment').triggered} (pct={signal_results.get('vol_sentiment').value:.1f}), "
          f"GB={signal_results.get('gold_boost').triggered}")
    
    # v9实际权重 (手动重建v9逻辑)
    # 直接输出v10的结果
    w_clean = {k: round(v, 4) for k, v in w.items()}
    print(f"  权重: {w_clean}")
    
    # 选股top3
    pool = de.pool
    cn_scores = []
    for c in pool['cn_equity'][:8]:  # 只看前8个
        s = fe.eq_score(date, c)
        if s > -900:
            cn_scores.append((c, round(s, 4)))
    cn_scores.sort(key=lambda x: -x[1])
    print(f"  CN top3: {cn_scores[:3]}")
    
    os_scores = fe.score_ranking(date, pool['os_equity'], mode='os')
    print(f"  OS top3: {[(c, round(s,4)) for c, s in os_scores[:3]]}")
    
    history.append({'date': date, 'cn_breadth': cn_breadth, 'regime_key': str(regime_key)})

print("\n\n--- v9 baseline for comparison ---")
print("v9 key dates from previous run:")
print("2020 Q1-Q2: heavy OS (US tech bull after COVID crash)")
print("2021: mixed, -1.55%")
print("2022: defensive, +0.18%")
print("2024: AI bull, +26.75%")
