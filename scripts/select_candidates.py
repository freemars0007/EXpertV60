"""
从ETF分类结果中选择34只候选池
A股宽基(5) + 行业ETF(12) + 跨境(8) + 黄金商品(5) + 债券(4)
选择标准：流动性（数据完整度）、多样性（覆盖不同资产/行业）
"""
import json

with open('D:/EXpertbuddy/data/etf_classified.json', encoding='utf-8') as f:
    data = json.load(f)

qualified = data['qualified']
by_code = {r['code']: r for r in qualified}

def get_info(code):
    r = by_code.get(code, {})
    return f"{code} {r.get('date_start','?')}~{r.get('date_end','?')} ({r.get('records','?')}条)"

# ============================================================
# 候选池
# ============================================================

# --- A股宽基 5只 ---
CN_BROAD = ['510300.SH', '510500.SH', '159915.SZ', '510050.SH', '159919.SZ']

# --- A股行业 12只 — 覆盖主要板块 ---
CN_SECTOR = [
    '512880.SH',  # 证券ETF
    '512690.SH',  # 酒ETF
    '512100.SH',  # 中证1000ETF
    '512010.SH',  # 医药ETF
    '512480.SH',  # 半导体ETF
    '512800.SH',  # 银行ETF
    '512660.SH',  # 军工ETF
    '512720.SH',  # 计算机ETF
    '512170.SH',  # 医疗ETF
    '512890.SH',  # 红利低波ETF
    '159995.SZ',  # 芯片ETF
    '512580.SH',  # 环保ETF
]

# --- 跨境 8只 ---
OS_CROSS = [
    '513100.SH',  # 纳指100ETF
    '513500.SH',  # 标普500ETF
    '513050.SH',  # 中概互联ETF
    '513520.SH',  # 日经ETF
    '159941.SZ',  # 纳指100ETF(深)
    '159605.SZ',  # 恒生科技ETF
    '159632.SZ',  # 纳指生物ETF
    '513300.SH',  # 日经225ETF
]

# --- 黄金商品 5只 ---
GOLD_CMDTY = [
    '518880.SH',  # 黄金ETF(华安)
    '518800.SH',  # 黄金基金
    '159934.SZ',  # 黄金ETF(易方达)
    '159937.SZ',  # 博时黄金
    '518600.SH',  # 上海金ETF
]

# --- 债券 4只 ---
BOND = [
    '511010.SH',  # 国债ETF
    '511260.SH',  # 十年国债ETF
    '511220.SH',  # 城投债ETF
    '511380.SH',  # 可转债ETF
]

# ============================================================
# 验证与输出
# ============================================================
pools = {
    'CN-Rotation': {
        'A股宽基': CN_BROAD,
        'A股行业': CN_SECTOR,
        '黄金商品': GOLD_CMDTY,
        '债券': BOND,
    },
    'OS-Trend': {
        '跨境': OS_CROSS,
    }
}

print("=" * 70)
print("ETF Candidate Pool: V60 双轨策略")
print("=" * 70)

total = 0
all_codes = []
for strategy, categories in pools.items():
    print(f"\n## {strategy}")
    for cat, codes in categories.items():
        print(f"\n  [{cat} — {len(codes)} 只]")
        for code in codes:
            info = get_info(code)
            status = 'OK' if code in by_code and int(by_code[code].get('records',0)) >= 252 else 'WARN'
            print(f"    {status} {info}")
            if code in by_code:
                all_codes.append(by_code[code])
            total += 1

print(f"\n{'=' * 70}")
print(f"Total candidates: {total}")
print(f"{'=' * 70}")

# Check data coverage
has_2017 = sum(1 for c in all_codes if c.get('date_start','') <= '2017-02-01')
has_2019 = sum(1 for c in all_codes if c.get('date_start','') <= '2019-02-01')
print(f"Data from 2017: {has_2017}/{total}")
print(f"Data from 2019: {has_2019}/{total}")

# Save candidate pool JSON
pool_json = {
    'strategy_cn_rotation': {
        'pools': {cat: codes for cat, codes in pools['CN-Rotation'].items()},
        'total': sum(len(c) for c in pools['CN-Rotation'].values()),
    },
    'strategy_os_trend': {
        'pools': {cat: codes for cat, codes in pools['OS-Trend'].items()},
        'total': sum(len(c) for c in pools['OS-Trend'].values()),
    },
    'all_candidates': [{
        'code': c['code'],
        'market': c['market'],
        'date_start': c.get('date_start',''),
        'date_end': c.get('date_end',''),
        'records': c['records'],
    } for c in all_codes],
}

with open('D:/EXpertbuddy/data/etf_candidate_pool.json', 'w', encoding='utf-8') as f:
    json.dump(pool_json, f, ensure_ascii=False, indent=2)
print(f"\nSaved: D:/EXpertbuddy/data/etf_candidate_pool.json")
