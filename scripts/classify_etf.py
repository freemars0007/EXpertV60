"""
ETF分类器 — 基于代码段规则 + 知名ETF精确匹配
输出分类后的候选池 JSON
"""
import json
import csv
from collections import Counter

# ============================================================
# 知名ETF精确分类表 （代码→类别）
# ============================================================
ETF_ALIAS = {
    # --- 黄金 ---
    '518880': '黄金商品', '518800': '黄金商品', '518600': '黄金商品',
    '518660': '黄金商品', '518680': '黄金商品', '518850': '黄金商品',
    '518860': '黄金商品', '518890': '黄金商品',
    '159934': '黄金商品', '159937': '黄金商品',
    # --- 债券 ---
    '511010': '债券', '511020': '债券', '511030': '债券', '511060': '债券',
    '511090': '债券', '511220': '债券', '511260': '债券', '511270': '债券',
    '511380': '可转债', '511360': '货币债券',
    # --- A股宽基 ---
    '510050': 'A股宽基', '510210': 'A股宽基', '510300': 'A股宽基',
    '510310': 'A股宽基', '510330': 'A股宽基', '510350': 'A股宽基',
    '510500': 'A股宽基', '510510': 'A股宽基', '510880': 'A股宽基',
    '510020': 'A股宽基', '510030': 'A股宽基', '510010': 'A股宽基',
    '510630': 'A股宽基', '510660': 'A股宽基', '510760': 'A股宽基',
    '159901': 'A股宽基', '159915': 'A股宽基', '159919': 'A股宽基',
    '159922': 'A股宽基', '159925': 'A股宽基', '159905': 'A股宽基',
    '159906': 'A股宽基', '159908': 'A股宽基', '159909': 'A股宽基',
    '159910': 'A股宽基', '159912': 'A股宽基', '159916': 'A股宽基',
    '159918': 'A股宽基', '159920': 'A股宽基', '159923': 'A股宽基',
    '159928': 'A股宽基', '159929': 'A股宽基', '159930': 'A股宽基',
    # --- 跨境 ---
    '513100': '跨境', '513500': '跨境', '513050': '跨境',
    '513520': '跨境', '513060': '跨境', '513090': '跨境',
    '513130': '跨境', '513180': '跨境', '513220': '跨境',
    '513300': '跨境', '513010': '跨境', '513330': '跨境',
    '513650': '跨境', '513660': '跨境', '513010': '跨境',
    '159941': '跨境', '159605': '跨境', '159632': '跨境',
    '159659': '跨境', '159612': '跨境', '159660': '跨境',
    '159830': '跨境', '159866': '跨境', '159920': '跨境',
    '159954': '跨境',
    # --- 知名行业ETF ---
    '512880': 'A股行业', '512690': 'A股行业', '512100': 'A股行业',
    '512010': 'A股行业', '512480': 'A股行业', '512800': 'A股行业',
    '512580': 'A股行业', '512660': 'A股行业', '512170': 'A股行业',
    '512720': 'A股行业', '512890': 'A股行业', '512290': 'A股行业',
    '512200': 'A股行业', '512400': 'A股行业', '512760': 'A股行业',
    '512980': 'A股行业', '510050': 'A股宽基',
    '159995': 'A股行业', '159996': 'A股行业', '159992': 'A股行业',
    '159793': 'A股行业', '159766': 'A股行业', '159865': 'A股行业',
    '159949': 'A股行业', '159967': 'A股行业', '159928': 'A股宽基',
}

def classify_etf(code_str: str) -> str:
    """按代码段规则分类"""
    code = int(code_str.replace('.SH', '').replace('.SZ', ''))
    
    # 精确匹配优先
    if code_str.split('.')[0] in ETF_ALIAS:
        return ETF_ALIAS[code_str.split('.')[0]]
    
    # 沪市
    if code >= 510000 and code < 520000:
        if code >= 511000 and code <= 511099:
            return '债券'
        if code >= 511200 and code <= 511299:
            return '债券'
        if code >= 511300 and code <= 511399:
            return '债券'
        if code >= 513000 and code <= 513999:
            return '跨境'
        if code >= 518000 and code <= 518999:
            if code >= 518600:
                return '黄金商品'
            return 'A股行业'
        # 512/515/516/517 = 行业
        if code >= 515000 and code <= 517999:
            return 'A股行业'
        if code >= 512000 and code <= 512999:
            return 'A股行业'
        # remaining 510xxx = A股宽基
        return 'A股宽基'
    
    # 深市
    if code >= 159000 and code <= 159999:
        # 跨境
        if code >= 159600 and code <= 159699:
            if code in (159605, 159612, 159632, 159659, 159660):
                return '跨境'
            return 'A股行业'
        if code >= 159800 and code <= 159899:
            return '跨境'
        if code >= 159900 and code <= 159999:
            # 159901-159932: mostly A股宽基
            # 159933-159939: gold
            # 159940+: mostly A股行业
            if code in (159933, 159934, 159937, 159938, 159939):
                return '黄金商品'
            if code <= 159932:
                return 'A股宽基'
            return 'A股行业'
        if code <= 159199:
            return 'A股宽基'
        return 'A股行业'
    
    if code >= 160000 and code <= 169999:
        return 'A股行业'
    
    # 科创板/北交所
    if code >= 560000 and code <= 569999:
        return 'A股行业'
    if code >= 588000 and code <= 589999:
        return 'A股行业'
    
    return '未分类'


def filter_candidates(rows: list) -> dict:
    """过滤：数据>=252条、最新日>=2025-01-01"""
    qualified = []
    excluded = []
    for r in rows:
        recs = int(r['records'])
        end = r.get('date_end', '')
        if recs >= 252 and end >= '2025-01-01':
            qualified.append(r)
        else:
            excluded.append({'code': r['code'], 'records': recs, 'date_end': end, 'reason': '数据不足或过期'})
    return {'qualified': qualified, 'excluded': excluded}


if __name__ == '__main__':
    import pathlib
    csv_path = pathlib.Path('D:/EXpertbuddy/data/etf_raw_scan.csv')
    with open(csv_path, encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    # 分类
    for r in rows:
        r['category'] = classify_etf(r['code'])
    
    cats = Counter(r['category'] for r in rows)
    print("=== Updated Classification ===")
    for cat, cnt in cats.most_common():
        print(f"  {cat}: {cnt}")
    
    # 过滤
    result = filter_candidates(rows)
    qualified = result['qualified']
    cats2 = Counter(r['category'] for r in qualified)
    print("\n=== After Filter (≥252 records, ≥2025) ===")
    for cat, cnt in cats2.most_common():
        print(f"  {cat}: {cnt}")
    print(f"  Total qualified: {len(qualified)}")
    print(f"  Excluded: {len(result['excluded'])}")
    
    # 按候选池分类组
    pools = {}
    for r in qualified:
        pools.setdefault(r['category'], []).append(r)
    
    print("\n=== Pool Sizes ===")
    for cat, items in sorted(pools.items()):
        print(f"  {cat}: {len(items)} ETFs")
        # 列出每类前10只
        for item in sorted(items, key=lambda x: x['records'], reverse=True)[:10]:
            print(f"    {item['code']} {item['date_start']}~{item['date_end']} ({item['records']} recs)")
    
    # 保存
    out_path = pathlib.Path('D:/EXpertbuddy/data/etf_classified.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({'qualified': qualified, 'excluded': result['excluded']}, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {out_path}")
