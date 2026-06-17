"""
Phase 1 — ETF .day 文件扫描器
扫描 D:\tools\hlzq\vipdoc\{sh|sz}\lday\ 下所有 ETF .day 文件，
提取元信息：代码、市场、起始日、最新日、K线条数、文件大小
"""
import struct
import os
import json
import csv
from pathlib import Path

VIPDOC = Path("D:/tools/hlzq/vipdoc")
OUT_DIR = Path("D:/EXpertbuddy/data")

# ETF 代码段定义
ETF_SEGMENTS_SH = {
    '51xxxx': range(510000, 519999),
    '56xxxx': range(560000, 569999),
    '58xxxx': range(580000, 589999),
}
ETF_SEGMENTS_SZ = {
    '159xxx': range(159000, 159999),
    '16xxxx': range(160000, 169999),
}

def is_etf_sh(code: int) -> bool:
    for r in ETF_SEGMENTS_SH.values():
        if code in r:
            return True
    return False

def is_etf_sz(code: int) -> bool:
    for r in ETF_SEGMENTS_SZ.values():
        if code in r:
            return True
    return False

def read_day_meta(filepath: Path) -> dict | None:
    """读取.day文件头尾记录，返回元信息"""
    try:
        size = filepath.stat().st_size
        if size < 32:
            return None
        n_records = size // 32
        with open(filepath, 'rb') as f:
            # 第一条记录
            first = f.read(32)
            if len(first) < 32:
                return None
            date0, *rest0 = struct.unpack('8I', first)
            # 最后一条
            f.seek((n_records - 1) * 32)
            last = f.read(32)
            date_last, *rest_last = struct.unpack('8I', last)
        
        def tdx_date(d):
            if d < 19000000 or d > 21000000:
                return None
            y, m, day = d // 10000, (d // 100) % 100, d % 100
            return f"{y:04d}-{m:02d}-{day:02d}"
        
        return {
            'date_start': tdx_date(date0),
            'date_end': tdx_date(date_last),
            'records': n_records,
            'file_size': size,
        }
    except Exception:
        return None

def scan():
    results = []
    for mkt, base in [('SH', VIPDOC / 'sh' / 'lday'), ('SZ', VIPDOC / 'sz' / 'lday')]:
        print(f"Scanning {base} ...")
        files = sorted(base.glob("*.day"))
        for fp in files:
            name = fp.stem  # e.g. sh510300 or sz159915
            code_str = name[2:]  # drop prefix
            if not code_str.isdigit():
                continue
            code = int(code_str)
            if mkt == 'SH' and not is_etf_sh(code):
                continue
            if mkt == 'SZ' and not is_etf_sz(code):
                continue
            meta = read_day_meta(fp)
            if meta is None:
                continue
            meta['code'] = f"{code_str}.{mkt}"
            meta['market'] = mkt
            meta['filename'] = fp.name
            results.append(meta)
    
    results.sort(key=lambda x: (x['market'], x['code']))
    print(f"Total ETF .day files found: {len(results)}")
    return results

def classify_etf(code_str: str) -> str:
    """按代码段规则分类"""
    code = int(code_str.replace('.SH', '').replace('.SZ', ''))
    
    # 沪市
    if 510050 <= code <= 510190 or code == 510300 or code == 510500 or code == 510880 or 510200 <= code <= 510430:
        return 'A股宽基'
    if 511000 <= code <= 511099:
        return '债券'
    if 511200 <= code <= 511299:
        return '债券'
    if 511300 <= code <= 511399:
        return '债券'
    if 512000 <= code <= 512199:
        return 'A股行业'
    if 512200 <= code <= 512599:
        return 'A股行业'
    if 512600 <= code <= 512999:
        return 'A股行业'
    if 513000 <= code <= 513099:
        return '跨境'
    if 513100 <= code <= 513799:
        return '跨境'
    if 513800 <= code <= 513999:
        return '跨境'
    if 515000 <= code <= 515999:
        return 'A股行业'
    if 516000 <= code <= 516999:
        return 'A股行业'
    if 517000 <= code <= 518199:
        return 'A股行业'
    if 518600 <= code <= 518999:
        return '黄金商品'
    if 560000 <= code <= 569999:
        return 'A股行业'
    if 588000 <= code <= 589999:
        return 'A股主题'
    
    # 深市
    if 159000 <= code <= 159199:
        return 'A股宽基'
    if 159200 <= code <= 159299:
        return 'A股行业'
    if 159300 <= code <= 159399:
        return 'A股宽基'
    if 159400 <= code <= 159599:
        return 'A股行业'
    if 159600 <= code <= 159699:
        return '跨境'
    if 159700 <= code <= 159799:
        return 'A股行业'
    if 159800 <= code <= 159899:
        return '跨境'
    if 159900 <= code <= 159999:
        return '黄金商品'
    if 160000 <= code <= 169999:
        return 'A股行业'
    
    return '未分类'

if __name__ == '__main__':
    results = scan()
    
    # 分类
    for r in results:
        r['category'] = classify_etf(r['code'])
    
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Write CSV
    csv_path = OUT_DIR / 'etf_raw_scan.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['code', 'market', 'category', 'date_start', 'date_end', 'records', 'file_size', 'filename'])
        writer.writeheader()
        writer.writerows(results)
    print(f"\nCSV written: {csv_path}")
    
    # Summary by category
    from collections import Counter
    cats = Counter(r['category'] for r in results)
    print("\n--- Category Summary ---")
    for cat, cnt in cats.most_common():
        print(f"  {cat}: {cnt}")
    
    # Also write JSON
    json_path = OUT_DIR / 'etf_raw_scan.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nJSON written: {json_path}")
