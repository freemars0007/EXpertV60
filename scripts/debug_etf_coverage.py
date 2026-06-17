"""
Debug: check ETF data availability at key dates
"""
import struct, json
from pathlib import Path
import pandas as pd
import numpy as np

VIPDOC = Path("D:/tools/hlzq/vipdoc")

def load_day_file(mkt, code):
    pfx = 'sh' if mkt == 'SH' else 'sz'
    fpath = VIPDOC / mkt.lower() / 'lday' / f'{pfx}{code}.day'
    if not fpath.exists():
        return None
    try:
        raw = fpath.read_bytes()
        n = len(raw) // 32
        data = []
        for i in range(n):
            vals = struct.unpack('8I', raw[i*32:(i+1)*32])
            date = vals[0]
            if date < 19000000: continue
            y, m, d = date // 10000, (date // 100) % 100, date % 100
            data.append({'date': pd.Timestamp(y,m,d), 'close': vals[4]/100})
        return pd.DataFrame(data).sort_values('date').set_index('date')
    except: return None

with open("D:/EXpertbuddy/data/etf_candidate_pool.json", encoding='utf-8') as f:
    pool = json.load(f)

codes = []
for v in pool['strategy_cn_rotation']['pools'].values():
    codes.extend(v)

test_dates = [pd.Timestamp('2017-01-06'), pd.Timestamp('2018-01-05'), pd.Timestamp('2019-01-04')]

for d in test_dates:
    print(f"\n--- {d.date()} ---")
    available = 0
    for c in codes:
        code, mkt = c.split('.')
        df = load_day_file(mkt, code)
        if df is not None and d in df.index:
            idx = df.index.get_loc(d)
            if idx >= 200:  # need 200 days for MA200
                available += 1
                # print(f"  {c}: idx={idx}")
    print(f"  ETFs with >=200 days data: {available}/{len(codes)}")
