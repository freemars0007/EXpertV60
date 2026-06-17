# pull_valuation_v2.py - batch pull index PE/PB using positional columns
import akshare as ak
import pandas as pd
from pathlib import Path

OUT = Path('D:/EXpertbuddy/data')
OUT.mkdir(exist_ok=True)

# Supported names in akshare stock_index_pe_lg/pb_lg
NAMES = ['上证50','沪深300','中证500','中证1000','创业板指',
         '证券公司','中证红利','全指医药','养老产业','中证传媒','中证军工',
         '中证白酒','全指信息','深证红利']

all_merged = []
for name in NAMES:
    try:
        pe_raw = ak.stock_index_pe_lg(symbol=name)
        pb_raw = ak.stock_index_pb_lg(symbol=name)
        # Positional columns
        cols = list(pe_raw.columns)
        # PE: col0=date, col1=index_val, col3=静态PE, col4=静态PE百分位
        # PB: col2=市净率, col4=市净率百分位
        pe_df = pd.DataFrame({
            'date': pd.to_datetime(pe_raw.iloc[:,0]),
            'PE': pe_raw.iloc[:,3],
            'PE_pct': pe_raw.iloc[:,4]
        })
        pb_df = pd.DataFrame({
            'date': pd.to_datetime(pb_raw.iloc[:,0]),
            'PB': pb_raw.iloc[:,2],
            'PB_pct': pb_raw.iloc[:,4]
        })
        merged = pd.merge(pe_df, pb_df, on='date', how='inner')
        merged['index'] = name
        merged = merged.dropna()
        path = OUT / f'val_{name}.csv'
        merged.to_csv(path, index=False)
        all_merged.append(merged)
        print(f'{name}: {len(merged)} rows ({merged["date"].min().date()}~{merged["date"].max().date()}) PE={merged["PE"].iloc[-1]:.2f}/{merged["PE_pct"].iloc[-1]:.0f}%')
    except Exception as e:
        print(f'{name}: FAILED - {e}')

if all_merged:
    # Combine all into one master file
    master = pd.concat(all_merged, ignore_index=True)
    master = master[['date','index','PE','PE_pct','PB','PB_pct']].sort_values(['index','date'])
    master_path = OUT / 'index_valuation_master.csv'
    master.to_csv(master_path, index=False)
    print(f'\nMaster file: {master_path} ({len(master)} rows, {master["index"].nunique()} indices)')
    print(f'Date range: {master["date"].min().date()} ~ {master["date"].max().date()}')
