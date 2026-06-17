"""数据层 — 统一数据接口

设计原则:
1. 所有数据操作不访问未来日期 → 任何按日期查询只能使用 <= date 的数据
2. 缓存层(parquet)与源层(.day/akshare)分离 → 透明切换
3. 数据不可变 — 加载后只读, 严禁原地修改

严禁: shift(-1), center=True, 全样本标准化, 未来数据拼接到当前窗口
"""
from abc import ABC, abstractmethod
from pathlib import Path
import struct
import numpy as np
import pandas as pd

# ============================================================
# 抽象接口
# ============================================================
class DataSource(ABC):
    """数据源抽象 — 每个数据源实现此接口"""
    @abstractmethod
    def load(self, code: str) -> pd.DataFrame | None:
        """加载单只标的全历史OHLCV"""
        ...

    @abstractmethod
    def available_codes(self) -> list[str]:
        """返回可用的代码列表"""
        ...

class FactorSource(ABC):
    """因子数据源抽象 — PE/估值等非OHLCV数据"""
    @abstractmethod
    def get_factor(self, date: pd.Timestamp, code: str) -> float | None:
        """获取某个日期某标的的因子值（不使用未来数据）"""
        ...

# ============================================================
# VIPDOC 通达信日线数据源
# ============================================================
class VipdocSource(DataSource):
    """通达信本地日线数据源 (.day 二进制格式)
    
    格式: 每条记录 32字节, 8个 uint32:
    [0]=日期(YYYYMMDD), [1]=开盘*100, [2]=最高*100, [3]=最低*100,
    [4]=收盘*100, [5]=成交额, [6]=成交量, [7]=保留
    """

    def __init__(self, vipdoc_root: str):
        self.root = Path(vipdoc_root)
        self._cache = {}  # 内存缓存: code→DataFrame

    def load(self, code: str) -> pd.DataFrame | None:
        """加载单只标的日线数据"""
        if code in self._cache:
            return self._cache[code]

        market = code.split('.')[1].lower()
        prefix = 'sh' if market == 'sh' else 'sz'
        code_num = code.split('.')[0]
        fp = self.root / market / 'lday' / f'{prefix}{code_num}.day'

        if not fp.exists():
            return None

        try:
            raw = fp.read_bytes()
            n_records = len(raw) // 32
            rows = []

            for i in range(n_records):
                offset = i * 32
                v = struct.unpack('8I', raw[offset:offset + 32])
                date_int = v[0]
                if date_int < 19000000:  # 跳过无效日期
                    continue

                y, m, d = date_int // 10000, (date_int // 100) % 100, date_int % 100
                rows.append({
                    'date': pd.Timestamp(year=y, month=m, day=d),
                    'open':  v[1] / 100.0,
                    'high':  v[2] / 100.0,
                    'low':   v[3] / 100.0,
                    'close': v[4] / 100.0,
                    'amount': v[5],
                    'volume': v[6],
                })

            if not rows:
                return None

            df = pd.DataFrame(rows).sort_values('date').set_index('date')
            # 确保索引类型正确
            df.index = pd.DatetimeIndex(df.index)
            self._cache[code] = df
            return df

        except Exception:
            return None

    def available_codes(self) -> list[str]:
        """返回所有可用的ETF代码"""
        codes = []
        for market in ('sh', 'sz'):
            lday_dir = self.root / market / 'lday'
            if not lday_dir.exists():
                continue
            for fp in lday_dir.glob('*.day'):
                fname = fp.stem
                # sh600xxx / sz159xxx
                code_num = fname[2:]  # 去掉前缀
                codes.append(f'{code_num}.{market.upper()}')
        return codes

# ============================================================
# 估值数据源 (akshare导出的CSV)
# ============================================================
class ValuationSource(FactorSource):
    """指数PE分位数据源
    
    数据从akshare导入，格式: date, PE, PE_pct, PB, PB_pct, index
    查询时只使用 <= date 的数据 — 严禁数据泄露
    """

    def __init__(self, csv_path: str, index_map: dict[str, str]):
        self.index_map = index_map
        self._data = None
        self._load_csv(csv_path)

    def _load_csv(self, csv_path: str):
        """加载估值CSV"""
        fp = Path(csv_path)
        if fp.exists():
            try:
                self._data = pd.read_csv(fp, parse_dates=['date'])
                self._data['date'] = pd.to_datetime(self._data['date'])
                self._data = self._data.sort_values(['index', 'date'])
            except Exception:
                self._data = None

    def get_factor(self, date: pd.Timestamp, code: str) -> float | None:
        """获取PE分位值（只使用 <= date 的数据）"""
        if self._data is None:
            return None

        idx_name = self.index_map.get(code)
        if idx_name is None:
            return None

        date_ts = pd.Timestamp(date)
        subset = self._data[
            (self._data['index'] == idx_name) &
            (self._data['date'] == date_ts)
        ]

        if len(subset) == 0:
            return None

        return float(subset.iloc[0]['PE_pct'])
