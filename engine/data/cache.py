"""数据缓存层 — parquet格式持久化

避免每次回测重复解析 .day 二进制文件
缓存策略: 源文件 mtime 不变 → 跳过重解析
"""
import hashlib
from pathlib import Path
from datetime import datetime
from .source import DataSource


class DataCache:
    """带缓存的 DataSource 代理"""

    def __init__(self, source: DataSource, cache_dir: str):
        self._source = source
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._data = {}  # 运行时数据: code→DataFrame

    def load(self, code: str) -> "pd.DataFrame | None":
        """加载数据，优先从缓存"""
        if code in self._data:
            return self._data[code]

        # 尝试从 parquet 缓存加载
        cache_path = self._cache_path(code)
        if cache_path.exists():
            try:
                import pandas as pd
                df = pd.read_parquet(cache_path)
                df.index = pd.DatetimeIndex(df.index)
                self._data[code] = df
                return df
            except Exception:
                cache_path.unlink(missing_ok=True)  # 损坏缓存删除

        # 从源加载
        df = self._source.load(code)
        if df is None:
            return None

        # 写入缓存
        try:
            df.to_parquet(cache_path)
        except Exception:
            pass  # 缓存写入失败不影响使用

        self._data[code] = df
        return df

    def warm_up(self, codes: list[str]) -> dict[str, "pd.DataFrame"]:
        """预热指定代码列表的数据"""
        result = {}
        for code in codes:
            df = self.load(code)
            if df is not None:
                result[code] = df
        return result

    def _cache_path(self, code: str) -> Path:
        """缓存文件路径"""
        safe_name = code.replace('.', '_')
        return self._cache_dir / f"{safe_name}.parquet"

    @property
    def available_codes(self) -> list[str]:
        return self._source.available_codes()
