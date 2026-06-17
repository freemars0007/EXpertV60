"""DataEngine — 统管所有数据源与缓存

用法:
    engine = DataEngine(config)
    all_data = engine.load_all()  # 加载配置中定义的所有ETF
    pe_pct = engine.get_pe_pct(date, code)  # 取PE分位
"""
import pandas as pd
from pathlib import Path
from .source import VipdocSource, ValuationSource
from .cache import DataCache


class DataEngine:
    """数据引擎: 统一的数据入口"""

    def __init__(self, config: dict):
        self.cfg = config
        backtest_cfg = config['backtest']
        pool_cfg = config['pool']
        val_cfg = config['valuation']

        # 日期范围
        self.start_date = pd.Timestamp(backtest_cfg['start_date'])
        self.end_date = pd.Timestamp(backtest_cfg['end_date'])

        # OHLV数据
        vipdoc_root = config.get('data', {}).get('vipdoc_root', 'D:/tools/hlzq/vipdoc')
        vipdoc = VipdocSource(vipdoc_root)
        cache_dir = Path(__file__).parent.parent.parent / 'data' / 'cache_parquet'
        self._price_cache = DataCache(vipdoc, str(cache_dir))

        # 估值数据
        val_csv = (Path(__file__).parent.parent.parent / val_cfg['data_file']).resolve()
        self._valuation = ValuationSource(str(val_csv), val_cfg['index_map'])

        # 收集所有需要的代码
        self._all_codes = set()
        for group in ['cn_equity', 'cn_gold', 'cn_bond', 'os_equity', 'elastic_candidates']:
            self._all_codes.update(pool_cfg.get(group, []))

    def load_all(self, warm_up: bool = True) -> dict[str, pd.DataFrame]:
        """加载所有ETF数据"""
        if warm_up:
            return self._price_cache.warm_up(list(self._all_codes))

        data = {}
        for code in self._all_codes:
            df = self._price_cache.load(code)
            if df is not None:
                data[code] = df
        return data

    def load(self, code: str) -> pd.DataFrame | None:
        """加载单只ETF"""
        return self._price_cache.load(code)

    def get_pe_pct(self, date: pd.Timestamp, code: str) -> float | None:
        """获取PE分位值"""
        return self._valuation.get_factor(date, code)

    @property
    def pool(self) -> dict[str, list[str]]:
        """返回ETF池分类"""
        return {
            'cn_equity': list(self.cfg['pool']['cn_equity']),
            'cn_gold': list(self.cfg['pool']['cn_gold']),
            'cn_bond': list(self.cfg['pool']['cn_bond']),
            'os_equity': list(self.cfg['pool']['os_equity']),
            'elastic_candidates': list(self.cfg['pool']['elastic_candidates']),
            'elastic_boost_set': set(self.cfg['pool']['elastic_boost_set']),
        }

    @property
    def all_codes(self) -> list[str]:
        return sorted(self._all_codes)
