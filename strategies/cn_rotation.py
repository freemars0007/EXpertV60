"""
V60 CN-Rotation Strategy
A股多资产轮动策略 — 26只ETF池 (A股宽基+行业+黄金+债券)
因子: trend_quality(0.35) + roc_120(0.30) + parkinson_vol_inv(0.20) + ma_resonance(0.15)
调仓: 每周五, 持仓8-12只
回测: 2017-2025
"""
import struct
import json
import warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

VIPDOC = Path("D:/tools/hlzq/vipdoc")
OUT_DIR = Path("D:/EXpertbuddy/output")

# ============================================================
# CONFIG
# ============================================================
START_DATE = pd.Timestamp('2017-01-01')
END_DATE = pd.Timestamp('2025-12-31')

# 持仓配置
MIN_HOLDINGS = 8
MAX_HOLDINGS = 12

# 手续费
COMMISSION = 0.0002   # 万二
SLIPPAGE = 0.0013     # 0.13%

# 因子权重
FACTOR_WEIGHTS = {
    'trend_quality': 0.35,
    'roc_120': 0.30,
    'parkinson_vol_inv': 0.20,
    'ma_resonance': 0.15,
}

# 防御参数
DEFENSE_THRESHOLD = 0.05   # 正动量占比<5%触发防御
DEFENSE_EXIT = 0.35         # 回升>35%解除防御

# 冷却期
COOLDOWN = 8  # 卖出后8周内不买回

# 体制参数
MA200_LOOKBACK = 200
MOMENTUM_WINDOW = 60
BREADTH_WINDOW = 63

# 单类上限
MAX_CATEGORY_PCT = {
    'A股宽基': 0.60,
    'A股行业': 0.70,
    '黄金商品': 0.30,
    '债券': 1.00,
}

# ============================================================
# 1. DATA
# ============================================================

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
            if date < 19000000 or date > 21000000:
                continue
            y, m, d = date // 10000, (date // 100) % 100, date % 100
            data.append({
                'date': pd.Timestamp(y, m, d),
                'open': vals[1]/100.0, 'high': vals[2]/100.0,
                'low': vals[3]/100.0, 'close': vals[4]/100.0,
                'volume': vals[5], 'amount': vals[6],
            })
        return pd.DataFrame(data).sort_values('date').set_index('date')
    except:
        return None


def load_pool(codes):
    data = {}
    for c in codes:
        code, mkt = c.split('.')
        df = load_day_file(mkt, code)
        if df is not None:
            data[c] = df
    return data


def get_category_map():
    """返回ETF代码到类别映射"""
    categories = {
        'A股宽基': ['510300.SH','510500.SH','159915.SZ','510050.SH','159919.SZ'],
        'A股行业': ['512880.SH','512690.SH','512100.SH','512010.SH','512480.SH',
                    '512800.SH','512660.SH','512720.SH','512170.SH','512890.SH',
                    '159995.SZ','512580.SH'],
        '黄金商品': ['518880.SH','518800.SH','159934.SZ','159937.SZ','518600.SH'],
        '债券': ['511010.SH','511260.SH','511220.SH','511380.SH'],
    }
    result = {}
    for cat, codes in categories.items():
        for c in codes:
            result[c] = cat
    return result


# ============================================================
# 2. FACTORS
# ============================================================

def calc_factors(df):
    close, high, low, vol = df['close'], df['high'], df['low'], df['volume']
    
    # MA
    ma10 = close.rolling(10).mean()
    ma20 = close.rolling(20).mean()
    ma60 = close.rolling(60).mean()
    ma200 = close.rolling(200).mean()
    
    # ATR
    tr = pd.concat([high-low, (high-close.shift(1)).abs(), (low-close.shift(1)).abs()], axis=1).max(axis=1)
    atr20 = tr.rolling(20).mean()
    
    fac = pd.DataFrame(index=df.index)
    
    # 趋势质量
    fac['trend_quality'] = (close - ma200) / (atr20 + 1e-10)
    
    # 120日动量
    fac['roc_120'] = close.pct_change(120)
    
    # Parkinson波动率(反向)
    hl_ln = np.log(high / (low + 1e-10))
    fac['parkinson_vol_inv'] = -1 * np.sqrt((hl_ln**2 / (4*np.log(2))).rolling(20).mean())
    
    # MA共振
    score = ((ma10>ma20).astype(int)+(ma20>ma60).astype(int)+(ma60>ma200).astype(int)
             -(ma10<ma20).astype(int)-(ma20<ma60).astype(int)-(ma60<ma200).astype(int))
    fac['ma_resonance'] = score.rolling(5).mean()
    
    # 市场体制辅助指标
    fac['above_ma200'] = (close > ma200).astype(int)
    fac['momentum_60'] = close.pct_change(60) > 0
    
    return fac


# ============================================================
# 3. REGIME DETECTION
# ============================================================

class RegimeDetector:
    """A股市场体制判断"""
    
    def __init__(self, data_pool):
        self.data = data_pool
        self.breadth_history = []
        
    def get_breadth(self, date, lookback=200):
        """计算MA200线上占比"""
        equity_etfs = [c for c in self.data 
                       if 'A股宽基' in get_category_map().get(c,'') or 'A股行业' in get_category_map().get(c,'')]
        above_count = 0
        total = 0
        for c in equity_etfs:
            df = self.data[c]
            if date not in df.index:
                continue
            close = df.loc[date, 'close']
            if len(df) < lookback + 1:
                continue
            idx = df.index.get_loc(date)
            if idx < lookback:
                continue
            ma200 = df.iloc[idx-lookback:idx]['close'].mean()
            if close > ma200:
                above_count += 1
            total += 1
        return above_count / max(total, 1)
    
    def get_momentum_breadth(self, date):
        """正动量(60日)占比"""
        equity_etfs = [c for c in self.data 
                       if 'A股宽基' in get_category_map().get(c,'') or 'A股行业' in get_category_map().get(c,'')]
        pos_count = 0
        total = 0
        for c in equity_etfs:
            df = self.data[c]
            if date not in df.index or len(df) < 61:
                continue
            idx = df.index.get_loc(date)
            if idx < 60:
                continue
            mom = df.iloc[idx]['close'] / df.iloc[idx-60]['close'] - 1
            if mom > 0:
                pos_count += 1
            total += 1
        return pos_count / max(total, 1)
    
    def detect(self, date) -> str:
        ab = self.get_breadth(date)
        self.breadth_history.append(ab)
        if len(self.breadth_history) > BREADTH_WINDOW:
            self.breadth_history = self.breadth_history[-BREADTH_WINDOW:]
        
        # 自适应阈值
        if len(self.breadth_history) >= 20:
            p80 = np.percentile(self.breadth_history, 80)
            p20 = np.percentile(self.breadth_history, 20)
        else:
            p80, p20 = 0.6, 0.3
        
        if ab > p80:
            return 'super_bull'
        elif ab > 0.5:
            return 'bull'
        elif ab > p20:
            return 'neutral'
        else:
            return 'bear'


# ============================================================
# 4. STRATEGY
# ============================================================

class CNRotationStrategy:
    
    def __init__(self, pool_codes, data):
        self.pool = pool_codes
        self.data = data
        self.cat_map = get_category_map()
        self.regime_detector = RegimeDetector(data)
        self.cooldown = {}  # code -> weeks remaining
        
        # Pre-compute factors
        self.factors = {}
        for c, df in data.items():
            self.factors[c] = calc_factors(df)
        
        # Results
        self.trades = []
        self.equity = []
        self.holdings = {}
    
    def get_score(self, date, code):
        """计算某只ETF在某个日期的综合得分"""
        if code not in self.factors:
            return np.nan
        fac = self.factors[code]
        if date not in fac.index:
            return np.nan
        
        total = 0
        for fname, weight in FACTOR_WEIGHTS.items():
            val = fac.loc[date, fname]
            if pd.isna(val):
                return np.nan
            total += val * weight
        return total
    
    def select_holdings(self, date, budget_ratio=1.0):
        """选股——返回(code, weight)列表"""
        scores = []
        for c in self.pool:
            if c not in self.data or date not in self.data[c].index:
                continue
            # 冷却检查
            if c in self.cooldown and self.cooldown[c] > 0:
                continue
            s = self.get_score(date, c)
            if pd.notna(s):
                scores.append((c, s, self.cat_map.get(c, '?')))
        
        if not scores:
            return []
        
        # 按得分排序
        scores.sort(key=lambda x: -x[1])
        
        # 体制感知持仓数
        regime = self.regime_detector.detect(date)
        if regime == 'super_bull':
            n_hold = MAX_HOLDINGS
        elif regime == 'bull':
            n_hold = 10
        elif regime == 'neutral':
            n_hold = 8
        else:
            n_hold = 6
        
        # 防御模式检测
        m_breadth = self.regime_detector.get_momentum_breadth(date)
        defense = m_breadth < DEFENSE_THRESHOLD
        
        selected = []
        cat_counts = defaultdict(int)
        
        for code, score, cat in scores:
            if len(selected) >= n_hold:
                break
            
            # 防御模式下只选黄金+债券
            if defense and cat not in ('黄金商品', '债券'):
                continue
            
            # 类别上限
            max_in_cat = int(n_hold * MAX_CATEGORY_PCT.get(cat, 0.5))
            if cat_counts[cat] >= max(max_in_cat, 1):
                continue
            
            selected.append((code, 1.0 / n_hold))  # 等权
            cat_counts[cat] += 1
        
        return selected
    
    def execute_trade(self, date, price, shares, is_buy):
        """执行交易，考虑滑点和手续费"""
        cost = COMMISSION + SLIPPAGE
        if is_buy:
            return price * (1 + cost) * shares
        else:
            return price * (1 - cost) * shares
    
    def run(self):
        """主回测循环"""
        # 找所有可用的周五
        all_dates = sorted(set.union(*(
            set(df.index[df.index >= START_DATE]) for df in self.data.values()
        )))
        fridays = [d for d in all_dates if d.weekday() == 4 and d >= START_DATE and d <= END_DATE]
        
        cash = 1_000_000  # 初始资金
        holdings = {}     # code -> shares
        
        print(f"CN-Rotation Backtest: {START_DATE.date()} ~ {END_DATE.date()}")
        print(f"  Pool: {len(self.pool)} ETFs, Rebalance: Weekly (Friday)")
        print(f"  Trading Fridays: {len(fridays)}")
        
        for i, date in enumerate(fridays):
            if i % 52 == 0:
                y = date.year
                print(f"  {y}... (cash={cash:,.0f})" if i > 0 else f"  {date.date()}...")
            
            # 估值
            total_value = cash
            for c, sh in list(holdings.items()):
                if c in self.data and date in self.data[c].index:
                    total_value += sh * self.data[c].loc[date, 'close']
            
            # 调仓
            selected = self.select_holdings(date)
            
            if selected:
                new_holdings = {}
                total_cash = cash
                
                # 先卖出现有持仓中不在新选中的
                for c, sh in list(holdings.items()):
                    if c in self.data and date in self.data[c].index:
                        price = self.data[c].loc[date, 'close']
                        if c not in [s[0] for s in selected]:
                            cash += self.execute_trade(date, price, sh, False)
                            self.cooldown[c] = COOLDOWN
                        else:
                            new_holdings[c] = sh
                            total_cash += sh * price
                
                total_cash = cash + sum(
                    new_holdings[c] * self.data[c].loc[date, 'close']
                    for c in new_holdings if c in self.data and date in self.data[c].index
                )
                
                # 买入新选中的
                for code, target_wt in selected:
                    if code not in self.data or date not in self.data[code].index:
                        continue
                    price = self.data[code].loc[date, 'close']
                    target_val = total_cash * target_wt
                    
                    if code in new_holdings:
                        current_val = new_holdings[code] * price
                        diff = target_val - current_val
                        if abs(diff) > price * 10:  # 最小交易额
                            if diff > 0:
                                shares = int(diff / price)
                                cash_needed = self.execute_trade(date, price, shares, True)
                                if cash_needed <= cash:
                                    cash -= cash_needed
                                    new_holdings[code] = new_holdings.get(code, 0) + shares
                            else:
                                shares = min(int(-diff / price), new_holdings.get(code, 0))
                                cash += self.execute_trade(date, price, shares, False)
                                new_holdings[code] = new_holdings.get(code, 0) - shares
                    else:
                        target_val = total_cash * target_wt
                        shares = int(target_val / price)
                        cash_needed = self.execute_trade(date, price, shares, True)
                        if cash_needed <= cash:
                            cash -= cash_needed
                            new_holdings[code] = shares
                
                # 清理零持仓
                new_holdings = {c: s for c, s in new_holdings.items() if s > 0}
                holdings = new_holdings
            
            # 更新冷却期
            for c in list(self.cooldown):
                self.cooldown[c] -= 1
                if self.cooldown[c] <= 0:
                    del self.cooldown[c]
            
            # 记录权益
            self.equity.append({
                'date': date,
                'cash': cash,
                'holdings_value': total_value - cash,
                'total': total_value,
                'holdings_count': len(holdings),
            })
        
        return pd.DataFrame(self.equity)


# ============================================================
# 5. PERFORMANCE
# ============================================================

def calc_performance(equity_df):
    equity_df = equity_df.copy()
    equity_df['date'] = pd.to_datetime(equity_df['date'])
    
    # 日度权益插值
    all_days = pd.date_range(equity_df['date'].min(), equity_df['date'].max(), freq='B')
    daily = equity_df.set_index('date').reindex(all_days).ffill()
    daily['return'] = daily['total'].pct_change()
    
    # 年化
    n_years = (daily.index[-1] - daily.index[0]).days / 365.25
    total_ret = daily['total'].iloc[-1] / daily['total'].iloc[0] - 1
    ann_ret = (1 + total_ret) ** (1 / n_years) - 1
    
    # 波动率
    ann_vol = daily['return'].std() * np.sqrt(252)
    
    # 夏普
    sharpe = (ann_ret - 0.02) / ann_vol if ann_vol > 0 else 0
    
    # 最大回撤
    peak = daily['total'].cummax()
    dd = (daily['total'] / peak - 1)
    max_dd = dd.min()
    
    # 年度收益
    annual = daily['return'].resample('YE').apply(
        lambda x: (1 + x).prod() - 1 if len(x) > 0 else 0
    )
    neg_years = (annual < 0).sum()
    
    # 胜率（周度）
    weekly = equity_df.copy()
    weekly['return'] = weekly['total'].pct_change()
    win_rate = (weekly['return'].dropna() > 0).mean()
    
    # 年交易次数
    n_trades_year = n_years * len(equity_df)
    # 实际交易天数
    trades_per_year = len(equity_df) / n_years
    
    return {
        'total_return': round(total_ret * 100, 2),
        'annual_return': round(ann_ret * 100, 2),
        'annual_vol': round(ann_vol * 100, 2),
        'sharpe': round(sharpe, 4),
        'max_drawdown': round(max_dd * 100, 2),
        'win_rate': round(win_rate * 100, 2),
        'neg_years': int(neg_years),
        'n_years': round(n_years, 1),
        'trades_per_year': round(trades_per_year, 1),
        'final_value': round(float(daily['total'].iloc[-1]), 0),
        'final_pct': round(total_ret * 100, 2),
        'annual_returns': {str(y.date()): round(float(v)*100,2) 
                           for y, v in zip(annual.index, annual.values)},
    }


# ============================================================
# MAIN
# ============================================================

def main():
    # 加载候选池
    with open("D:/EXpertbuddy/data/etf_candidate_pool.json", encoding='utf-8') as f:
        pool = json.load(f)
    
    cn_codes = []
    for codes in pool['strategy_cn_rotation']['pools'].values():
        cn_codes.extend(codes)
    
    print(f"Loading {len(cn_codes)} ETFs...")
    data = load_pool(cn_codes)
    print(f"  Loaded: {len(data)} ETFs")
    
    # 运行策略
    strategy = CNRotationStrategy(cn_codes, data)
    equity_df = strategy.run()
    
    # 绩效
    perf = calc_performance(equity_df)
    print(f"\n{'='*60}")
    print("CN-Rotation Performance")
    print(f"{'='*60}")
    print(f"  Total Return:    {perf['total_return']:+.2f}%")
    print(f"  Annual Return:   {perf['annual_return']:+.2f}%")
    print(f"  Annual Vol:      {perf['annual_vol']:.2f}%")
    print(f"  Sharpe:          {perf['sharpe']:.4f}")
    print(f"  Max Drawdown:    {perf['max_drawdown']:+.2f}%")
    print(f"  Win Rate:        {perf['win_rate']:.1f}%")
    print(f"  Negative Years:  {perf['neg_years']}/{perf['n_years']:.0f}")
    print(f"  Trades/Year:     {perf['trades_per_year']:.1f}")
    print(f"  Final Value:     {perf['final_value']:,.0f}")
    
    print(f"\n  Annual Returns:")
    for year, ret in sorted(perf['annual_returns'].items()):
        print(f"    {year}: {ret:+.2f}%")
    
    # 保存结果
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    equity_df['date'] = equity_df['date'].astype(str)
    result = {
        'performance': perf,
        'equity_curve': equity_df.to_dict(orient='records'),
        'config': {
            'pool_size': len(cn_codes),
            'factors': FACTOR_WEIGHTS,
            'holdings_range': [MIN_HOLDINGS, MAX_HOLDINGS],
            'start': str(START_DATE.date()),
            'end': str(END_DATE.date()),
        }
    }
    
    result_path = OUT_DIR / 'cn_rotation_result.json'
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nSaved: {result_path}")


if __name__ == '__main__':
    main()
