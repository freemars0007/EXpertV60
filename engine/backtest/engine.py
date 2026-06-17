"""回测引擎 — 串联所有层, 执行完整策略回测

流程:
1. 初始化所有引擎和信号/权重链
2. 按调仓日遍历
3. 每调仓日: 体制检测 → 子策略信号 → 权重调整 → 选股 → 执行交易
4. 输出: 净值曲线 + 绩效报告

严禁: 未来函数, LOOK-AHEAD BIAS
"""
import pandas as pd
import numpy as np
from collections import defaultdict
from pathlib import Path


def market_impact(cfg: dict, notional: float, daily_volume: float = None) -> float:
    """市场冲击模型: 固定费率 + 流动性冲击
    
    基础费率 15bp + sqrt(交易额/日均成交额) * 5bp
    对于流动性差的ETF(日均<500万), 额外+3bp
    """
    base = cfg['backtest'].get('cost_per_side', 0.0015)
    if daily_volume is None or daily_volume <= 0 or notional <= 0:
        return base
    impact = np.sqrt(notional / max(daily_volume, 1e6)) * cfg.get('market_impact', {}).get('impact_factor', 0.0005)
    if daily_volume < 5_000_000:
        impact += 0.0003
    return base + min(impact, 0.005)  # 上限50bp

from ..data import DataEngine
from ..factors import FactorEngine
from ..signals import (
    SignalChain, RegimeDetector, GoldWeaknessSignal,
    VolSentimentSignal, GoldBullMomentumSignal,
)
from ..weights import (
    WeightPipeline, RegimeBaseWeighter, MomentumAdjuster,
    VolParityAdjuster, CorrelationBreaker,
    DrawdownBreaker, VolAdaptiveAdjuster,
)
from ..portfolio import PortfolioConstructor, RebalanceRule


class BacktestEngine:
    """完整回测引擎"""

    def __init__(self, cfg: dict, data_engine: DataEngine, factor_engine: FactorEngine,
                 signal_chain: SignalChain, weight_pipeline: WeightPipeline,
                 portfolio_builder: PortfolioConstructor, rebalance_rule: RebalanceRule):
        self.cfg = cfg
        self.de = data_engine
        self.fe = factor_engine
        self.signals = signal_chain
        self.weights = weight_pipeline
        self.builder = portfolio_builder
        self.rebalance = rebalance_rule

        self.bt_cfg = cfg['backtest']
        self.start = pd.Timestamp(self.bt_cfg['start_date'])
        self.end = pd.Timestamp(self.bt_cfg['end_date'])
        self.weekday = self.bt_cfg.get('rebalance_weekday', 4)
        self.daily = self.bt_cfg.get('rebalance_mode', 'weekly') == 'daily'

    def run(self, data: dict[str, pd.DataFrame] = None) -> tuple[pd.DataFrame, dict[int, int]]:
        """执行完整回测
        
        Returns:
            (equity_df, trades_by_year)
        """
        if data is None:
            data = self.de.load_all(warm_up=True)

        # 确定调仓日
        all_dates = sorted(set.union(*[set(df.index[df.index >= self.start]) for df in data.values()]))
        if self.daily:
            rebalance_dates = [d for d in all_dates if self.start <= d <= self.end]
        else:
            rebalance_dates = [d for d in all_dates if d.weekday() == self.weekday and self.start <= d <= self.end]

        print(f"回测引擎: {len(rebalance_dates)} 调仓日, {len(data)} 只ETF")

        # 回测状态
        cash = self.bt_cfg['initial_capital']
        holdings = {}       # code → shares
        entry_prices = {}   # code → entry_price
        peak_holding = {}   # code → peak_price since entry
        cooldown_until = {} # code → date (5天冷却, 不在冷却期内可重新买入)
        trades_by_year = defaultdict(int)
        equity = []
        state_history = []
        peak = cash

        atr_cfg = self.cfg.get('atr_stop', {})
        atr_enabled = atr_cfg.get('enabled', False)

        for idx, date in enumerate(rebalance_dates):
            # 进度报告
            if idx % 52 == 0:
                tv = self.rebalance.calculate_tv(holdings, data, date, cash)
                print(f"  {date.date()} total={tv:,.0f}")

            # 1. 信号检测
            context = {
                'factor_engine': self.fe,
                'data_engine': self.de,
                'state_history': state_history,
                'data': data,                # 原始OHLCV数据 (供VolAdaptive用)
            }
            signal_results = self.signals.evaluate_all(date, context)

            regime_sig = signal_results.get('regime')
            if regime_sig is None:
                regime_key = (0, 0)
            else:
                rv = regime_sig.value
                # 连续值 → 离散化 (兼容二元和连续模式)
                if hasattr(rv, '__iter__') and len(rv) == 2:
                    cn_v, os_v = float(rv[0]), float(rv[1])
                    regime_key = (int(cn_v > 0.5), int(os_v > 0.5))
                else:
                    regime_key = tuple(rv) if hasattr(rv, '__iter__') else (0, 0)

            # 2. CN牛状态
            cn_bull_keys = self.cfg['regime_matrix'].get('cn_bull_keys', ['dual_bull', 'cn_lead'])

            # 3. 权重调整 (管道含 P1/P2/黄金增强/cash等全部步骤，已归一化)
            tv = self.rebalance.calculate_tv(holdings, data, date, cash)
            context['signal_results'] = signal_results
            context['state'] = {'total_value': tv, 'peak': peak}

            w = self.weights.process(date, context)

            # 4. 选股
            selection = self.builder.build(date, w, regime_key)

            if not selection:
                continue

            # 5. 执行交易
            sel_codes = set(s['code'] for s in selection)

            # 5a. ATR止盈止损 (已禁用, 保留代码)
            if atr_enabled:
                mult = atr_cfg.get('stop_multiplier', 1.5)
                trail_m = atr_cfg.get('trail_multiplier', 3.0)
                trail_d = atr_cfg.get('trail_distance', 1.0)
                for c, sh in list(holdings.items()):
                    if c not in data or date not in data[c].index:
                        continue
                    px = data[c].loc[date]['close']
                    atr = self.fe.get_factor(date, c, 'atr14')
                    if pd.isna(atr) or atr <= 0:
                        continue
                    ep = entry_prices.get(c, px)
                    peak_holding[c] = max(peak_holding.get(c, px), px)
                    profit = px / ep - 1
                    if px < ep - mult * atr:
                        notional = sh * px
                        dv = data[c].loc[date].get('amount', 0) if 'amount' in data[c].columns else 0
                        cost = market_impact(self.cfg, notional, dv * 250)
                        cash += notional * (1 - cost)
                        trades_by_year[date.year] += 1
                        del holdings[c]; entry_prices.pop(c,None); peak_holding.pop(c,None)
                    elif (c in peak_holding and px < peak_holding[c] - trail_d * atr
                          and profit > trail_m * atr / ep):
                        notional = sh * px
                        dv = data[c].loc[date].get('amount', 0) if 'amount' in data[c].columns else 0
                        cost = market_impact(self.cfg, notional, dv * 250)
                        cash += notional * (1 - cost)
                        trades_by_year[date.year] += 1
                        del holdings[c]; entry_prices.pop(c,None); peak_holding.pop(c,None)

            # 5b. 高点回撤5%止盈 + 5天冷却
            for c, sh in list(holdings.items()):
                if c not in data or date not in data[c].index:
                    continue
                px = data[c].loc[date]['close']
                peak_holding[c] = max(peak_holding.get(c, px), px)
                if px < peak_holding[c] * 0.95:
                    notional = sh * px
                    dv = data[c].loc[date].get('amount', 0) if 'amount' in data[c].columns else 0
                    cost = market_impact(self.cfg, notional, dv * 250)
                    cash += notional * (1 - cost)
                    trades_by_year[date.year] += 1
                    del holdings[c]; entry_prices.pop(c,None); peak_holding.pop(c,None)
                    cooldown_until[c] = date + pd.Timedelta(days=7)

            # 5c. 卖出不在选股池的
            for c, sh in list(holdings.items()):
                if c not in sel_codes and c in data and date in data[c].index:
                    px = data[c].loc[date]['close']
                    notional = sh * px
                    dv = data[c].loc[date].get('amount', 0) if 'amount' in data[c].columns else 0
                    cost = market_impact(self.cfg, notional, dv * 250)
                    cash += notional * (1 - cost)
                    trades_by_year[date.year] += 1
                    del holdings[c]

            # 重新计算总价值
            tv_before = self.rebalance.calculate_tv(holdings, data, date, cash)

            # 买入/调整
            for s_item in selection:
                c = s_item['code']
                tw = s_item['weight']

                # 5天冷却期检查
                if c in cooldown_until and date < cooldown_until[c]:
                    continue

                if c not in data or date not in data[c].index:
                    continue

                px = data[c].loc[date]['close']
                cur_wt = (holdings.get(c, 0) * px) / tv_before if tv_before > 0 else 0
                action = self.rebalance.should_trade(c, tw, cur_wt, tv_before)

                if action in ('buy', 'sell'):
                    prev_shares = holdings.get(c, 0)
                    cash, holdings[c], cost_inc = self.rebalance.execute_trade(
                        c, action, px, tw, holdings.get(c, 0), cash, tv_before
                    )
                    if cost_inc > 0:
                        trades_by_year[date.year] += 1
                    # ATR止损: 新买入时记录入场价
                    if atr_enabled and action == 'buy' and prev_shares == 0:
                        entry_prices[c] = px
                        peak_prices[c] = px
                elif action == 'hold':
                    pass  # 持仓不变

            # 6. 记录净值
            tv = self.rebalance.calculate_tv(holdings, data, date, cash)
            peak = max(peak, tv)

            cn_breadth, _ = self.fe.get_breadth(date)
            equity.append({
                'date': date,
                'total': tv,
                'n': len(holdings),
                'cn_b': cn_breadth,
                'os_sig': regime_key[1] if len(regime_key) > 1 else 0,
                'g_sig': regime_key[2] if len(regime_key) > 2 else 0,
            })

            state_history.append({
                'date': date,
                'cn_breadth': cn_breadth,
                'regime_key': str(regime_key),
                'total_value': tv,
            })

        return pd.DataFrame(equity), dict(trades_by_year)


class PerformanceAnalyzer:
    """绩效分析器"""

    def __init__(self, risk_free_rate: float = 0.02):
        self.rf = risk_free_rate

    def analyze(self, equity_df: pd.DataFrame, total_trades: int) -> dict:
        """计算绩效指标"""
        edf = equity_df.copy()
        edf['date'] = pd.to_datetime(edf['date'])
        ad = pd.date_range(edf['date'].min(), edf['date'].max(), freq='B')
        d = edf.set_index('date').reindex(ad).ffill()
        d['ret'] = d['total'].pct_change()

        n_years = (d.index[-1] - d.index[0]).days / 365.25
        total_return = d['total'].iloc[-1] / d['total'].iloc[0] - 1
        ar = (1 + total_return) ** (1 / n_years) - 1
        av = d['ret'].std() * np.sqrt(252)

        # Sharpe
        sharpe = (ar - self.rf) / av if av > 0 else 0

        # Sortino
        neg_ret = d['ret'][d['ret'] < 0]
        down_std = neg_ret.std() * np.sqrt(252) if len(neg_ret) > 0 else 0.01
        sortino = (ar - self.rf) / down_std if down_std > 0 else 0

        # Max Drawdown
        dd_series = d['total'] / d['total'].cummax() - 1
        max_dd = dd_series.min()

        # Calmar
        calmar = ar / abs(max_dd) if max_dd != 0 else 0

        # 年收益
        annual = d['ret'].resample('YE').apply(
            lambda x: (1 + x).prod() - 1 if len(x) > 0 else 0
        )

        return {
            'total_return': round(total_return * 100, 2),
            'annual_return': round(ar * 100, 2),
            'annual_vol': round(av * 100, 2),
            'sharpe': round(sharpe, 4),
            'sortino': round(sortino, 4),
            'calmar': round(calmar, 4),
            'max_drawdown': round(max_dd * 100, 2),
            'neg_years': int((annual < 0).sum()),
            'n_years': round(n_years, 1),
            'final_value': round(float(d['total'].iloc[-1]), 0),
            'total_trades': total_trades,
            'annual_returns': {
                str(y)[:10]: round(float(v) * 100, 2)
                for y, v in zip(annual.index, annual.values)
            },
        }
