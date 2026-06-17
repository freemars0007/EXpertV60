"""组合构建层 — 选股 + 弹性池 + 调仓规则"""
import pandas as pd
import numpy as np


class PortfolioConstructor:
    """组合构建器"""

    def __init__(self, cfg: dict, factor_engine, data_engine):
        self.cfg = cfg
        self.fe = factor_engine
        self.de = data_engine
        self.pool_cfg = cfg['pool']
        self.pos_cfg = cfg['positioning']

    def _get_pos_config(self, regime_key: tuple) -> dict:
        """根据体制获取持仓数量配置 (兼容8状态和4状态)"""
        nh = self.pos_cfg['n_holdings']
        if len(regime_key) == 3:
            if regime_key == (1, 1, 1):
                return nh.get('dual_bull', nh['defense'])
            elif regime_key in {(1, 1, 0), (1, 0, 1), (0, 1, 1)}:
                return nh.get('transition', nh.get('cn_lead', nh['defense']))
            elif regime_key in {(1, 0, 0), (0, 1, 0)}:
                return nh.get('single', nh.get('os_lead', nh['defense']))
            return nh.get('defense', nh.get('defense', {}))
        else:
            # 4-state regime
            names = {(1, 1): 'dual_bull', (1, 0): 'cn_lead', (0, 1): 'os_lead'}
            name = names.get(regime_key, 'defense')
            return nh.get(name, nh.get('defense', {}))

    def _regime_name(self, regime_key: tuple) -> str:
        """tuple → regime name"""
        if len(regime_key) == 3:
            cn, os_s, g = regime_key
            if cn and os_s:
                return 'dual_bull'
            elif cn:
                return 'cn_lead'
            elif os_s:
                return 'os_lead'
            return 'defense'
        else:
            names = {(1, 1): 'dual_bull', (1, 0): 'cn_lead', (0, 1): 'os_lead'}
            return names.get(regime_key, 'defense')

    def build(self, date: pd.Timestamp, weights: dict[str, float], 
              regime_key: tuple) -> list[dict]:
        """构建持仓列表 (含截面动量 + 质量过滤 + 体制感知权重)

        Returns:
            [{code, weight, score}, ...]
        """
        pos = self._get_pos_config(regime_key)
        is_dual_bull = (regime_key == (1, 1, 1) or regime_key == (1, 1))
        regime = self._regime_name(regime_key)
        pool = self.de.pool

        selected = []

        # 1. CN权益 — 弹性池在双牛时激活
        cn_pool = list(pool['cn_equity'])
        if is_dual_bull:
            candidates = []
            for c in pool['elastic_candidates']:
                if c not in cn_pool:
                    s = self.fe.eq_score(date, c, regime)
                    if s > -900:
                        candidates.append((c, s))
            candidates.sort(key=lambda x: -x[1])
            for c, _ in candidates[:5]:  # 弹性池在双牛时取前5
                if c not in cn_pool:
                    cn_pool.append(c)

        elastic_set = pool['elastic_boost_set']
        cn_scores = self.fe.score_ranking(date, cn_pool, mode='eq', regime=regime)
        # 弹性池加分 (双牛)
        if is_dual_bull:
            cn_scores = [(c, s + 0.01 if c in elastic_set else s) for c, s in cn_scores]
        n_cn = min(pos.get('cn', 4), len(cn_scores))
        # 波动率加权: 低波动ETF获得更多仓位
        cn_selected = cn_scores[:n_cn]
        cn_weights = self._vol_weight_sizing(date, cn_selected, weights.get('cn_eq', 0))
        for (c, s), w in zip(cn_selected, cn_weights):
            selected.append({'code': c, 'weight': w, 'score': s, 'category': 'cn_eq'})

        # 2. 跨境权益
        os_pool = list(pool['os_equity'])
        os_scores = self.fe.score_ranking(date, os_pool, mode='os')
        n_os = min(pos.get('os', 2), len(os_scores))
        os_selected = os_scores[:n_os]
        os_weights = self._vol_weight_sizing(date, os_selected, weights.get('os', 0))
        for (c, s), w in zip(os_selected, os_weights):
            selected.append({'code': c, 'weight': w, 'score': s, 'category': 'os'})

        # 3. 黄金
        gold_pool = list(pool['cn_gold'])
        n_gold = min(pos.get('gold', 2), len(gold_pool))
        wt_per_gold = weights.get('cn_gold', 0) / max(n_gold, 1)
        for c in gold_pool[:n_gold]:
            selected.append({'code': c, 'weight': wt_per_gold, 'score': 0, 'category': 'cn_gold'})

        # 4. 债券
        bond_pool = list(pool['cn_bond'])
        n_bond = min(pos.get('bond', 1), len(bond_pool))
        wt_per_bond = weights.get('cn_bond', 0) / max(n_bond, 1)
        for c in bond_pool[:n_bond]:
            selected.append({'code': c, 'weight': wt_per_bond, 'score': 0, 'category': 'cn_bond'})

        return selected

    def _vol_weight_sizing(self, date, scores: list[tuple[str, float]], total_wt: float) -> list[float]:
        """得分加权: 高得分ETF获得更大权重
        
        权重 = total_wt × max(0, score_i) / Σ max(0, score_j)
        负得分ETF仍参与但权重缩至最低
        """
        if len(scores) <= 1:
            return [total_wt / max(len(scores), 1)] * len(scores)

        # 使用 max(0, score) 作为权重基础 (负分ETF也保留但权重大幅缩小)
        raw = [max(s, 0.001) for _, s in scores]
        total_raw = sum(raw)
        if total_raw <= 0:
            return [total_wt / len(scores)] * len(scores)
        
        return [total_wt * r / total_raw for r in raw]


class RebalanceRule:
    """调仓规则"""

    def __init__(self, cfg: dict):
        bt = cfg['backtest']
        self.min_trade_ratio = bt['min_trade_ratio']
        self.max_tolerance = bt['max_tolerance']
        self.cost = bt['cost_per_side']

    def should_trade(self, code: str, target_wt: float, current_wt: float, tv: float) -> str:
        """判断是否交易以及方向
        
        Returns: 'buy', 'sell', 'hold', 'none'
        """
        if abs(target_wt) < 1e-8:
            return 'none'

        wt_diff = abs(current_wt - target_wt)
        if wt_diff / max(target_wt, 0.01) < self.max_tolerance:
            return 'hold'

        trade_value = wt_diff * tv
        if trade_value < tv * self.min_trade_ratio:
            return 'hold'

        return 'buy' if target_wt > current_wt else 'sell'

    def execute_trade(self, code: str, action: str, price: float,
                      target_wt: float, current_shares: float,
                      cash: float, tv: float) -> tuple[float, float, float]:
        """执行单笔交易
        
        Returns: (new_cash, new_shares, cost_incurred)
        """
        if action in ('hold', 'none'):
            return cash, current_shares, 0.0

        target_value = tv * target_wt
        current_value = current_shares * price

        if action == 'buy':
            diff = target_value - current_value
            if diff <= 0:
                return cash, current_shares, 0.0
            shares = int(diff / price)
            cost = shares * price * (1 + self.cost)
            if cost <= cash:
                return cash - cost, current_shares + shares, cost * self.cost
            # 现金不足, 买能买的部分
            max_shares = int(cash / (price * (1 + self.cost)))
            if max_shares > 0:
                cost2 = max_shares * price * (1 + self.cost)
                return cash - cost2, current_shares + max_shares, cost2 * self.cost
            return cash, current_shares, 0.0

        else:  # sell
            diff = current_value - target_value
            if diff <= 0:
                return cash, current_shares, 0.0
            shares_to_sell = min(int(diff / price), current_shares)
            if shares_to_sell <= 0:
                return cash, current_shares, 0.0
            proceeds = shares_to_sell * price * (1 - self.cost)
            return cash + proceeds, current_shares - shares_to_sell, shares_to_sell * price * self.cost

    def calculate_tv(self, holdings: dict[str, float], data: dict,
                     date: pd.Timestamp, cash: float) -> float:
        """计算总价值"""
        hv = 0.0
        for c, sh in holdings.items():
            if c in data and date in data[c].index:
                hv += sh * data[c].loc[date]['close']
        return cash + hv
