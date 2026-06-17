"""权重引擎 — 可组合的权重调整管道

权重调整链: RegimeBaseWeight → MomentumAdjust → VolParity → CorrelationBreaker → DrawdownBreaker → VolAdaptive

每步 Adjuster 接收权重字典, 返回调整后的权重字典
"""
from abc import ABC, abstractmethod
import pandas as pd
import numpy as np


class WeightAdjuster(ABC):
    """权重调整器基类"""
    
    def __init__(self, name: str, priority: int = 0):
        self.name = name
        self.priority = priority  # 越小越先执行

    @abstractmethod
    def adjust(self, weights: dict[str, float], date: pd.Timestamp, context: dict) -> dict[str, float]:
        """调整权重
        
        Args:
            weights: 当前权重 {'os': 0.45, 'cn_eq': 0.25, ...}
            date: 调仓日期
            context: 上下文字典 (包含 signal_results, factor_engine, state 等)
        Returns:
            调整后的权重字典
        """
        ...

    def _normalize(self, weights: dict[str, float]) -> dict[str, float]:
        """归一化权重和为1"""
        total = sum(weights.values())
        if total <= 0:
            return weights
        return {k: v / total for k, v in weights.items()}


class RegimeBaseWeighter(WeightAdjuster):
    """体制基础权重: 从体制矩阵查表"""

    def __init__(self, cfg: dict):
        super().__init__("regime_base", priority=0)
        self.matrix = cfg['regime_matrix']

    def adjust(self, weights: dict, date: pd.Timestamp, context: dict) -> dict:
        regimes = context.get('signal_results', {})
        regime_sig = regimes.get('regime')
        
        if regime_sig is None or not regime_sig.triggered:
            # 默认全面防御
            key = "0,0,0"
        else:
            cn, os_s, g = regime_sig.value
            key = f"{cn},{os_s},{g}"

        base = self.matrix.get(key, self.matrix.get("0,0,0", {}))
        return dict(base)


class MomentumAdjuster(WeightAdjuster):
    """动量调整: 正动量市场加仓位"""

    def __init__(self, cfg: dict):
        super().__init__("momentum", priority=10)
        self.acfg = cfg['adjustments']['momentum']
        self.cn_proxies = ['510300.SH', '510500.SH', '159915.SZ']
        self.os_proxies = ['513100.SH', '513500.SH']

    def adjust(self, weights: dict, date: pd.Timestamp, context: dict) -> dict:
        fe = context['factor_engine']
        w = dict(weights)

        # CN动量信号
        cn_scores = []
        for c in self.cn_proxies:
            mom21 = fe.get_factor(date, c, 'mom_21')
            if not pd.isna(mom21):
                cn_scores.append(1 if mom21 > 0 else 0)
        cn_mom = sum(cn_scores) / max(len(cn_scores), 1) if cn_scores else 0.5

        # OS动量信号
        os_scores = []
        for c in self.os_proxies:
            mom21 = fe.get_factor(date, c, 'mom_21')
            if not pd.isna(mom21):
                os_scores.append(1 if mom21 > 0 else 0)
        os_mom = sum(os_scores) / max(len(os_scores), 1) if os_scores else 0.5

        shift = self.acfg['os_shift']
        w['os'] += shift * os_mom - shift * cn_mom
        w['os'] = np.clip(w['os'], self.acfg['os_bounds'][0], self.acfg['os_bounds'][1])

        # 保持 cn_eq + os 总和不变
        total_risk = w['os'] + w.get('cn_eq', 0)
        w['cn_eq'] = total_risk - w['os']

        # 趋势强度加成: CN广度>80%时从债券挪3%给CN权益
        breadth, _ = fe.get_breadth(date)
        if breadth > 0.80 and w.get('cn_bond', 0) >= 0.03:
            w['cn_bond'] -= 0.03
            w['cn_eq'] += 0.03

        return w


class VolParityAdjuster(WeightAdjuster):
    """波动率平价: 缩减高波动资产权重"""

    def __init__(self, cfg: dict):
        super().__init__("vol_parity", priority=20)
        self.acfg = cfg['adjustments']['vol_parity']
        self.window = self.acfg['window']

    def adjust(self, weights: dict, date: pd.Timestamp, context: dict) -> dict:
        fe = context['factor_engine']
        w = dict(weights)

        cn_vols = []
        for c in self.acfg['cn_proxy']:
            hv = fe.get_factor(date, c, 'hv_63')
            if not pd.isna(hv):
                cn_vols.append(hv)

        os_vols = []
        for c in self.acfg['os_proxy']:
            hv = fe.get_factor(date, c, 'hv_63')
            if not pd.isna(hv):
                os_vols.append(hv)

        if not cn_vols or not os_vols:
            return w

        cn_v = np.mean(cn_vols)
        os_v = np.mean(os_vols)
        ratio = cn_v / max(os_v, 1e-10)
        adj = np.clip(ratio, *self.acfg['ratio_bounds'])

        w['os'] *= adj
        w['cn_eq'] *= (2 - adj)

        return self._normalize(w)


class CorrelationBreaker(WeightAdjuster):
    """相关性断路器
    
    CN-OS相关 > 0.70 → 减持权益10%转向黄金
    CN-OS相关 < -0.10 → 增持权益10%
    """

    def __init__(self, cfg: dict):
        super().__init__("correlation_cb", priority=30)
        self.ccfg = cfg['adjustments']['correlation_cb']

    def adjust(self, weights: dict, date: pd.Timestamp, context: dict) -> dict:
        fe = context['factor_engine']
        corr = fe.get_cn_os_corr(date)

        if pd.isna(corr):
            return weights

        w = dict(weights)

        if corr > self.ccfg['high_corr']:
            reduce = self.ccfg['reduction']
            w['os'] = max(0.05, w.get('os', 0) - reduce * self.ccfg['os_weight_share'])
            w['cn_eq'] = max(0.02, w.get('cn_eq', 0) - reduce * self.ccfg['cn_weight_share'])
            w['cn_gold'] = w.get('cn_gold', 0.05) + reduce

        elif corr < self.ccfg['low_corr']:
            boost = self.ccfg['reduction']  # 使用相同幅度
            w['os'] = min(0.80, w.get('os', 0) + boost * self.ccfg['boost_os_share'])
            w['cn_eq'] = min(0.40, w.get('cn_eq', 0) + boost * self.ccfg['boost_cn_share'])
            w['cn_gold'] = max(0.05, w.get('cn_gold', 0) - boost)

        return self._normalize(w)


class DrawdownBreaker(WeightAdjuster):
    """回撤断路器

    DD 10-15%: 权益 ×0.50
    DD 15-20%: 权益 ×0.25
    DD >20%:   权益 ×0.25 (same as above)
    减持部分 70%转黄金, 30%转债券
    """

    def __init__(self, cfg: dict):
        super().__init__("drawdown_cb", priority=40)
        self.dcfg = cfg['adjustments']['dd_cb']

    def adjust(self, weights: dict, date: pd.Timestamp, context: dict) -> dict:
        state = context.get('state', {})
        tv = state.get('total_value', 0)
        peak = state.get('peak', tv)

        if peak <= 0 or tv <= 0:
            return weights

        dd = tv / peak - 1
        w = dict(weights)

        if dd > self.dcfg['mild_threshold']:
            return w  # DD在10%以内, 不触发

        eq_total = w.get('os', 0) + w.get('cn_eq', 0)

        if dd < self.dcfg['extreme_threshold']:
            w['os'] *= 0.25
            w['cn_eq'] *= 0.25
        elif dd < self.dcfg['severe_threshold']:
            w['os'] *= 0.50
            w['cn_eq'] *= 0.50
        else:
            # 温和回撤: 不变
            return w

        reduced = eq_total - (w['os'] + w['cn_eq'])
        w['cn_gold'] = w.get('cn_gold', 0.05) + reduced * self.dcfg['gold_allocation']
        w['cn_bond'] = w.get('cn_bond', 0.05) + reduced * self.dcfg['bond_allocation']

        return self._normalize(w)


class VolAdaptiveAdjuster(WeightAdjuster):
    """波动率自适应仓位
    
    使用14日回报波动率 vs 目标 (v9: 20%) → 缩仓进现金
    """

    def __init__(self, cfg: dict):
        super().__init__("vol_adaptive", priority=50)
        self.vcfg = cfg['vol_adaptive']

    def adjust(self, weights: dict, date: pd.Timestamp, context: dict) -> dict:
        w = dict(weights)
        data = context.get('data')
        if data is None:
            return w

        proxy_vols = []
        import numpy as np
        for pc in self.vcfg['proxies']:
            if pc in data and date in data[pc].index:
                pdf = data[pc]
                pidx = pdf.index.get_loc(date)
                if pidx >= 14:
                    prets = pdf.iloc[pidx - 13:pidx + 1]['close'].pct_change().dropna()
                    if len(prets) > 5:
                        proxy_vols.append(prets.std() * np.sqrt(252))

        if not proxy_vols:
            w.pop('cash', None)
            return w

        cv = np.mean(proxy_vols)
        vol_scale = max(self.vcfg['floor'],
                       min(1.0, self.vcfg['target_vol'] / max(cv, 1e-10)))

        if vol_scale < 0.999:  # 需要缩仓
            for k in ['os', 'cn_eq', 'cn_gold']:
                if k in w:
                    w[k] *= vol_scale
            w['cash'] = 1.0 - sum(v for k, v in w.items() if k != 'cash')
        else:
            w.pop('cash', None)

        # 总权重已是1.0, 不需额外归一化
        return w


class GoldWeaknessAdjuster(WeightAdjuster):
    """P1: 黄金弱势 — 双牛时黄金减至10%, 释放给权益"""

    def __init__(self, cfg: dict):
        super().__init__("gold_weakness", priority=5)
        self.gw_cfg = cfg['gold_weakness']
        self.gold_sig_cfg = cfg['signals']

    def adjust(self, weights: dict, date: pd.Timestamp, context: dict) -> dict:
        w = dict(weights)
        regimes = context.get('signal_results', {})
        regime_sig = regimes.get('regime')
        if regime_sig is None:
            return w
        regime_key = tuple(regime_sig.value)

        # 仅双牛时触发
        if regime_key != (1, 1, 1):
            return w

        fe = context['factor_engine']
        ref = self.gold_sig_cfg['gold_ref']
        mom3 = fe.get_factor(date, ref, 'mom_63')
        if pd.isna(mom3) or mom3 >= self.gw_cfg['mom_threshold']:
            return w

        release = w.get('cn_gold', 0.25) - self.gw_cfg['release_to']
        if release > 0:
            w['cn_gold'] = self.gw_cfg['release_to']
            eq_sum = w.get('os', 0) + w.get('cn_eq', 0)
            if eq_sum > 0:
                w['os'] += release * w['os'] / eq_sum
                w['cn_eq'] += release * w['cn_eq'] / eq_sum
        return w


class VolSentimentAdjuster(WeightAdjuster):
    """P2: 低波动率情绪 — CN牛状态时从债券挪3%给CN权益"""

    def __init__(self, cfg: dict):
        super().__init__("vol_sentiment", priority=60)
        self.vsc = cfg['vol_sentiment']
        self.cn_bull_keys = cfg['regime_matrix']['cn_bull_keys']

    def adjust(self, weights: dict, date: pd.Timestamp, context: dict) -> dict:
        w = dict(weights)
        regimes = context.get('signal_results', {})
        regime_sig = regimes.get('regime')
        if regime_sig is None:
            return w
        regime_key = tuple(regime_sig.value)
        key_str = f"{regime_key[0]},{regime_key[1]},{regime_key[2]}"

        # 仅CN牛状态
        if key_str not in self.cn_bull_keys:
            return w

        fe = context['factor_engine']
        vp = fe.get_vol_pct(date)
        if pd.isna(vp) or vp >= self.vsc['low_vol_threshold']:
            return w

        take = min(w.get('cn_bond', 0), self.vsc['bond_take'])
        if take > 0:
            w['cn_bond'] = max(0, w.get('cn_bond', 0) - take)
            w['cn_eq'] = w.get('cn_eq', 0) + take
        return self._normalize(w)


class GoldBullBoostAdjuster(WeightAdjuster):
    """黄金牛市增强 — 非双牛时黄金强则最低仓位35%"""

    def __init__(self, cfg: dict):
        super().__init__("gold_boost", priority=70)
        self.gbc = cfg['gold_boost']
        self.gold_ref = cfg['signals']['gold_ref']

    def adjust(self, weights: dict, date: pd.Timestamp, context: dict) -> dict:
        w = dict(weights)
        regimes = context.get('signal_results', {})
        regime_sig = regimes.get('regime')
        if regime_sig is None:
            return w
        regime_key = tuple(regime_sig.value)

        # 非双牛
        if regime_key == (1, 1, 1):
            return w

        fe = context['factor_engine']
        mom3 = fe.get_factor(date, self.gold_ref, 'mom_63')
        above_ma = fe.get_factor(date, self.gold_ref, 'above_ma200')
        if pd.isna(mom3) or pd.isna(above_ma):
            return w

        if not (above_ma > 0 and mom3 > self.gbc['mom_threshold']):
            return w

        cur_gold = w.get('cn_gold', 0)
        if cur_gold < self.gbc['min_weight']:
            deficit = self.gbc['min_weight'] - cur_gold
            w['cn_gold'] = self.gbc['min_weight']
            bond_take = min(w.get('cn_bond', 0), deficit * self.gbc['bond_share'])
            w['cn_bond'] = max(0, w.get('cn_bond', 0) - bond_take)
            remaining = deficit - bond_take
            if remaining > 0:
                risk_sum = w.get('os', 0) + w.get('cn_eq', 0)
                if risk_sum > remaining:
                    w['os'] -= remaining * w['os'] / risk_sum
                    w['cn_eq'] -= remaining * w['cn_eq'] / risk_sum
                else:
                    w['os'] = 0.03
                    w['cn_eq'] = 0.02
        return self._normalize(w)


class WeightPipeline:
    """权重调整管道: 按优先级链式执行

    管道顺序:
    1. RegimeBaseWeighter (p=0)      — 体制基础权重
    2. GoldModulationAdjuster (p=5)  — 统一黄金调节器
    3. MomentumAdjuster (p=10)       — 动量调整
    4. VolParityAdjuster (p=20)      — 波动率平价
    5. CorrelationBreaker (p=30)     — 相关性断路器
    6. DrawdownBreaker (p=40)        — 回撤断路器
    7. VolAdaptiveAdjuster (p=50)    — 波动率自适应
    """

    def __init__(self, adjusters: list[WeightAdjuster]):
        sorted_adj = sorted(adjusters, key=lambda a: a.priority)
        self._adjusters = sorted_adj

    def process(self, date: pd.Timestamp, context: dict) -> dict[str, float]:
        """执行完整的权重调整链"""
        weights = {}
        for adj in self._adjusters:
            weights = adj.adjust(weights, date, context)
        return weights


# ============================================================
# L4: 风险预算权重 (替代固定体制矩阵)
# ============================================================

class RiskBudgetWeighter(WeightAdjuster):
    """风险预算权重器 — 双线性插值 + 波动率调整
    
    步骤:
    1. 从连续体制得分 bilinear interpolate 四状态权重
    2. 风险资产(OS/CN)按 1/vol 重新分配
    3. 保持黄金/债券绝对权重
    """

    def __init__(self, cfg: dict):
        super().__init__("risk_budget", priority=0)
        self.matrix = cfg['regime_matrix']

    def adjust(self, weights, date, context):
        import numpy as np
        regimes = context.get('signal_results', {})
        rs = regimes.get('regime')
        if rs is None:
            return dict(self.matrix['defense'])
        
        val = rs.value
        if hasattr(val, '__iter__') and len(val) == 2:
            cn_score, os_score = float(val[0]), float(val[1])
        else:
            return dict(self.matrix['defense'])

        # 双线性插值
        db = self.matrix['dual_bull']
        cl = self.matrix['cn_lead']
        ol = self.matrix['os_lead']
        df = self.matrix['defense']

        w = {}
        for k in ['os', 'cn_eq', 'cn_gold', 'cn_bond']:
            w[k] = (cn_score * os_score * db[k] +
                    cn_score * (1 - os_score) * cl[k] +
                    (1 - cn_score) * os_score * ol[k] +
                    (1 - cn_score) * (1 - os_score) * df[k])

        # 风险预算: 按 1/vol 在 OS/CN 间重新分配
        fe = context['factor_engine']
        os_vols = []
        for c in ['513100.SH', '513500.SH']:
            hv = fe.get_factor(date, c, 'hv_63')
            if not pd.isna(hv) and hv > 0:
                os_vols.append(hv)
        cn_vols = []
        for c in ['510300.SH', '510500.SH']:
            hv = fe.get_factor(date, c, 'hv_63')
            if not pd.isna(hv) and hv > 0:
                cn_vols.append(hv)

        if os_vols and cn_vols:
            os_v = np.mean(os_vols)
            cn_v = np.mean(cn_vols)
            if os_v > 0 and cn_v > 0:
                risk_total = w['os'] + w['cn_eq']
                if risk_total > 0:
                    rb_os = w['os'] / os_v
                    rb_cn = w['cn_eq'] / cn_v
                    scale = risk_total / (rb_os + rb_cn) if (rb_os + rb_cn) > 0 else 1
                    w['os'] = rb_os * scale
                    w['cn_eq'] = rb_cn * scale

        return w


class VolRebalanceAdjuster(WeightAdjuster):
    """波动率再平衡: 离散体制后按 1/vol 重新分配 OS/CN
    
    在 SimpleRegimeBaseWeighter 之后运行, 不改变总权益敞口, 仅优化 OS/CN 比例
    """

    def __init__(self, cfg: dict):
        super().__init__("vol_rebalance", priority=3)

    def adjust(self, weights, date, context):
        import numpy as np
        w = dict(weights)
        fe = context['factor_engine']
        
        os_vols = []
        for c in ['513100.SH', '513500.SH']:
            hv = fe.get_factor(date, c, 'hv_63')
            if not pd.isna(hv) and hv > 0:
                os_vols.append(hv)
        cn_vols = []
        for c in ['510300.SH', '510500.SH']:
            hv = fe.get_factor(date, c, 'hv_63')
            if not pd.isna(hv) and hv > 0:
                cn_vols.append(hv)

        if os_vols and cn_vols and w.get('os', 0) > 0 and w.get('cn_eq', 0) > 0:
            os_v = np.mean(os_vols)
            cn_v = np.mean(cn_vols)
            risk_total = w['os'] + w['cn_eq']
            if os_v > 0 and cn_v > 0 and risk_total > 0:
                rb_os = risk_total / os_v
                rb_cn = risk_total / cn_v
                total_rb = rb_os + rb_cn
                w['os'] = risk_total * rb_os / total_rb
                w['cn_eq'] = risk_total * rb_cn / total_rb
        
        return w


# ============================================================
# L3+L4 兼容管道
# ============================================================

class ContinuousRegimePipeline(WeightPipeline):
    """连续体制 + 风险预算的权重管道
    
    顺序:
    1. RiskBudgetWeighter (p=0)  — 连续体制权重
    2. MomentumAdjuster (p=10)   — 动量微调
    3. VolParityAdjuster (p=20)  — 波动率平价
    4. CorrelationBreaker (p=30)
    5. DrawdownBreaker (p=40)
    6. VolAdaptiveAdjuster (p=50)
    7. GoldModulationAdjuster (p=5) — 黄金调节 (早于动量)
    """
    pass

class SimpleRegimeBaseWeighter(WeightAdjuster):
    """4状态基础权重 (dual_bull/cn_lead/os_lead/defense)"""

    def __init__(self, cfg: dict):
        super().__init__("regime_base", priority=0)
        self.matrix = cfg['regime_matrix']

    def adjust(self, weights, date, context):
        regimes = context.get('signal_results', {})
        rs = regimes.get('regime')
        if rs is None:
            return dict(self.matrix['defense'])
        key = tuple(rs.value) if hasattr(rs.value, '__iter__') else (0, 0)
        names = {(1, 1): 'dual_bull', (1, 0): 'cn_lead', (0, 1): 'os_lead', (0, 0): 'defense'}
        return dict(self.matrix.get(names.get(key, 'defense'), self.matrix['defense']))


class GoldModulationAdjuster(WeightAdjuster):
    """统一黄金调节器 (合并P1弱势+P3增强, 去除P2波动率情绪)"""

    def __init__(self, cfg: dict):
        super().__init__("gold_modulation", priority=5)
        self.gm = cfg['gold_modulation']

    def adjust(self, weights, date, context):
        w = dict(weights)
        regimes = context.get('signal_results', {})
        rs = regimes.get('regime')
        if rs is None:
            return w
        key = tuple(rs.value) if hasattr(rs.value, '__iter__') else (0, 0)
        # 连续值 → 离散: cn_score>0.5 and os_score>0.5 = dual_bull
        if len(key) == 2 and all(isinstance(v, float) for v in key):
            is_dual = (key[0] > 0.5 and key[1] > 0.5)
        else:
            is_dual = (key == (1, 1))

        fe = context['factor_engine']
        mom3 = fe.get_factor(date, '518880.SH', 'mom_63')
        if pd.isna(mom3):
            return w

        if is_dual and mom3 < self.gm['weakness_threshold']:
            # 双牛黄金弱势: gold→10%, 释放给权益
            release = w.get('cn_gold', 0.10) - self.gm['weakness_release_to']
            if release > 0:
                w['cn_gold'] = self.gm['weakness_release_to']
                eq = w.get('os', 0) + w.get('cn_eq', 0)
                if eq > 0:
                    w['os'] += release * w['os'] / eq
                    w['cn_eq'] += release * w['cn_eq'] / eq

        elif not is_dual and mom3 > self.gm['strength_threshold']:
            # 非双牛黄金强势: gold最低35%
            above = fe.get_factor(date, '518880.SH', 'above_ma200')
            if not pd.isna(above) and above > 0 and w.get('cn_gold', 0) < self.gm['strength_min_weight']:
                deficit = self.gm['strength_min_weight'] - w.get('cn_gold', 0)
                w['cn_gold'] = self.gm['strength_min_weight']
                btake = min(w.get('cn_bond', 0), deficit * self.gm['strength_bond_share'])
                w['cn_bond'] = max(0, w.get('cn_bond', 0) - btake)
                rem = deficit - btake
                if rem > 0:
                    risk = w.get('os', 0) + w.get('cn_eq', 0)
                    if risk > rem:
                        w['os'] -= rem * w['os'] / risk
                        w['cn_eq'] -= rem * w['cn_eq'] / risk
        return w


class ExtremeBullBooster(WeightAdjuster):
    """极端牛市加成: CN广度>80% + OS在MA200上方 → 黄金/债券归零, 100%权益
    
    条件: CN广度(4周平滑) > 80% 且 OS MA200乖离 > 0
    效果: cn_gold=0, cn_bond=0, 释放给 OS/CN 权益
    """

    def __init__(self, cfg: dict):
        super().__init__("extreme_bull", priority=6)  # 黄金调节之后, 动量之前

    def adjust(self, weights, date, context):
        w = dict(weights)
        fe = context['factor_engine']
        breadth, _ = fe.get_breadth(date)

        # 检查条件
        if breadth <= 0.80:
            return w

        dev = fe.get_factor(date, '513100.SH', 'ma200_dev')
        if pd.isna(dev) or dev <= 0:
            return w

        # 极端牛市: 清零黄金和债券
        release = w.get('cn_gold', 0) + w.get('cn_bond', 0)
        if release <= 0:
            return w

        w['cn_gold'] = 0
        w['cn_bond'] = 0
        eq_total = w.get('os', 0) + w.get('cn_eq', 0)
        if eq_total > 0:
            w['os'] += release * w['os'] / eq_total
            w['cn_eq'] += release * w['cn_eq'] / eq_total
        else:
            w['os'] = 0.50
            w['cn_eq'] = 0.50

        return w


class DeepValueBooster(WeightAdjuster):
    """深度价值反转: PE百分位极低时增配CN权益
    
    条件: 沪深300 PE分位 < 20% → 从黄金/债券挪10%给CN权益
          PE分位 < 10% → 挪15%
    逻辑: 低估值时反转信号优先于动量信号
    """

    def __init__(self, cfg: dict):
        super().__init__("deep_value", priority=4)  # 早于黄金调节

    def adjust(self, weights, date, context):
        w = dict(weights)
        de = context['data_engine']

        # 用510300(沪深300)PE分位作为市场估值代理
        pe_pct = de.get_pe_pct(date, '510300.SH')
        if pe_pct is None or pe_pct > 30:
            return w  # 不触发

        if pe_pct < 10:
            shift = 0.15
        elif pe_pct < 20:
            shift = 0.10
        else:
            return w

        # 从黄金和债券各挪一半
        from_gold = min(w.get('cn_gold', 0), shift * 0.5)
        from_bond = min(w.get('cn_bond', 0), shift - from_gold)
        actual = from_gold + from_bond
        if actual <= 0:
            return w

        w['cn_gold'] = max(0, w.get('cn_gold', 0) - from_gold)
        w['cn_bond'] = max(0, w.get('cn_bond', 0) - from_bond)
        w['cn_eq'] = w.get('cn_eq', 0) + actual

        return w
