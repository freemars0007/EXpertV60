"""信号层 — 体制检测 + 子策略信号

所有信号遵循: 只用当前日期及之前数据, 输出标准化信号字典
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import pandas as pd
import numpy as np


class SignalOrder(Enum):
    """信号优先级"""
    HIGH = 0    # 体制信号(最高)
    MID = 1     # 子策略信号
    LOW = 2     # 微调信号


@dataclass
class SignalResult:
    """统一信号输出"""
    name: str
    value: float         # 信号值 (0-1 或连续值)
    reason: str = ""     # 触发原因
    triggered: bool = False
    order: SignalOrder = SignalOrder.MID


class BaseSignal(ABC):
    """信号基类 — 所有信号探测器实现此接口"""
    
    def __init__(self, name: str, order: SignalOrder = SignalOrder.MID):
        self.name = name
        self.order = order

    @abstractmethod
    def evaluate(self, date: pd.Timestamp, context: dict) -> SignalResult:
        """评估信号
        
        Args:
            date: 评估日期
            context: 上下文字典, 包含 data, factors, state_history 等
        Returns:
            SignalResult: 标准化信号输出
        """
        ...


class RegimeDetector(BaseSignal):
    """8状态体制检测器
    
    三信号: CN广度, OS牛, Gold牛 → 8种状态
    含V型反转检测
    """

    def __init__(self, cfg: dict):
        super().__init__("regime", SignalOrder.HIGH)
        self.cfg = cfg['signals']
        self.regime_matrix = cfg['regime_matrix']

    def evaluate(self, date: pd.Timestamp, context: dict) -> SignalResult:
        """检测当前体制状态
        
        Returns: SignalResult with:
            value: 三信号元组 (cn_sig, os_sig, g_sig)
            reason: 状态描述
        """
        fe = context['factor_engine']
        breadth, breadth_ok = fe.get_breadth(date)

        # CN信号
        cn_bull = breadth > self.cfg['cn_breadth_bull']
        cn_sig = 1 if cn_bull else 0

        # V型反转: 广度30-50%且2月内从<15%跳升>15%
        if cn_sig == 0 and breadth > self.cfg['v_reversal']['breadth_low']:
            vrcfg = self.cfg['v_reversal']
            history = context.get('state_history', [])
            past_breadths = [
                (h['date'], h.get('cn_breadth', 0))
                for h in history[-vrcfg['lookback_weeks']:]
                if 'cn_breadth' in h
            ]
            if past_breadths:
                min_b = min(b for _, b in past_breadths)
                if min_b < 0.15 and breadth - min_b > vrcfg['jump_threshold']:
                    cn_sig = 1

        # OS信号
        os_bull, _ = self._check_ma200(date, context, self.cfg['os_ref'])
        os_sig = 1 if os_bull else 0

        # Gold信号
        gold_bull = self._check_ma200(date, context, self.cfg['gold_ref'])
        g_sig = 1 if gold_bull else 0

        key = (cn_sig, os_sig, g_sig)
        desc = f"CN={'牛' if cn_sig else '熊'} OS={'牛' if os_sig else '熊'} Gold={'牛' if g_sig else '熊'}"

        return SignalResult(
            name=self.name,
            value=key,  # (cn, os, g) 元组
            reason=desc,
            triggered=True,
            order=self.order,
        )

    def _check_ma200(self, date: pd.Timestamp, context: dict, ref_code: str) -> tuple[bool, float]:
        """检查标的在MA200之上"""
        fe = context['factor_engine']
        dev = fe.get_factor(date, ref_code, 'ma200_dev')
        if pd.isna(dev):
            return True, 0.0
        return dev > 0, float(dev)


class GoldWeaknessSignal(BaseSignal):
    """P1: 黄金弱势检测
    
    触发条件: 黄金3月动量 < -3%
    效果: 双牛时黄金减至10%, 释放仓位分配给权益
    """

    def __init__(self, cfg: dict):
        super().__init__("gold_weakness", SignalOrder.MID)
        self.ref = cfg['signals']['gold_ref']
        self.gw_cfg = cfg['gold_weakness']

    def evaluate(self, date: pd.Timestamp, context: dict) -> SignalResult:
        fe = context['factor_engine']
        mom3 = fe.get_factor(date, self.ref, 'mom_63')
        
        if pd.isna(mom3):
            return SignalResult(self.name, 0, "数据不足", False)

        triggered = mom3 < self.gw_cfg['mom_threshold']
        return SignalResult(
            name=self.name,
            value=mom3,
            reason=f"黄金3月动量={mom3:+.2%}" + (" → 弱势" if triggered else ""),
            triggered=triggered,
        )


class VolSentimentSignal(BaseSignal):
    """P2: 波动率情绪
    
    CN波动率分位 < 30% → 低波动 → 牛市信心增强 → 从债券挪3%给CN权益
    仅在CN牛市状态下激活
    """

    def __init__(self, cfg: dict):
        super().__init__("vol_sentiment", SignalOrder.LOW)
        self.cfg = cfg['vol_sentiment']

    def evaluate(self, date: pd.Timestamp, context: dict) -> SignalResult:
        fe = context['factor_engine']
        vp = fe.get_vol_pct(date)

        if pd.isna(vp):
            return SignalResult(self.name, 50.0, "无法计算", False)

        triggered = vp < self.cfg['low_vol_threshold']
        return SignalResult(
            name=self.name,
            value=vp,
            reason=f"CN波动率分位={vp:.1f}%" + (" → 低波动情绪" if triggered else ""),
            triggered=triggered,
        )


class GoldBullMomentumSignal(BaseSignal):
    """黄金牛市增强
    
    黄金在MA200之上 且 3月动量 > 5% → 黄金最低仓位35%
    仅在非双牛时触发 (避免双牛时黄金拖累权益)
    """

    def __init__(self, cfg: dict):
        super().__init__("gold_boost", SignalOrder.MID)
        self.gb_cfg = cfg['gold_boost']
        self.gold_ref = cfg['signals']['gold_ref']

    def evaluate(self, date: pd.Timestamp, context: dict) -> SignalResult:
        fe = context['factor_engine']
        mom3 = fe.get_factor(date, self.gold_ref, 'mom_63')
        above_ma200 = fe.get_factor(date, self.gold_ref, 'above_ma200')

        if pd.isna(mom3) or pd.isna(above_ma200):
            return SignalResult(self.name, 0, "数据不足", False)

        triggered = (above_ma200 > 0) and (mom3 > self.gb_cfg['mom_threshold'])
        return SignalResult(
            name=self.name,
            value=mom3,
            reason=f"黄金牛市动量={mom3:+.2%}" + (" → 增强至35%" if triggered else ""),
            triggered=triggered,
        )


class SignalChain:
    """信号链: 按优先级执行多个信号, 输出信号字典"""

    def __init__(self, signals: list[BaseSignal]):
        sorted_signals = sorted(signals, key=lambda s: s.order.value)
        self._signals = sorted_signals

    def evaluate_all(self, date: pd.Timestamp, context: dict) -> dict[str, SignalResult]:
        """执行所有信号, 返回 {name: SignalResult}"""
        results = {}
        for signal in self._signals:
            results[signal.name] = signal.evaluate(date, context)
        return results

    def get_regime(self, date: pd.Timestamp, context: dict):
        """快捷获取体制状态"""
        results = self.evaluate_all(date, context)
        regime = results.get('regime')
        if regime is None:
            return (0, 0)
        return tuple(regime.value) if hasattr(regime.value, '__iter__') else (0, 0)


# ============================================================
# v10 Simplified: 4-state regime + consolidated gold modulator
# ============================================================

class SimpleRegimeDetector(BaseSignal):
    """4状态体制检测器 (CN广度 × OS MA200, 无Gold维度)"""

    def __init__(self, cfg: dict):
        super().__init__("regime", SignalOrder.HIGH)
        self.cfg = cfg['signals']

    def evaluate(self, date: pd.Timestamp, context: dict) -> SignalResult:
        fe = context['factor_engine']
        breadth, _ = fe.get_breadth(date)

        # 4周广度平滑 (减少噪音)
        history = context.get('state_history', [])
        past_b = [h.get('cn_breadth', 0) for h in history[-4:] if 'cn_breadth' in h]
        if past_b:
            smooth_b = sum(past_b + [breadth]) / (len(past_b) + 1)
        else:
            smooth_b = breadth

        cn_sig = 1 if smooth_b > self.cfg['cn_breadth_bull'] else 0
        if cn_sig == 0 and smooth_b > self.cfg['v_reversal']['breadth_low']:
            vrcfg = self.cfg['v_reversal']
            past = [h.get('cn_breadth', 0) for h in history[-vrcfg['lookback_weeks']:] if 'cn_breadth' in h]
            if past and min(past) < 0.15 and smooth_b - min(past) > vrcfg['jump_threshold']:
                cn_sig = 1

        dev = fe.get_factor(date, self.cfg['os_ref'], 'ma200_dev')
        os_sig = 1 if (not pd.isna(dev) and dev > 0) else 1 if pd.isna(dev) else 0

        key = (cn_sig, os_sig)
        names = {(1, 1): 'dual_bull', (1, 0): 'cn_lead', (0, 1): 'os_lead'}
        name = names.get(key, 'defense')
        return SignalResult(self.name, key, f"{name} CN={'牛' if cn_sig else '熊'} OS={'牛' if os_sig else '熊'}", True, self.order)


class GoldModulationSignal(BaseSignal):
    """统一黄金调节器 — 合并 P1(弱势) + P3(增强), 去除 P2(波动率情绪)"""

    def __init__(self, cfg: dict):
        super().__init__("gold_modulation", SignalOrder.MID)
        self.gm = cfg['gold_modulation']
        self.ref = cfg['signals']['gold_ref']

    def evaluate(self, date: pd.Timestamp, context: dict) -> SignalResult:
        fe = context['factor_engine']
        mom3 = fe.get_factor(date, self.ref, 'mom_63')
        if pd.isna(mom3):
            return SignalResult(self.name, 0, "nodata", False)

        regimes = context.get('signal_results', {})
        rs = regimes.get('regime')
        regime = tuple(rs.value) if rs and hasattr(rs.value, '__iter__') else (0, 0)
        is_dual = (regime == (1, 1))

        if is_dual and mom3 < self.gm['weakness_threshold']:
            return SignalResult(self.name, mom3, f"双牛金弱 mom3={mom3:+.2%}", True)
        elif not is_dual and mom3 > self.gm['strength_threshold']:
            above = fe.get_factor(date, self.ref, 'above_ma200')
            if not pd.isna(above) and above > 0:
                return SignalResult(self.name, mom3, f"非双牛金强 mom3={mom3:+.2%}", True)
        return SignalResult(self.name, mom3, f"neutral {mom3:+.2%}", False)


# ============================================================
# L3: 连续体制评分 (Continuous Regime)
# ============================================================

class ContinuousRegimeDetector(BaseSignal):
    """连续体制检测器 — sigmoid平滑替代二元阈值
    
    CN分数 = sigmoid((breadth - 0.50) × steepness)
    OS分数 = sigmoid(ma200_dev × steepness)
    
    输出: (cn_score, os_score) 均为 0~1 连续值
    """

    def __init__(self, cfg: dict):
        super().__init__("regime", SignalOrder.HIGH)
        self.scfg = cfg['signals']
        self.cn_steep = self.scfg.get('cn_sigmoid_steep', 15)   # 更陡, 接近离散
        self.os_steep = self.scfg.get('os_sigmoid_steep', 30)   # 更陡

    def evaluate(self, date: pd.Timestamp, context: dict) -> SignalResult:
        import numpy as np
        fe = context['factor_engine']
        breadth, _ = fe.get_breadth(date)

        # CN连续得分 (广度+4周平滑)
        history = context.get('state_history', [])
        past_b = [h.get('cn_breadth', 0) for h in history[-4:] if 'cn_breadth' in h]
        smooth_b = (sum(past_b) + breadth) / (len(past_b) + 1) if past_b else breadth
        cn_score = 1.0 / (1.0 + np.exp(-self.cn_steep * (smooth_b - self.scfg['cn_breadth_bull'])))

        # OS连续得分 (MA200乖离)
        dev = fe.get_factor(date, self.scfg['os_ref'], 'ma200_dev')
        if pd.isna(dev):
            os_score = 0.5
        else:
            os_score = 1.0 / (1.0 + np.exp(-self.os_steep * dev))

        return SignalResult(self.name, (round(cn_score, 4), round(os_score, 4)),
                          f"CN={cn_score:.2f} OS={os_score:.2f}", True, self.order)
