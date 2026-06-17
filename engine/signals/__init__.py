"""Signal Layer Public API"""
from .detector import (
    BaseSignal, SignalResult, SignalOrder, SignalChain,
    RegimeDetector, GoldWeaknessSignal,
    VolSentimentSignal, GoldBullMomentumSignal,
    SimpleRegimeDetector, GoldModulationSignal,
    ContinuousRegimeDetector,
)

__all__ = [
    'BaseSignal', 'SignalResult', 'SignalOrder', 'SignalChain',
    'RegimeDetector', 'GoldWeaknessSignal',
    'VolSentimentSignal', 'GoldBullMomentumSignal',
    'SimpleRegimeDetector', 'GoldModulationSignal',
    'ContinuousRegimeDetector',
]
