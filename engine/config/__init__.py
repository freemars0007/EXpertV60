"""配置加载器 — 策略配置的单源入口"""
import yaml
from pathlib import Path

_CONFIG_CACHE = {}
_CONFIG_DIR = Path(__file__).parent


def load_config(strategy_name="strategy_config", allow_override: bool = False):
    """加载YAML配置文件，带缓存
    
    Args:
        strategy_name: 配置文件名 (不含.yaml)
        allow_override: 是否允许覆盖 canonical 配置 (测试/研究用途)
    """
    cache_key = (strategy_name, allow_override)
    if cache_key in _CONFIG_CACHE:
        return _CONFIG_CACHE[cache_key]

    config_path = _CONFIG_DIR / f"{strategy_name}.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    # 如果是 canonical 配置, 检查冻结标记
    is_canonical = cfg.get('_canonical', False) or 'canonical' in strategy_name.lower()
    if is_canonical and not allow_override:
        cfg['_frozen'] = True  # 标记为冻结

    _CONFIG_CACHE[cache_key] = cfg
    return cfg


def load_canonical(allow_override: bool = False):
    """加载固化(canonical)配置"""
    return load_config("strategy_config_canonical", allow_override=allow_override)


def reload_config(strategy_name="strategy_config"):
    """强制重载配置（供测试/热更新）"""
    global _CONFIG_CACHE
    _CONFIG_CACHE = {}
    return load_config(strategy_name)


def validate_no_overfit(config: dict) -> dict:
    """验证配置未经过度优化
    
    Returns: {valid: bool, warnings: [str]}
    """
    warnings = []
    param_count = _count_leaves(config)
    if param_count > 100:
        warnings.append(f"参数数量 {param_count} > 100, 存在过拟合风险")
    
    # 检查是否有极端的防御性参数
    dd = config.get('adjustments', {}).get('dd_cb', {})
    if dd.get('extreme_threshold', -0.20) < -0.25:
        warnings.append("回撤断路器阈值过低 (< -25%), 可能对历史过拟合")
    
    return {'valid': len(warnings) == 0, 'warnings': warnings, 'param_count': param_count}


def _count_leaves(d, depth=0):
    """递归计数叶子节点"""
    if not isinstance(d, dict):
        return 1
    return sum(_count_leaves(v, depth + 1) for v in d.values())

