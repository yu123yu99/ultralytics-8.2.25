#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置模块兼容层
将 common.env_config 中的类重新导出，以支持旧的导入路径
"""

# 从实际位置导入并重新导出
from yolov8.utils.common.env_config import (
    ConfigManager,
    EnvironmentManager,
    get_config_manager,
    get_env_manager,
    load_config,
)

# 创建全局配置实例
config = get_config_manager()

# 便捷函数
def get_config(config_path=None):
    """获取配置管理器实例；传入路径时返回对应配置实例。"""
    return get_config_manager(config_path)

__all__ = [
    "ConfigManager",
    "EnvironmentManager", 
    "get_config_manager",
    "get_env_manager",
    "load_config",
    "config",
    "get_config",
    "get_config_value",
]


def get_config_value(config_obj, key_path: str, default=None):
    """
    从配置对象中按点分隔路径读取值的便捷函数。
    供测试通过 'from yolov8.utils.config import get_config_value' 使用。

    Args:
        config_obj: 配置对象（支持 .get() 方法）
        key_path: 点分隔的键路径，如 'training.epochs'
        default: 未找到时的默认值

    Returns:
        配置值或 default
    """
    if config_obj is None:
        return default
    try:
        if hasattr(config_obj, "get"):
            return config_obj.get(key_path, default)
        # 字典路径遍历
        keys = key_path.split(".")
        val = config_obj
        for k in keys:
            if isinstance(val, dict):
                val = val.get(k)
            else:
                val = getattr(val, k, None)
            if val is None:
                return default
        return val if val is not None else default
    except Exception:
        return default
