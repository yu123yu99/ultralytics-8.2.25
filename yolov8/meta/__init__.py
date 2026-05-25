#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
元编程工具箱 (Meta Engineering Toolkit)
职责：
1. 统一全栈装饰器入口 (singleton, lru_cache, type_safe)。
2. 提供动态路由辅助函数，减少委派代码冗余。
"""

import functools
import threading
from typing import Any, Callable, Dict, Type

def singleton(cls: Type) -> Type:
    """线程安全的单例装饰器"""
    _instances: Dict[Type, Any] = {}
    _lock = threading.Lock()

    @functools.wraps(cls)
    def get_instance(*args, **kwargs):
        if cls not in _instances:
            with _lock:
                if cls not in _instances:
                    _instances[cls] = cls(*args, **kwargs)
        return _instances[cls]
    return get_instance

def delegate_to(attribute_name: str, methods: list):
    """
    类装饰器：将方法委派给内部属性
    (用于简化庞大的 facade 类)
    """
    def decorator(cls):
        for method_name in methods:
            def create_delegated_method(m_name=method_name):
                def delegated_method(self, *args, **kwargs):
                    attr = getattr(self, attribute_name)
                    return getattr(attr, m_name)(*args, **kwargs)
                return delegated_method
            setattr(cls, method_name, create_delegated_method())
        return cls
    return decorator

# 统一缓存与延迟加载逻辑
def lazy_property(func: Callable) -> property:
    """延迟加载属性"""
    attr_name = '_lazy_' + func.__name__
    @property
    @functools.wraps(func)
    def wrapper(self):
        if not hasattr(self, attr_name):
            setattr(self, attr_name, func(self))
        return getattr(self, attr_name)
    return wrapper
