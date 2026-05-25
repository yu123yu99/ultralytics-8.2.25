#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
glo 适配器

目标：
- 统一全局变量容器 `glo` 的获取方式，避免在多个大文件里重复定义 SimpleGlo
- 兼容两种实现：
  1) `yolov8.gui.yoloshow.utils.glo` 模块（函数式：get_value/set_value/_init）
  2) 旧的 SimpleGlo 对象式实现（方法：get_value/set_value/_init）
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class _GloProto(Protocol):
    def _init(self) -> None: ...
    def set_value(self, key: str, value: Any) -> None: ...
    def get_value(self, key: str) -> Any: ...


class _FallbackGlo:
    _dict: dict[str, Any] = {}

    @staticmethod
    def _init() -> None:
        _FallbackGlo._dict = {}

    @staticmethod
    def set_value(key: str, value: Any) -> None:
        _FallbackGlo._dict[key] = value

    @staticmethod
    def get_value(key: str) -> Any:
        return _FallbackGlo._dict.get(key)


def get_glo() -> _GloProto:
    """
    返回一个具备 _init/set_value/get_value 的对象（可能是模块也可能是对象）。
    """
    try:
        # 模块式实现：import 后即拥有函数属性
        from yolov8.gui.yoloshow.utils import glo as _glo  # type: ignore
    except Exception:
        _glo = _FallbackGlo()

    # 统一确保已初始化（某些场景下 _global_dict 可能还没创建）
    try:
        _glo._init()  # type: ignore[attr-defined]
    except Exception:
        # 若没有 _init 或初始化失败，做一次最低限度的兼容包装
        _glo = SimpleNamespace(
            _init=lambda: None,
            set_value=getattr(_glo, "set_value", lambda *_a, **_k: None),
            get_value=getattr(_glo, "get_value", lambda *_a, **_k: None),
        )

    return _glo  # type: ignore[return-value]
