#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility adapter for the legacy global ``glo`` state container."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, ClassVar, Protocol, runtime_checkable


@runtime_checkable
class _GloProto(Protocol):
    def _init(self) -> None: ...
    def set_value(self, key: str, value: Any) -> None: ...
    def get_value(self, key: str) -> Any: ...


class _FallbackGlo:
    _dict: ClassVar[dict[str, Any]] = {}

    @staticmethod
    def _init() -> None:
        _FallbackGlo._dict = {}

    @staticmethod
    def set_value(key: str, value: Any) -> None:
        _FallbackGlo._dict[key] = value

    @staticmethod
    def get_value(key: str) -> Any:
        return _FallbackGlo._dict.get(key)


_GLO_INSTANCE: _GloProto | None = None
_GLO_INITIALIZED = False


def _resolve_glo() -> _GloProto:
    try:
        from yolov8.gui.yoloshow.utils import glo as _glo  # type: ignore
        return _glo  # type: ignore[return-value]
    except Exception:
        return _FallbackGlo()


def get_glo(*, reset: bool = False) -> _GloProto:
    """Return the shared global-state container, initializing it only once."""
    global _GLO_INITIALIZED, _GLO_INSTANCE

    if _GLO_INSTANCE is None:
        _GLO_INSTANCE = _resolve_glo()

    _glo = _GLO_INSTANCE
    if reset:
        _GLO_INITIALIZED = False
    if _GLO_INITIALIZED:
        return _glo

    try:
        _glo._init()  # type: ignore[attr-defined]
    except Exception:
        _glo = SimpleNamespace(
            _init=lambda: None,
            set_value=getattr(_glo, "set_value", lambda *_a, **_k: None),
            get_value=getattr(_glo, "get_value", lambda *_a, **_k: None),
        )
        _GLO_INSTANCE = _glo  # type: ignore[assignment]

    _GLO_INITIALIZED = True
    return _glo  # type: ignore[return-value]
