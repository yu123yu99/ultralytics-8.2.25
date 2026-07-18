#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Process-local cache for loaded Ultralytics YOLO model objects."""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

_LOCK = threading.RLock()
_MODELS: OrderedDict[str, Any] = OrderedDict()


def _cache_key(model_path: str | Path) -> str:
    try:
        return str(Path(model_path).expanduser().resolve())
    except Exception:
        return str(model_path)


def get_cached_yolo_model(model_path: str | Path) -> Any | None:
    with _LOCK:
        key = _cache_key(model_path)
        model = _MODELS.get(key)
        if model is not None:
            _MODELS.move_to_end(key)
        return model


def cache_yolo_model(
    model_path: str | Path,
    model: Any,
    *,
    max_entries: int | None = None,
) -> Any:
    with _LOCK:
        key = _cache_key(model_path)
        _MODELS[key] = model
        _MODELS.move_to_end(key)
        if max_entries is not None:
            limit = max(int(max_entries), 1)
            while len(_MODELS) > limit:
                _MODELS.popitem(last=False)
    return model


def clear_cached_yolo_model(model_path: str | Path | None = None) -> None:
    with _LOCK:
        if model_path is None:
            _MODELS.clear()
        else:
            _MODELS.pop(_cache_key(model_path), None)


def get_cached_yolo_model_paths() -> list[str]:
    with _LOCK:
        return list(_MODELS.keys())


__all__ = [
    "cache_yolo_model",
    "clear_cached_yolo_model",
    "get_cached_yolo_model",
    "get_cached_yolo_model_paths",
]
