#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Process-local cache for loaded Ultralytics YOLO model objects."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

_LOCK = threading.RLock()
_MODELS: dict[str, Any] = {}


def _cache_key(model_path: str | Path) -> str:
    try:
        return str(Path(model_path).expanduser().resolve())
    except Exception:
        return str(model_path)


def get_cached_yolo_model(model_path: str | Path) -> Any | None:
    with _LOCK:
        return _MODELS.get(_cache_key(model_path))


def cache_yolo_model(model_path: str | Path, model: Any) -> Any:
    with _LOCK:
        _MODELS[_cache_key(model_path)] = model
    return model


def clear_cached_yolo_model(model_path: str | Path | None = None) -> None:
    with _LOCK:
        if model_path is None:
            _MODELS.clear()
        else:
            _MODELS.pop(_cache_key(model_path), None)
