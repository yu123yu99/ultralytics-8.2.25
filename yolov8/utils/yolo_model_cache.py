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
_LEASE_COUNTS: dict[str, int] = {}
_NAMESPACE_SEPARATOR = "\x1f"


def _base_cache_key(model_path: str | Path) -> str:
    try:
        return str(Path(model_path).expanduser().resolve())
    except Exception:
        return str(model_path)


def _cache_key(model_path: str | Path, namespace: str | None = None) -> str:
    base_key = _base_cache_key(model_path)
    if namespace in (None, ""):
        return base_key
    return f"{str(namespace).strip().casefold()}{_NAMESPACE_SEPARATOR}{base_key}"


def _base_key_from_cache_key(key: str) -> str:
    return key.split(_NAMESPACE_SEPARATOR, maxsplit=1)[-1]


def get_cached_yolo_model(
    model_path: str | Path,
    *,
    namespace: str | None = None,
) -> Any | None:
    with _LOCK:
        key = _cache_key(model_path, namespace)
        model = _MODELS.get(key)
        if model is not None:
            _MODELS.move_to_end(key)
        return model


def acquire_cached_yolo_model(
    model_path: str | Path,
    *,
    namespace: str | None = None,
) -> Any | None:
    """Acquire a lease for an existing cached model.

    A lease prevents one inference engine from evicting or resetting a model
    that is still used by another engine.
    """

    with _LOCK:
        key = _cache_key(model_path, namespace)
        model = _MODELS.get(key)
        if model is None:
            return None
        _MODELS.move_to_end(key)
        _LEASE_COUNTS[key] = _LEASE_COUNTS.get(key, 0) + 1
        return model


def _evict_unleased_models(max_entries: int | None) -> None:
    if max_entries is None:
        return
    limit = max(int(max_entries), 1)
    while len(_MODELS) > limit:
        evict_key = next(
            (key for key in _MODELS if _LEASE_COUNTS.get(key, 0) == 0),
            None,
        )
        if evict_key is None:
            return
        _MODELS.pop(evict_key, None)
        _LEASE_COUNTS.pop(evict_key, None)


def cache_and_acquire_yolo_model(
    model_path: str | Path,
    model: Any,
    *,
    max_entries: int | None = None,
    namespace: str | None = None,
) -> Any:
    """Publish a model if absent and atomically acquire the canonical entry."""

    with _LOCK:
        key = _cache_key(model_path, namespace)
        canonical = _MODELS.get(key)
        if canonical is None:
            canonical = model
            _MODELS[key] = canonical
        _MODELS.move_to_end(key)
        _LEASE_COUNTS[key] = _LEASE_COUNTS.get(key, 0) + 1
        _evict_unleased_models(max_entries)
        return canonical


def release_cached_yolo_model(
    model_path: str | Path,
    model: Any,
    *,
    namespace: str | None = None,
) -> bool:
    """Release one lease and return whether the final cached owner left."""

    with _LOCK:
        key = _cache_key(model_path, namespace)
        if _MODELS.get(key) is not model:
            return False
        lease_count = _LEASE_COUNTS.get(key, 0)
        if lease_count > 1:
            _LEASE_COUNTS[key] = lease_count - 1
            return False
        _LEASE_COUNTS.pop(key, None)
        _MODELS.pop(key, None)
        return True


def get_cached_yolo_model_lease_count(
    model_path: str | Path,
    *,
    namespace: str | None = None,
) -> int:
    with _LOCK:
        return _LEASE_COUNTS.get(_cache_key(model_path, namespace), 0)


def cache_yolo_model(
    model_path: str | Path,
    model: Any,
    *,
    max_entries: int | None = None,
    namespace: str | None = None,
) -> Any:
    with _LOCK:
        key = _cache_key(model_path, namespace)
        existing = _MODELS.get(key)
        if existing is not None and _LEASE_COUNTS.get(key, 0) > 0:
            model = existing
        else:
            _MODELS[key] = model
        _MODELS.move_to_end(key)
        _evict_unleased_models(max_entries)
    return model


def clear_cached_yolo_model(
    model_path: str | Path | None = None,
    *,
    namespace: str | None = None,
) -> None:
    with _LOCK:
        if model_path is None:
            _MODELS.clear()
            _LEASE_COUNTS.clear()
        elif namespace not in (None, ""):
            key = _cache_key(model_path, namespace)
            _MODELS.pop(key, None)
            _LEASE_COUNTS.pop(key, None)
        else:
            base_key = _base_cache_key(model_path)
            matching_keys = [
                key for key in _MODELS if _base_key_from_cache_key(key) == base_key
            ]
            for key in matching_keys:
                _MODELS.pop(key, None)
                _LEASE_COUNTS.pop(key, None)


def get_cached_yolo_model_paths() -> list[str]:
    with _LOCK:
        return [_base_key_from_cache_key(key) for key in _MODELS]


__all__ = [
    "acquire_cached_yolo_model",
    "cache_and_acquire_yolo_model",
    "cache_yolo_model",
    "clear_cached_yolo_model",
    "get_cached_yolo_model",
    "get_cached_yolo_model_lease_count",
    "get_cached_yolo_model_paths",
    "release_cached_yolo_model",
]
