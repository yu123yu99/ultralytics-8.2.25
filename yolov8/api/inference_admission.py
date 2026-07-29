#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared inference queue admission for HTTP and WebSocket endpoints."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, Mapping

from yolov8.utils.common.env_config import config as _global_cfg


_MISSING = object()


class InferenceQueueFullError(RuntimeError):
    """Raised when the configured inference queue has no free slot."""


def _config_get(config: Any, key: str, default: Any = _MISSING) -> Any:
    if config is None:
        return default
    getter = getattr(config, "get", None)
    if not callable(getter):
        return default
    try:
        value = getter(key, default=default)
    except TypeError:
        value = getter(key, default)
    if value is not default:
        return value

    current = config
    for part in key.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return default
        current = current[part]
    return current


def resolve_max_queue_requests(config: Any) -> int:
    """Return the configured non-negative inference queue limit."""
    value = _config_get(config, "api.max_queue_requests")
    if value is _MISSING:
        value = _config_get(_global_cfg, "api.max_queue_requests")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("api.max_queue_requests must be a non-negative integer")
    return value


@contextmanager
def inference_queue_slot(runtime: Any, config: Any) -> Iterator[None]:
    """Reserve one queue slot and release exactly the slot reserved here."""
    max_queue = resolve_max_queue_requests(config)
    if runtime is None or max_queue == 0:
        yield
        return
    if not runtime.try_increment_detect_queue(max_queue):
        raise InferenceQueueFullError("inference queue is full")
    try:
        yield
    finally:
        runtime.decrement_detect_queue()


__all__ = [
    "InferenceQueueFullError",
    "inference_queue_slot",
    "resolve_max_queue_requests",
]
