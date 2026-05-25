#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Simple global state container kept for legacy compatibility."""

from __future__ import annotations

from typing import Any

_GLOBAL_STATE: dict[str, Any] = {}


def _init() -> None:
    _GLOBAL_STATE.clear()


def set_value(key: str, value: Any) -> None:
    _GLOBAL_STATE[key] = value


def get_value(key: str) -> Any:
    return _GLOBAL_STATE.get(key)


__all__ = ["_init", "get_value", "set_value"]
