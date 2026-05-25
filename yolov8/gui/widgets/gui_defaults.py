#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared GUI default value accessors."""

from __future__ import annotations

from typing import Any

from yolov8.utils.common.env_config import get_config_manager


def get_gui_default(key: str) -> Any:
    full_key = key if key.startswith("gui.defaults.") else f"gui.defaults.{key}"
    value = get_config_manager().get(full_key, None)
    if value in (None, ""):
        raise KeyError(f"Missing GUI default config: {full_key}")
    return value


def get_gui_float_default(key: str) -> float:
    return float(get_gui_default(key))


def get_gui_int_default(key: str) -> int:
    return int(get_gui_default(key))


def get_gui_bool_default(key: str) -> bool:
    value = get_gui_default(key)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


__all__ = [
    "get_gui_bool_default",
    "get_gui_default",
    "get_gui_float_default",
    "get_gui_int_default",
]
