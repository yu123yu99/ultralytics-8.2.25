#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared runtime defaults for industrial protocol integrations."""

from __future__ import annotations

from typing import Any


def load_runtime_config(cfg: Any = None) -> Any:
    """Return the supplied config object or the project-wide config manager."""
    if cfg is not None:
        return cfg
    try:
        from yolov8.utils.config import get_config

        return get_config()
    except Exception:
        return None


def cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    # 优先尝试点号分隔路径解析以防传入的是普通嵌套 dict
    try:
        parts = key.split(".")
        val = cfg
        for p in parts:
            if isinstance(val, dict):
                val = val.get(p)
            elif hasattr(val, "get"):
                val = val.get(p)
            else:
                val = None
                break
        if val is not None:
            return val
    except Exception:
        pass

    getter = getattr(cfg, "get", None)
    if not callable(getter):
        return default
    try:
        return getter(key, default)
    except TypeError:
        try:
            value = getter(key)
        except Exception:
            return default
        return default if value is None else value
    except Exception:
        return default


def int_or_default(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def float_or_default(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def bool_or_default(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    return bool(default) if value is None else bool(value)


def modbus_defaults(cfg: Any = None) -> dict:
    cfg = load_runtime_config(cfg)
    return {
        "host": str(cfg_get(cfg, "gui.protocol_hub.modbus_host", "") or ""),
        "port": int_or_default(cfg_get(cfg, "gui.protocol_hub.modbus_port", 0), 0),
        "unit_id": int_or_default(cfg_get(cfg, "gui.protocol_hub.modbus_unit_id", 1), 1),
        "timeout_sec": float_or_default(cfg_get(cfg, "gui.protocol_hub.modbus_timeout_sec", 3.0), 3.0),
    }


def mqtt_defaults(cfg: Any = None) -> dict:
    cfg = load_runtime_config(cfg)
    return {
        "broker": str(cfg_get(cfg, "gui.protocol_hub.mqtt_host", "") or ""),
        "port": int_or_default(cfg_get(cfg, "gui.protocol_hub.mqtt_port", 0), 0),
        "topic": str(cfg_get(cfg, "gui.protocol_hub.mqtt_publish_topic", "") or ""),
        "client_id": str(cfg_get(cfg, "gui.protocol_hub.mqtt_client_id", "") or ""),
        "qos": int_or_default(cfg_get(cfg, "gui.protocol_hub.mqtt_qos", 0), 0),
    }


def web_mirror_defaults(cfg: Any = None) -> dict:
    cfg = load_runtime_config(cfg)
    return {
        "host": str(cfg_get(cfg, "web_mirror.host", cfg_get(cfg, "api.host", "")) or ""),
        "port": int_or_default(cfg_get(cfg, "web_mirror.port", 0), 0),
    }


def twin_streamer_defaults(cfg: Any = None) -> dict:
    cfg = load_runtime_config(cfg)
    return {
        "host": str(cfg_get(cfg, "twin_streamer.host", "") or ""),
        "port": int_or_default(cfg_get(cfg, "twin_streamer.port", 0), 0),
        "max_fps": float_or_default(cfg_get(cfg, "twin_streamer.max_fps", 0.0), 0.0),
        "max_clients": int_or_default(cfg_get(cfg, "twin_streamer.max_clients", 0), 0),
        "compress": bool_or_default(cfg_get(cfg, "twin_streamer.compress", False), False),
    }


__all__ = [
    "bool_or_default",
    "cfg_get",
    "float_or_default",
    "int_or_default",
    "load_runtime_config",
    "modbus_defaults",
    "mqtt_defaults",
    "twin_streamer_defaults",
    "web_mirror_defaults",
]
