#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared runtime defaults for industrial protocol integrations."""

from __future__ import annotations

import logging
from typing import Any


logger = logging.getLogger(__name__)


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
    except Exception as exc:
        logger.debug("Nested config lookup failed for %s: %s", key, exc)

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
        "username": str(cfg_get(cfg, "mqtt.username", "") or ""),
        "password": str(cfg_get(cfg, "mqtt.password", "") or ""),
        "use_tls": bool_or_default(cfg_get(cfg, "mqtt.use_tls", False), False),
        "keepalive": int_or_default(cfg_get(cfg, "mqtt.keepalive", 60), 60),
        "clean_session": bool_or_default(
            cfg_get(cfg, "mqtt.clean_session", True),
            True,
        ),
        "tls_ca_file": str(cfg_get(cfg, "mqtt.tls_ca_file", "") or ""),
        "tls_cert_file": str(cfg_get(cfg, "mqtt.tls_cert_file", "") or ""),
        "tls_key_file": str(cfg_get(cfg, "mqtt.tls_key_file", "") or ""),
        "tls_insecure": bool_or_default(
            cfg_get(cfg, "mqtt.tls_insecure", False),
            False,
        ),
        "will_topic": str(cfg_get(cfg, "mqtt.will_topic", "") or ""),
        "will_payload": cfg_get(cfg, "mqtt.will_payload", ""),
        "will_qos": int_or_default(cfg_get(cfg, "mqtt.will_qos", 0), 0),
        "will_retain": bool_or_default(
            cfg_get(cfg, "mqtt.will_retain", False),
            False,
        ),
    }


def web_mirror_defaults(cfg: Any = None) -> dict:
    cfg = load_runtime_config(cfg)
    return {
        "host": str(
            cfg_get(cfg, "web_mirror.host", cfg_get(cfg, "api.host", "127.0.0.1"))
        ),
        "port": int_or_default(cfg_get(cfg, "web_mirror.port", 5000), 5000),
        "jpeg_quality": int_or_default(cfg_get(cfg, "web_mirror.jpeg_quality", 80), 80),
        "max_fps": float_or_default(cfg_get(cfg, "web_mirror.max_fps", 15.0), 15.0),
        "max_clients": int_or_default(cfg_get(cfg, "web_mirror.max_clients", 8), 8),
        "max_frame_bytes": int_or_default(
            cfg_get(cfg, "web_mirror.max_frame_bytes", 8388608),
            8388608,
        ),
        "control_message_max_bytes": int_or_default(
            cfg_get(cfg, "web_mirror.control_message_max_bytes", 4096),
            4096,
        ),
        "startup_timeout_sec": float_or_default(
            cfg_get(cfg, "web_mirror.startup_timeout_sec", 5.0),
            5.0,
        ),
        "shutdown_timeout_sec": float_or_default(
            cfg_get(cfg, "web_mirror.shutdown_timeout_sec", 3.0),
            3.0,
        ),
        "broadcast_timeout_sec": float_or_default(
            cfg_get(cfg, "web_mirror.broadcast_timeout_sec", 1.0),
            1.0,
        ),
        "websocket_heartbeat_sec": float_or_default(
            cfg_get(cfg, "web_mirror.websocket_heartbeat_sec", 20.0),
            20.0,
        ),
        "reconnect_delay_ms": int_or_default(
            cfg_get(cfg, "web_mirror.reconnect_delay_ms", 1500),
            1500,
        ),
        "health_poll_interval_ms": int_or_default(
            cfg_get(cfg, "web_mirror.health_poll_interval_ms", 5000),
            5000,
        ),
        "allowed_control_actions": cfg_get(
            cfg,
            "web_mirror.allowed_control_actions",
            ["pause", "resume", "snapshot"],
        ),
        "auth_token_env": str(
            cfg_get(cfg, "web_mirror.auth_token_env", "YOLOV8_WEB_MIRROR_TOKEN")
            or "YOLOV8_WEB_MIRROR_TOKEN"
        ),
        "require_token_for_remote": bool_or_default(
            cfg_get(cfg, "web_mirror.require_token_for_remote", True),
            True,
        ),
        "access_log": bool_or_default(
            cfg_get(cfg, "web_mirror.access_log", False),
            False,
        ),
    }


def twin_streamer_defaults(cfg: Any = None) -> dict:
    cfg = load_runtime_config(cfg)
    return {
        "host": str(cfg_get(cfg, "twin_streamer.host", "") or ""),
        "port": int_or_default(cfg_get(cfg, "twin_streamer.port", 0), 0),
        "max_fps": float_or_default(cfg_get(cfg, "twin_streamer.max_fps", 0.0), 0.0),
        "max_clients": int_or_default(cfg_get(cfg, "twin_streamer.max_clients", 0), 0),
        "compress": bool_or_default(cfg_get(cfg, "twin_streamer.compress", False), False),
        "shutdown_timeout_sec": float_or_default(
            cfg_get(cfg, "twin_streamer.shutdown_timeout_sec", 0.0), 0.0
        ),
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
