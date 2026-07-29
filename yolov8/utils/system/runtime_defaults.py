from __future__ import annotations

import logging
from typing import Any
from urllib.parse import urlparse

from yolov8.utils.system.config_schema import WatchdogConfig


_MISSING = object()
logger = logging.getLogger(__name__)


def config_get(config: Any, key: str, default: Any = None) -> Any:
    if config is None:
        return default

    if hasattr(config, "get"):
        try:
            value = config.get(key, _MISSING)
            if value is not _MISSING and value is not None:
                return value
        except TypeError:
            try:
                value = config.get(key)
                if value is not None:
                    return value
            except Exception:
                logger.debug("Unable to read runtime setting %s", key, exc_info=True)
        except Exception:
            logger.debug("Unable to read runtime setting %s", key, exc_info=True)

    if isinstance(config, dict):
        if key in config and config[key] is not None:
            return config[key]
        current: Any = config
    else:
        current = config

    for part in key.split("."):
        if isinstance(current, dict):
            if part not in current:
                return default
            current = current[part]
        else:
            current = getattr(current, part, _MISSING)
            if current is _MISSING:
                return default
        if current is None:
            return default
    return current


def _non_empty_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _float_value(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _int_value(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def resolve_watchdog_health_url(config: Any) -> str:
    defaults = WatchdogConfig()
    configured = _non_empty_text(config_get(config, "watchdog.health_url"))
    if configured:
        return configured

    fallback = urlparse(defaults.health_url)
    default_host = fallback.hostname or "127.0.0.1"
    default_port = fallback.port or 8000

    host = _non_empty_text(config_get(config, "api.host")) or default_host
    port = _int_value(config_get(config, "api.port"), default_port)
    if host in {"0.0.0.0", "::"}:  # noqa: S104 - convert bind wildcard to loopback
        host = default_host
    return f"http://{host}:{port}/health"


def resolve_watchdog_timeout_sec(config: Any) -> float:
    defaults = WatchdogConfig()
    return _float_value(config_get(config, "watchdog.timeout_sec"), defaults.timeout_sec)


def resolve_camera_reset_defaults(config: Any) -> tuple[float, float]:
    pitch = _float_value(
        config_get(
            config,
            "vision.camera.reset_pitch_degrees",
            config_get(config, "vision.camera.pitch_degrees", 10.0),
        ),
        10.0,
    )
    height = _float_value(
        config_get(
            config,
            "vision.camera.reset_height_m",
            config_get(config, "vision.camera.height_m", 1.0),
        ),
        1.0,
    )
    return pitch, height
