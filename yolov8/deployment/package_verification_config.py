"""Validated settings for deployment package verification."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from yolov8.utils.common.env_config import config as _global_config
from yolov8.utils.system.runtime_defaults import config_get


def _configured_value(config: Any, key: str) -> Any:
    value = config_get(config, key)
    if value is None:
        value = config_get(_global_config, key)
    return value


def _positive_float(config: Any, key: str, default: float) -> float:
    value = _configured_value(config, key)
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a positive finite number")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a positive finite number") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"{key} must be a positive finite number")
    return parsed


def _positive_int(config: Any, key: str, default: int) -> int:
    value = _configured_value(config, key)
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a positive integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a positive integer") from exc
    if parsed <= 0 or isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{key} must be a positive integer")
    return parsed


@dataclass(frozen=True, slots=True)
class PackageVerificationConfig:
    process_timeout_sec: float = 180.0
    terminate_timeout_sec: float = 1.0
    max_archive_entries: int = 10_000
    max_archive_uncompressed_bytes: int = 1_073_741_824


def resolve_package_verification_config(config: Any) -> PackageVerificationConfig:
    defaults = PackageVerificationConfig()
    return PackageVerificationConfig(
        process_timeout_sec=_positive_float(
            config,
            "deployment.verify_process_timeout_sec",
            defaults.process_timeout_sec,
        ),
        terminate_timeout_sec=_positive_float(
            config,
            "deployment.verify_terminate_timeout_sec",
            defaults.terminate_timeout_sec,
        ),
        max_archive_entries=_positive_int(
            config,
            "deployment.verification.max_archive_entries",
            defaults.max_archive_entries,
        ),
        max_archive_uncompressed_bytes=_positive_int(
            config,
            "deployment.verification.max_archive_uncompressed_bytes",
            defaults.max_archive_uncompressed_bytes,
        ),
    )


__all__ = [
    "PackageVerificationConfig",
    "resolve_package_verification_config",
]
