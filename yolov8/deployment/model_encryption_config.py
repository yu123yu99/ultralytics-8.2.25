"""Validated runtime settings for encrypted model assets."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any

from yolov8.utils.common.env_config import config as _global_config
from yolov8.utils.system.runtime_defaults import config_get


def _value(config: Any, key: str, default: Any) -> Any:
    value = config_get(config, key)
    if value is None:
        value = config_get(_global_config, key)
    return default if value is None else value


def _positive_int(config: Any, key: str, default: int) -> int:
    value = _value(config, key, default)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a positive integer")
    try:
        parsed = int(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a positive integer") from exc
    try:
        finite = math.isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        finite = False
    if not finite or parsed <= 0 or float(value) != parsed:
        raise ValueError(f"{key} must be a positive integer")
    return parsed


def _directory(config: Any, key: str) -> str:
    value = _value(config, key, "")
    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a path string")
    return value.strip()


@dataclass(frozen=True)
class ModelEncryptionConfig:
    """Resource and passphrase limits for model encryption."""

    minimum_passphrase_bytes: int = 16
    max_model_bytes: int = 2_147_483_648
    temporary_plaintext_directory: str = ""

    def __post_init__(self) -> None:
        if self.minimum_passphrase_bytes < 8:
            raise ValueError("minimum_passphrase_bytes must be at least 8")
        if self.max_model_bytes <= 0:
            raise ValueError("max_model_bytes must be positive")


def load_model_encryption_config(config: Any = None) -> ModelEncryptionConfig:
    """Load strict model-encryption settings from injected/global config."""
    return ModelEncryptionConfig(
        minimum_passphrase_bytes=_positive_int(
            config,
            "model_encryption.minimum_passphrase_bytes",
            ModelEncryptionConfig.minimum_passphrase_bytes,
        ),
        max_model_bytes=_positive_int(
            config,
            "model_encryption.max_model_bytes",
            ModelEncryptionConfig.max_model_bytes,
        ),
        temporary_plaintext_directory=_directory(
            config,
            "model_encryption.temporary_plaintext_directory",
        ),
    )
