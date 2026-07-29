"""Validated thresholds for deployment preflight checks."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from yolov8.utils.common.env_config import config as _global_config
from yolov8.utils.system.runtime_defaults import config_get


def _configured_value(config: Any, key: str, default: float) -> Any:
    value = config_get(config, key)
    if value is None:
        value = config_get(_global_config, key)
    return default if value is None else value


def _positive_float(config: Any, key: str, default: float) -> float:
    value = _configured_value(config, key, default)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a positive finite number")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{key} must be a positive finite number") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"{key} must be a positive finite number")
    return parsed


@dataclass(frozen=True)
class DeploymentPreflightConfig:
    """Model-size warning thresholds used by deployment validation."""

    min_model_size_mb: float = 0.1
    max_model_size_mb: float = 1000.0

    def __post_init__(self) -> None:
        for field_name in ("min_model_size_mb", "max_model_size_mb"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{field_name} must be a positive finite number")
            if not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(f"{field_name} must be a positive finite number")
        if self.min_model_size_mb >= self.max_model_size_mb:
            raise ValueError(
                "deployment.preflight.min_model_size_mb must be less than "
                "deployment.preflight.max_model_size_mb"
            )


def load_deployment_preflight_config(
    config: Any = None,
) -> DeploymentPreflightConfig:
    """Resolve deployment preflight thresholds from injected/global config."""
    return DeploymentPreflightConfig(
        min_model_size_mb=_positive_float(
            config,
            "deployment.preflight.min_model_size_mb",
            DeploymentPreflightConfig.min_model_size_mb,
        ),
        max_model_size_mb=_positive_float(
            config,
            "deployment.preflight.max_model_size_mb",
            DeploymentPreflightConfig.max_model_size_mb,
        ),
    )
