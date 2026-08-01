"""Validated configuration and isolated overrides for the real failover drill."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from yolov8.utils.auto_tuner_backends import normalize_backend
from yolov8.utils.common.runtime_paths import (
    CONFIG_PATH_ATTRS,
    resolve_configured_path,
    resolve_runtime_path,
)


_CONFIG_PREFIX = "inference.backend_policy.real_drill"
_MISSING = object()


def resolve_real_drill_asset(raw_path: str, *, config: Any) -> Path:
    """Resolve config-relative assets with a source-checkout runtime fallback."""

    configured = resolve_configured_path(raw_path, config=config).resolve()
    if configured.exists():
        return configured
    runtime = resolve_runtime_path(raw_path).resolve()
    return runtime if runtime.exists() else configured


def _config_get(config: Any, key: str, default: Any = _MISSING) -> Any:
    if isinstance(config, Mapping):
        value: Any = config
        for part in key.split("."):
            if not isinstance(value, Mapping) or part not in value:
                return default
            value = value[part]
        return value
    getter = getattr(config, "get", None)
    if not callable(getter):
        return default
    try:
        return getter(key, default)
    except TypeError:
        value = getter(key)
        return default if value is None else value


def _required_text(config: Any, key: str) -> str:
    value = _config_get(config, key)
    if value is _MISSING:
        raise ValueError(f"{key} is required")
    normalized = str(value or "").strip()
    if not normalized:
        raise ValueError(f"{key} must not be empty")
    return normalized


def _finite_float(
    config: Any,
    key: str,
    *,
    allow_zero: bool,
) -> float:
    value = _config_get(config, key)
    if value is _MISSING:
        raise ValueError(f"{key} is required")
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a number")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{key} must be a number") from exc
    valid = parsed >= 0.0 if allow_zero else parsed > 0.0
    if not valid or parsed != parsed or parsed == float("inf"):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{key} must be a finite {qualifier} number")
    return parsed


@dataclass(frozen=True, slots=True)
class RealBackendFailoverDrillSettings:
    """Parameters that bound a real, local-only failover exercise."""

    image: Path
    emergency_backend: str
    recovery_initial_delay_sec: float
    recovery_retry_interval_sec: float
    recovery_max_retry_interval_sec: float
    recovery_backoff_multiplier: float
    recovery_timeout_sec: float
    poll_interval_sec: float

    @classmethod
    def from_config(cls, config: Any) -> "RealBackendFailoverDrillSettings":
        image = resolve_real_drill_asset(
            _required_text(config, f"{_CONFIG_PREFIX}.image"),
            config=config,
        )
        if not image.is_file():
            raise ValueError(f"{_CONFIG_PREFIX}.image does not exist: {image}")

        settings = cls(
            image=image,
            emergency_backend=normalize_backend(
                _required_text(config, f"{_CONFIG_PREFIX}.emergency_backend")
            ),
            recovery_initial_delay_sec=_finite_float(
                config,
                f"{_CONFIG_PREFIX}.recovery_initial_delay_sec",
                allow_zero=True,
            ),
            recovery_retry_interval_sec=_finite_float(
                config,
                f"{_CONFIG_PREFIX}.recovery_retry_interval_sec",
                allow_zero=False,
            ),
            recovery_max_retry_interval_sec=_finite_float(
                config,
                f"{_CONFIG_PREFIX}.recovery_max_retry_interval_sec",
                allow_zero=False,
            ),
            recovery_backoff_multiplier=_finite_float(
                config,
                f"{_CONFIG_PREFIX}.recovery_backoff_multiplier",
                allow_zero=False,
            ),
            recovery_timeout_sec=_finite_float(
                config,
                f"{_CONFIG_PREFIX}.recovery_timeout_sec",
                allow_zero=False,
            ),
            poll_interval_sec=_finite_float(
                config,
                f"{_CONFIG_PREFIX}.poll_interval_sec",
                allow_zero=False,
            ),
        )
        if (
            settings.recovery_max_retry_interval_sec
            < settings.recovery_retry_interval_sec
        ):
            raise ValueError(
                f"{_CONFIG_PREFIX}.recovery_max_retry_interval_sec must be "
                "greater than or equal to recovery_retry_interval_sec"
            )
        if settings.recovery_backoff_multiplier < 1.0:
            raise ValueError(
                f"{_CONFIG_PREFIX}.recovery_backoff_multiplier must be "
                "greater than or equal to 1"
            )
        if settings.recovery_timeout_sec <= settings.recovery_initial_delay_sec:
            raise ValueError(
                f"{_CONFIG_PREFIX}.recovery_timeout_sec must be greater than "
                "recovery_initial_delay_sec"
            )
        if settings.poll_interval_sec >= settings.recovery_timeout_sec:
            raise ValueError(
                f"{_CONFIG_PREFIX}.poll_interval_sec must be less than "
                "recovery_timeout_sec"
            )
        return settings


class IsolatedConfigOverlay:
    """Read-only dotted-key overrides that never persist to the source config."""

    def __init__(self, base_config: Any, overrides: Mapping[str, Any]) -> None:
        self.base_config = base_config
        self._overrides = deepcopy(dict(overrides))
        for attribute in CONFIG_PATH_ATTRS:
            value = getattr(base_config, attribute, None)
            if value and not callable(value):
                setattr(self, attribute, value)

    @property
    def overrides(self) -> dict[str, Any]:
        return deepcopy(self._overrides)

    def get(self, key: str, default: Any = None) -> Any:
        if key in self._overrides:
            return deepcopy(self._overrides[key])
        value = _config_get(self.base_config, key, _MISSING)
        return default if value is _MISSING else value

    def get_model_path(self) -> str:
        """Preserve the unified config interface used by production entries."""

        configured = self.get("prediction.model_path", _MISSING)
        if configured is not _MISSING and str(configured or "").strip():
            return str(configured)
        getter = getattr(self.base_config, "get_model_path", None)
        if callable(getter):
            return str(getter())
        return ""


def build_real_drill_config_overlay(
    base_config: Any,
    settings: RealBackendFailoverDrillSettings,
) -> IsolatedConfigOverlay:
    """Build safety and timing overrides for one process-local drill."""

    return IsolatedConfigOverlay(
        base_config,
        {
            "auto_setup.auto_install_edge_deps": False,
            "model.auto_download": False,
            "prediction.save": False,
            "inference.model_cache_enabled": False,
            "inference.clear_cuda_cache_on_release": True,
            "inference.backend_policy.recovery.enabled": True,
            "inference.backend_policy.recovery.initial_delay_sec": (
                settings.recovery_initial_delay_sec
            ),
            "inference.backend_policy.recovery.retry_interval_sec": (
                settings.recovery_retry_interval_sec
            ),
            "inference.backend_policy.recovery.max_retry_interval_sec": (
                settings.recovery_max_retry_interval_sec
            ),
            "inference.backend_policy.recovery.backoff_multiplier": (
                settings.recovery_backoff_multiplier
            ),
            "inference.backend_policy.observability.enabled": True,
            "inference.backend_policy.observability.notifications_enabled": False,
            "inference.backend_policy.observability.degraded_alert_after_sec": 0.0,
            "inference.backend_policy.observability.emit_recovery_notification": True,
        },
    )


__all__ = [
    "IsolatedConfigOverlay",
    "RealBackendFailoverDrillSettings",
    "build_real_drill_config_overlay",
    "resolve_real_drill_asset",
]
