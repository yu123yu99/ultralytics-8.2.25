"""Strict runtime configuration for the quantization page."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


_MISSING = object()


def _required(config: Any, key: str) -> Any:
    getter = getattr(config, "get", None)
    if not callable(getter):
        raise ValueError("quantize page config must provide get()")
    try:
        value = getter(key, default=_MISSING)
    except TypeError:
        value = getter(key, _MISSING)
    if value is _MISSING:
        raise KeyError(f"missing required config: {key}")
    return value


@dataclass(frozen=True)
class QuantizePageConfig:
    """Validated UI and thread lifecycle settings."""

    model_dialog_initial_dir: str
    calibration_dialog_initial_dir: str
    shutdown_timeout_ms: int

    def __post_init__(self) -> None:
        for field_name in (
            "model_dialog_initial_dir",
            "calibration_dialog_initial_dir",
        ):
            value = str(getattr(self, field_name) or "").strip()
            if not value:
                raise ValueError(f"quantize_page.{field_name} must not be empty")
            object.__setattr__(self, field_name, value)
        if isinstance(self.shutdown_timeout_ms, bool) or not isinstance(
            self.shutdown_timeout_ms,
            int,
        ):
            raise ValueError("quantize_page.shutdown_timeout_ms must be an integer")
        if self.shutdown_timeout_ms <= 0:
            raise ValueError("quantize_page.shutdown_timeout_ms must be positive")


def load_quantize_page_config(config: Any) -> QuantizePageConfig:
    """Load the quantization page contract from unified configuration."""
    return QuantizePageConfig(
        model_dialog_initial_dir=_required(
            config,
            "quantize_page.model_dialog_initial_dir",
        ),
        calibration_dialog_initial_dir=_required(
            config,
            "quantize_page.calibration_dialog_initial_dir",
        ),
        shutdown_timeout_ms=_required(
            config,
            "quantize_page.shutdown_timeout_ms",
        ),
    )


__all__ = ["QuantizePageConfig", "load_quantize_page_config"]
