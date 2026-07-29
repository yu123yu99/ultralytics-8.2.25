"""Validated configuration for the model optimizer facade."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


_MISSING = object()


def _required(config: Any, key: str) -> Any:
    getter = getattr(config, "get", None)
    if not callable(getter):
        raise ValueError("model optimizer config must provide get()")
    try:
        value = getter(key, default=_MISSING)
    except TypeError:
        value = getter(key, _MISSING)
    if value is _MISSING:
        raise KeyError(f"missing required config: {key}")
    return value


@dataclass(frozen=True)
class AutoCalibrationConfig:
    """Automatic INT8 calibration source policy."""

    source_dir: str
    max_samples: int
    fallback_to_dynamic: bool

    def __post_init__(self) -> None:
        source_dir = str(self.source_dir or "").strip()
        if not source_dir:
            raise ValueError("optimization.auto_calibration.source_dir must not be empty")
        if isinstance(self.max_samples, bool) or not isinstance(
            self.max_samples,
            int,
        ):
            raise ValueError("optimization.auto_calibration.max_samples must be an integer")
        if self.max_samples <= 0:
            raise ValueError("optimization.auto_calibration.max_samples must be positive")
        if not isinstance(self.fallback_to_dynamic, bool):
            raise ValueError(
                "optimization.auto_calibration.fallback_to_dynamic must be a boolean"
            )
        object.__setattr__(self, "source_dir", source_dir)


@dataclass(frozen=True)
class FP16ExportConfig:
    """CUDA device policy for true FP16 TorchScript export."""

    device_index: int

    def __post_init__(self) -> None:
        value = self.device_index
        if isinstance(value, bool):
            raise ValueError("optimization.fp16_export_device must be a CUDA index")
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized.startswith("cuda:"):
                normalized = normalized.split(":", maxsplit=1)[1]
            if not normalized.isdigit():
                raise ValueError(
                    "optimization.fp16_export_device must be a CUDA index"
                )
            value = int(normalized)
        if not isinstance(value, int) or value < 0:
            raise ValueError("optimization.fp16_export_device must be a CUDA index")
        object.__setattr__(self, "device_index", value)


def load_auto_calibration_config(config: Any) -> AutoCalibrationConfig:
    """Load the strict auto-calibration contract from the unified config."""
    return AutoCalibrationConfig(
        source_dir=_required(
            config,
            "optimization.auto_calibration.source_dir",
        ),
        max_samples=_required(
            config,
            "optimization.auto_calibration.max_samples",
        ),
        fallback_to_dynamic=_required(
            config,
            "optimization.auto_calibration.fallback_to_dynamic",
        ),
    )


def load_fp16_export_config(config: Any) -> FP16ExportConfig:
    """Load the strict FP16 CUDA device contract."""
    return FP16ExportConfig(
        device_index=_required(
            config,
            "optimization.fp16_export_device",
        )
    )


__all__ = [
    "AutoCalibrationConfig",
    "FP16ExportConfig",
    "load_auto_calibration_config",
    "load_fp16_export_config",
]
