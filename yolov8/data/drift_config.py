"""Validated configuration for image distribution drift monitoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


_MISSING = object()


def _mapping_value(config: Mapping[str, Any], key: str) -> Any:
    current: Any = config
    for part in key.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return _MISSING
        current = current[part]
    return current


def _config_value(config: Any, key: str) -> Any:
    if isinstance(config, Mapping):
        return _mapping_value(config, key)
    getter = getattr(config, "get", None)
    if callable(getter):
        return getter(key, _MISSING)
    return _MISSING


def _read(config: Any, defaults: Any, name: str) -> Any:
    key = f"data.drift.{name}"
    value = _config_value(config, key) if config is not None else _MISSING
    if value is _MISSING:
        value = _config_value(defaults, key)
    if value is _MISSING:
        raise ValueError(f"缺少必需配置项: {key}")
    return value


def _integer(value: Any, name: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"data.drift.{name} 必须是整数")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"data.drift.{name} 必须是整数") from exc
    if not minimum <= parsed <= maximum:
        raise ValueError(f"data.drift.{name} 必须位于 [{minimum}, {maximum}] 范围内")
    return parsed


def _number(value: Any, name: str, *, minimum: float, maximum: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"data.drift.{name} 必须是数值")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"data.drift.{name} 必须是数值") from exc
    if not minimum <= parsed <= maximum:
        raise ValueError(f"data.drift.{name} 必须位于 [{minimum}, {maximum}] 范围内")
    return parsed


def _boolean(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    raise ValueError(f"data.drift.{name} 必须是布尔值")


def _text(value: Any, name: str, *, allow_empty: bool = False) -> str:
    parsed = str(value or "").strip()
    if not parsed and not allow_empty:
        raise ValueError(f"data.drift.{name} 不能为空")
    return parsed


def _weights(value: Any) -> tuple[float, float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("data.drift.feature_weights 必须包含 4 个数值")
    parsed = tuple(
        _number(item, "feature_weights", minimum=0.0, maximum=1.0) for item in value
    )
    total = sum(parsed)
    if total <= 0.0:
        raise ValueError("data.drift.feature_weights 的总和必须大于 0")
    return tuple(item / total for item in parsed)  # type: ignore[return-value]


@dataclass(frozen=True)
class DriftSettings:
    """Fully validated runtime policy for drift analysis."""

    bins: int
    max_samples: int
    random_seed: int
    recursive: bool
    min_successful_samples: int
    minimum_coverage: float
    max_failure_records: int
    epsilon: float
    feature_weights: tuple[float, float, float, float]
    aspect_ratio_log_min: float
    aspect_ratio_log_max: float
    primary_metric: str
    warning_threshold: float
    severe_threshold: float
    calibration_enabled: bool
    calibration_min_samples: int
    calibration_trials: int
    calibration_quantile: float
    calibration_margin: float
    calibration_floor: float
    calibration_ceiling: float
    calibration_severe_multiplier: float
    baseline_file: Path
    baseline_overwrite: bool
    report_dir: Path
    history_file: Path
    max_history_records: int
    persist_reports: bool
    alert_enabled: bool
    alert_topic: str
    alert_min_level: str
    retrain_enabled: bool
    retrain_data_config: str
    retrain_ticket_file: Path
    retrain_min_level: str
    ui_width: int
    ui_height: int
    ui_min_width: int
    ui_min_height: int
    ui_close_wait_ms: int

    @property
    def feature_signature(self) -> str:
        weights = ",".join(f"{value:.8g}" for value in self.feature_weights)
        return (
            f"hsv_ar_v2:bins={self.bins}:weights={weights}:"
            f"ar={self.aspect_ratio_log_min:.8g},{self.aspect_ratio_log_max:.8g}"
        )

    @classmethod
    def from_config(cls, config: Any = None) -> "DriftSettings":
        from yolov8.utils.common.env_config import get_config_manager

        defaults = get_config_manager()
        metric = _text(
            _read(config, defaults, "primary_metric"), "primary_metric"
        ).lower()
        supported_metrics = {
            "jensen_shannon_distance",
            "hellinger_distance",
        }
        if metric not in supported_metrics:
            raise ValueError(
                "data.drift.primary_metric 必须是受支持的漂移指标: "
                + ", ".join(sorted(supported_metrics))
            )

        warning = _number(
            _read(config, defaults, "warning_threshold"),
            "warning_threshold",
            minimum=0.0,
            maximum=1.0,
        )
        severe = _number(
            _read(config, defaults, "severe_threshold"),
            "severe_threshold",
            minimum=0.0,
            maximum=1.0,
        )
        if warning >= severe:
            raise ValueError("data.drift.warning_threshold 必须小于 severe_threshold")

        ar_min = _number(
            _read(config, defaults, "aspect_ratio_log_min"),
            "aspect_ratio_log_min",
            minimum=-16.0,
            maximum=16.0,
        )
        ar_max = _number(
            _read(config, defaults, "aspect_ratio_log_max"),
            "aspect_ratio_log_max",
            minimum=-16.0,
            maximum=16.0,
        )
        if ar_min >= ar_max:
            raise ValueError(
                "data.drift.aspect_ratio_log_min 必须小于 aspect_ratio_log_max"
            )

        calibration_floor = _number(
            _read(config, defaults, "calibration_floor"),
            "calibration_floor",
            minimum=0.0,
            maximum=1.0,
        )
        calibration_ceiling = _number(
            _read(config, defaults, "calibration_ceiling"),
            "calibration_ceiling",
            minimum=0.0,
            maximum=1.0,
        )
        if calibration_floor >= calibration_ceiling:
            raise ValueError(
                "data.drift.calibration_floor 必须小于 calibration_ceiling"
            )

        level_names = {"moderate", "severe"}
        alert_level = _text(
            _read(config, defaults, "alert_min_level"), "alert_min_level"
        ).lower()
        retrain_level = _text(
            _read(config, defaults, "retrain.min_level"), "retrain.min_level"
        ).lower()
        if alert_level not in level_names:
            raise ValueError("data.drift.alert_min_level 必须是 moderate 或 severe")
        if retrain_level not in level_names:
            raise ValueError("data.drift.retrain.min_level 必须是 moderate 或 severe")

        settings = cls(
            bins=_integer(
                _read(config, defaults, "bins"), "bins", minimum=1, maximum=512
            ),
            max_samples=_integer(
                _read(config, defaults, "max_samples"),
                "max_samples",
                minimum=1,
                maximum=1_000_000,
            ),
            random_seed=_integer(
                _read(config, defaults, "random_seed"),
                "random_seed",
                minimum=0,
                maximum=2_147_483_647,
            ),
            recursive=_boolean(_read(config, defaults, "recursive"), "recursive"),
            min_successful_samples=_integer(
                _read(config, defaults, "min_successful_samples"),
                "min_successful_samples",
                minimum=1,
                maximum=1_000_000,
            ),
            minimum_coverage=_number(
                _read(config, defaults, "minimum_coverage"),
                "minimum_coverage",
                minimum=0.0,
                maximum=1.0,
            ),
            max_failure_records=_integer(
                _read(config, defaults, "max_failure_records"),
                "max_failure_records",
                minimum=1,
                maximum=100_000,
            ),
            epsilon=_number(
                _read(config, defaults, "epsilon"),
                "epsilon",
                minimum=1e-18,
                maximum=1e-2,
            ),
            feature_weights=_weights(_read(config, defaults, "feature_weights")),
            aspect_ratio_log_min=ar_min,
            aspect_ratio_log_max=ar_max,
            primary_metric=metric,
            warning_threshold=warning,
            severe_threshold=severe,
            calibration_enabled=_boolean(
                _read(config, defaults, "calibration_enabled"),
                "calibration_enabled",
            ),
            calibration_min_samples=_integer(
                _read(config, defaults, "calibration_min_samples"),
                "calibration_min_samples",
                minimum=2,
                maximum=1_000_000,
            ),
            calibration_trials=_integer(
                _read(config, defaults, "calibration_trials"),
                "calibration_trials",
                minimum=1,
                maximum=100_000,
            ),
            calibration_quantile=_number(
                _read(config, defaults, "calibration_quantile"),
                "calibration_quantile",
                minimum=0.5,
                maximum=1.0,
            ),
            calibration_margin=_number(
                _read(config, defaults, "calibration_margin"),
                "calibration_margin",
                minimum=1.0,
                maximum=100.0,
            ),
            calibration_floor=calibration_floor,
            calibration_ceiling=calibration_ceiling,
            calibration_severe_multiplier=_number(
                _read(config, defaults, "calibration_severe_multiplier"),
                "calibration_severe_multiplier",
                minimum=1.01,
                maximum=100.0,
            ),
            baseline_file=Path(
                _text(_read(config, defaults, "baseline_file"), "baseline_file")
            ).expanduser(),
            baseline_overwrite=_boolean(
                _read(config, defaults, "baseline_overwrite"),
                "baseline_overwrite",
            ),
            report_dir=Path(
                _text(_read(config, defaults, "report_dir"), "report_dir")
            ).expanduser(),
            history_file=Path(
                _text(_read(config, defaults, "history_file"), "history_file")
            ).expanduser(),
            max_history_records=_integer(
                _read(config, defaults, "max_history_records"),
                "max_history_records",
                minimum=1,
                maximum=1_000_000,
            ),
            persist_reports=_boolean(
                _read(config, defaults, "persist_reports"), "persist_reports"
            ),
            alert_enabled=_boolean(
                _read(config, defaults, "alert_enabled"), "alert_enabled"
            ),
            alert_topic=_text(_read(config, defaults, "alert_topic"), "alert_topic"),
            alert_min_level=alert_level,
            retrain_enabled=_boolean(
                _read(config, defaults, "retrain.enabled"), "retrain.enabled"
            ),
            retrain_data_config=_text(
                _read(config, defaults, "retrain.data_config"),
                "retrain.data_config",
                allow_empty=True,
            ),
            retrain_ticket_file=Path(
                _text(
                    _read(config, defaults, "retrain.ticket_file"),
                    "retrain.ticket_file",
                )
            ).expanduser(),
            retrain_min_level=retrain_level,
            ui_width=_integer(
                _read(config, defaults, "ui.width"),
                "ui.width",
                minimum=480,
                maximum=4096,
            ),
            ui_height=_integer(
                _read(config, defaults, "ui.height"),
                "ui.height",
                minimum=360,
                maximum=2160,
            ),
            ui_min_width=_integer(
                _read(config, defaults, "ui.min_width"),
                "ui.min_width",
                minimum=480,
                maximum=4096,
            ),
            ui_min_height=_integer(
                _read(config, defaults, "ui.min_height"),
                "ui.min_height",
                minimum=360,
                maximum=2160,
            ),
            ui_close_wait_ms=_integer(
                _read(config, defaults, "ui.close_wait_ms"),
                "ui.close_wait_ms",
                minimum=100,
                maximum=60_000,
            ),
        )
        if settings.min_successful_samples > settings.max_samples:
            raise ValueError("data.drift.min_successful_samples 不能大于 max_samples")
        if settings.calibration_min_samples > settings.max_samples:
            raise ValueError("data.drift.calibration_min_samples 不能大于 max_samples")
        if settings.ui_min_width > settings.ui_width:
            raise ValueError("data.drift.ui.min_width 不能大于 ui.width")
        if settings.ui_min_height > settings.ui_height:
            raise ValueError("data.drift.ui.min_height 不能大于 ui.height")
        return settings


__all__ = ["DriftSettings"]
