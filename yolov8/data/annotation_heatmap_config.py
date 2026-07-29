"""Validated configuration for annotation heatmap analysis."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any


_PREFIX = "data.annotation_heatmap"
_MISSING = object()
_SUPPORTED_FORMATS = frozenset({"auto", "detect", "segment", "pose"})


@lru_cache(maxsize=1)
def _project_config() -> Any:
    from yolov8.utils.config_manager import ConfigManager

    return ConfigManager()


def _mapping_value(source: Mapping[str, Any], key: str) -> Any:
    current: Any = source
    for part in key.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return _MISSING
        current = current[part]
    return current


def _source_value(source: Any, key: str) -> Any:
    if isinstance(source, Mapping):
        return _mapping_value(source, key)
    getter = getattr(source, "get", None)
    if not callable(getter):
        return _MISSING
    try:
        return getter(key, _MISSING)
    except Exception:
        return _MISSING


def _read(config: Any, name: str) -> Any:
    key = f"{_PREFIX}.{name}"
    source = _project_config() if config is None else config
    value = _source_value(source, key)
    if value is not _MISSING and value is not None:
        return value
    raise ValueError(f"缺少标注热力图配置: {key}")


def _integer(value: Any, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数") from exc
    if not math.isfinite(numeric) or not numeric.is_integer() or numeric < minimum:
        raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数")
    return int(numeric)


def _number(
    value: Any,
    name: str,
    minimum: float,
    maximum: float,
    *,
    minimum_inclusive: bool = True,
    maximum_inclusive: bool = True,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是有限数值")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是有限数值") from exc
    minimum_ok = numeric >= minimum if minimum_inclusive else numeric > minimum
    maximum_ok = numeric <= maximum if maximum_inclusive else numeric < maximum
    if not math.isfinite(numeric) or not minimum_ok or not maximum_ok:
        raise ValueError(f"{name} 超出允许范围")
    return numeric


def _format(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("annotation_format 必须是字符串")
    normalized = value.strip().lower()
    if normalized not in _SUPPORTED_FORMATS:
        choices = ", ".join(sorted(_SUPPORTED_FORMATS))
        raise ValueError(f"annotation_format 必须是以下值之一: {choices}")
    return normalized


@dataclass(frozen=True)
class AnnotationHeatmapSettings:
    """Configuration shared by the analyzer and its GUI."""

    canvas_size: int
    canvas_size_min: int
    canvas_size_max: int
    canvas_size_step: int
    sigma: float
    sigma_min: float
    sigma_max: float
    center_min: float
    center_max: float
    edge_margin: float
    split_position: float
    center_bias_threshold: float
    edge_bias_threshold: float
    directional_bias_threshold: float
    annotation_format: str
    max_error_records: int

    @classmethod
    def from_config(cls, config: Any = None) -> "AnnotationHeatmapSettings":
        canvas_size_min = _integer(_read(config, "canvas_size_min"), "canvas_size_min")
        canvas_size_max = _integer(_read(config, "canvas_size_max"), "canvas_size_max")
        canvas_size = _integer(_read(config, "canvas_size"), "canvas_size")
        if canvas_size_min > canvas_size_max:
            raise ValueError("canvas_size_min 不能大于 canvas_size_max")
        if not canvas_size_min <= canvas_size <= canvas_size_max:
            raise ValueError("canvas_size 必须位于配置的画布范围内")

        sigma_min = _number(
            _read(config, "sigma_min"),
            "sigma_min",
            0.0,
            float("inf"),
            minimum_inclusive=False,
        )
        sigma_max = _number(
            _read(config, "sigma_max"),
            "sigma_max",
            0.0,
            float("inf"),
            minimum_inclusive=False,
        )
        sigma = _number(
            _read(config, "sigma"),
            "sigma",
            0.0,
            float("inf"),
            minimum_inclusive=False,
        )
        if sigma_min > sigma_max:
            raise ValueError("sigma_min 不能大于 sigma_max")
        if not sigma_min <= sigma <= sigma_max:
            raise ValueError("sigma 必须位于配置的平滑范围内")

        center_min = _number(_read(config, "center_min"), "center_min", 0.0, 1.0)
        center_max = _number(_read(config, "center_max"), "center_max", 0.0, 1.0)
        if center_min >= center_max:
            raise ValueError("center_min 必须小于 center_max")

        return cls(
            canvas_size=canvas_size,
            canvas_size_min=canvas_size_min,
            canvas_size_max=canvas_size_max,
            canvas_size_step=_integer(
                _read(config, "canvas_size_step"),
                "canvas_size_step",
            ),
            sigma=sigma,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            center_min=center_min,
            center_max=center_max,
            edge_margin=_number(
                _read(config, "edge_margin"),
                "edge_margin",
                0.0,
                0.5,
                minimum_inclusive=False,
                maximum_inclusive=False,
            ),
            split_position=_number(
                _read(config, "split_position"),
                "split_position",
                0.0,
                1.0,
                minimum_inclusive=False,
                maximum_inclusive=False,
            ),
            center_bias_threshold=_number(
                _read(config, "center_bias_threshold"),
                "center_bias_threshold",
                0.0,
                1.0,
            ),
            edge_bias_threshold=_number(
                _read(config, "edge_bias_threshold"),
                "edge_bias_threshold",
                0.0,
                1.0,
            ),
            directional_bias_threshold=_number(
                _read(config, "directional_bias_threshold"),
                "directional_bias_threshold",
                0.0,
                0.5,
            ),
            annotation_format=_format(_read(config, "annotation_format")),
            max_error_records=_integer(
                _read(config, "max_error_records"),
                "max_error_records",
            ),
        )

    def resolve_canvas_size(self, value: int | None) -> int:
        normalized = self.canvas_size if value is None else _integer(value, "canvas_size")
        if not self.canvas_size_min <= normalized <= self.canvas_size_max:
            raise ValueError("canvas_size 超出配置的画布范围")
        return normalized

    def resolve_sigma(self, value: float | None) -> float:
        normalized = (
            self.sigma
            if value is None
            else _number(
                value,
                "sigma",
                0.0,
                float("inf"),
                minimum_inclusive=False,
            )
        )
        if not self.sigma_min <= normalized <= self.sigma_max:
            raise ValueError("sigma 超出配置的平滑范围")
        return normalized

    def thresholds(self) -> dict[str, float]:
        return {
            "center_bias": self.center_bias_threshold,
            "edge_bias": self.edge_bias_threshold,
            "directional_bias": self.directional_bias_threshold,
        }


__all__ = ["AnnotationHeatmapSettings"]
