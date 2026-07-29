"""Validated settings for synthetic stereo calibration quality checks."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


CONFIG_PREFIX = "vision.calibration_quality"
_MISSING = object()


def _source(config: Any) -> Any:
    if config is not None:
        return config
    from yolov8.utils.config import get_config_manager

    return get_config_manager()


def _read(config: Any, name: str) -> Any:
    key = f"{CONFIG_PREFIX}.{name}"
    source = _source(config)
    if isinstance(source, Mapping):
        if key in source:
            value = source[key]
        else:
            value: Any = source
            for part in key.split("."):
                if not isinstance(value, Mapping) or part not in value:
                    value = _MISSING
                    break
                value = value[part]
    else:
        getter = getattr(source, "get", None)
        if not callable(getter):
            raise TypeError("Calibration quality config must provide get()")
        try:
            value = getter(key, _MISSING)
        except TypeError:
            value = getter(key, default=_MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"Missing calibration quality config: {key}")
    return value


def _positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return normalized


def _integer(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    try:
        normalized = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer of at least {minimum}") from exc
    if isinstance(value, float) and value != normalized:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    if normalized < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return normalized


@dataclass(frozen=True, slots=True)
class CalibrationQualitySettings:
    rms_excellent_px: float
    rms_good_px: float
    rms_warn_px: float
    rms_balance_max_delta_px: float
    distortion_probe_radius_normalized: float
    distortion_relative_displacement_max: float
    baseline_min_m: float
    baseline_max_m: float
    q_baseline_epsilon: float

    def __post_init__(self) -> None:
        values = (
            self.rms_excellent_px,
            self.rms_good_px,
            self.rms_warn_px,
            self.rms_balance_max_delta_px,
            self.distortion_probe_radius_normalized,
            self.distortion_relative_displacement_max,
            self.baseline_min_m,
            self.baseline_max_m,
            self.q_baseline_epsilon,
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0
            for value in values
        ):
            raise ValueError("Calibration quality thresholds must be positive finite numbers")
        if not self.rms_excellent_px <= self.rms_good_px <= self.rms_warn_px:
            raise ValueError("RMS thresholds must satisfy excellent <= good <= warn")
        if self.baseline_min_m >= self.baseline_max_m:
            raise ValueError("baseline_min_m must be smaller than baseline_max_m")

    @classmethod
    def from_config(cls, config: Any = None) -> "CalibrationQualitySettings":
        def value(name: str) -> float:
            return _positive_float(
                _read(config, f"quality.{name}"),
                f"{CONFIG_PREFIX}.quality.{name}",
            )

        return cls(
            rms_excellent_px=value("rms_excellent_px"),
            rms_good_px=value("rms_good_px"),
            rms_warn_px=value("rms_warn_px"),
            rms_balance_max_delta_px=value("rms_balance_max_delta_px"),
            distortion_probe_radius_normalized=value(
                "distortion_probe_radius_normalized"
            ),
            distortion_relative_displacement_max=value(
                "distortion_relative_displacement_max"
            ),
            baseline_min_m=value("baseline_min_m"),
            baseline_max_m=value("baseline_max_m"),
            q_baseline_epsilon=value("q_baseline_epsilon"),
        )


@dataclass(frozen=True, slots=True)
class SyntheticCalibrationSettings:
    pattern_cols: int
    pattern_rows: int
    square_size_m: float
    image_width: int
    image_height: int
    num_images: int
    seed: int
    focal_length_px: float
    baseline_m: float
    grid_border_squares: int
    supersample_scale: int
    rotation_xy_max_rad: float
    rotation_z_max_rad: float
    translation_xy_max_m: float
    depth_min_m: float
    depth_max_m: float
    minimum_pairs: int
    persistence_atol: float

    def __post_init__(self) -> None:
        integer_minimums = {
            "pattern_cols": (self.pattern_cols, 2),
            "pattern_rows": (self.pattern_rows, 2),
            "image_width": (self.image_width, 1),
            "image_height": (self.image_height, 1),
            "num_images": (self.num_images, 1),
            "grid_border_squares": (self.grid_border_squares, 1),
            "supersample_scale": (self.supersample_scale, 1),
            "minimum_pairs": (self.minimum_pairs, 10),
        }
        for name, (value, minimum) in integer_minimums.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        positive_values = {
            "square_size_m": self.square_size_m,
            "focal_length_px": self.focal_length_px,
            "baseline_m": self.baseline_m,
            "rotation_xy_max_rad": self.rotation_xy_max_rad,
            "rotation_z_max_rad": self.rotation_z_max_rad,
            "translation_xy_max_m": self.translation_xy_max_m,
            "depth_min_m": self.depth_min_m,
            "depth_max_m": self.depth_max_m,
            "persistence_atol": self.persistence_atol,
        }
        for name, value in positive_values.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) <= 0
            ):
                raise ValueError(f"{name} must be a positive finite number")
        if self.depth_min_m >= self.depth_max_m:
            raise ValueError("depth_min_m must be smaller than depth_max_m")
        if self.num_images < self.minimum_pairs:
            raise ValueError("num_images must be at least minimum_pairs")

    @classmethod
    def from_config(cls, config: Any = None) -> "SyntheticCalibrationSettings":
        def integer(name: str, minimum: int = 1) -> int:
            return _integer(
                _read(config, f"synthetic.{name}"),
                f"{CONFIG_PREFIX}.synthetic.{name}",
                minimum=minimum,
            )

        def number(name: str) -> float:
            return _positive_float(
                _read(config, f"synthetic.{name}"),
                f"{CONFIG_PREFIX}.synthetic.{name}",
            )

        return cls(
            pattern_cols=integer("pattern_cols", 2),
            pattern_rows=integer("pattern_rows", 2),
            square_size_m=number("square_size_m"),
            image_width=integer("image_width"),
            image_height=integer("image_height"),
            num_images=integer("num_images"),
            seed=_integer(
                _read(config, "synthetic.seed"),
                f"{CONFIG_PREFIX}.synthetic.seed",
                minimum=0,
            ),
            focal_length_px=number("focal_length_px"),
            baseline_m=number("baseline_m"),
            grid_border_squares=integer("grid_border_squares"),
            supersample_scale=integer("supersample_scale"),
            rotation_xy_max_rad=number("rotation_xy_max_rad"),
            rotation_z_max_rad=number("rotation_z_max_rad"),
            translation_xy_max_m=number("translation_xy_max_m"),
            depth_min_m=number("depth_min_m"),
            depth_max_m=number("depth_max_m"),
            minimum_pairs=integer("minimum_pairs", 10),
            persistence_atol=number("persistence_atol"),
        )


__all__ = [
    "CONFIG_PREFIX",
    "CalibrationQualitySettings",
    "SyntheticCalibrationSettings",
]
