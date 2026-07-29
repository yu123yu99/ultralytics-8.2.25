"""Validated configuration for frame and hard-example mining."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any


CONFIG_PREFIX = "data_miner"
_MISSING = object()
_SUPPORTED_OUTPUT_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})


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
            raise TypeError("Data miner config must provide get()")
        try:
            value = getter(key, _MISSING)
        except TypeError:
            value = getter(key, default=_MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"Missing data miner config: {key}")
    return value


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _relative_path(value: Any, name: str, *, allow_dot: bool = False) -> str:
    candidate = _string(value, name).replace("\\", "/")
    path = PurePosixPath(candidate)
    if (
        path.is_absolute()
        or PureWindowsPath(candidate).is_absolute()
        or ".." in path.parts
        or candidate == ".."
        or (candidate == "." and not allow_dot)
    ):
        raise ValueError(f"{name} must be a safe relative path")
    return path.as_posix()


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if not math.isfinite(number) or not number.is_integer() or number <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(number)


def _probability(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite probability")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite probability") from exc
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be a finite probability")
    return number


@dataclass(frozen=True, slots=True)
class DataMinerSettings:
    project_root: str
    output_dir: str
    frame_width: int
    frame_height: int
    histogram_bins: int
    redundancy_threshold: float
    hard_confidence_min: float
    hard_confidence_max: float
    image_extension: str
    jpeg_quality: int
    default_prefix: str
    max_prefix_length: int

    @classmethod
    def from_config(cls, config: Any = None) -> "DataMinerSettings":
        source = _source(config)
        hard_min = _probability(
            _read(source, "hard_confidence_min"),
            f"{CONFIG_PREFIX}.hard_confidence_min",
        )
        hard_max = _probability(
            _read(source, "hard_confidence_max"),
            f"{CONFIG_PREFIX}.hard_confidence_max",
        )
        if hard_min > hard_max:
            raise ValueError(
                f"{CONFIG_PREFIX}.hard_confidence_min cannot exceed "
                f"{CONFIG_PREFIX}.hard_confidence_max"
            )
        extension = _string(
            _read(source, "image_extension"),
            f"{CONFIG_PREFIX}.image_extension",
        ).casefold()
        if not extension.startswith("."):
            extension = f".{extension}"
        if extension not in _SUPPORTED_OUTPUT_EXTENSIONS:
            raise ValueError(f"Unsupported data miner image extension: {extension}")
        jpeg_quality = _positive_integer(
            _read(source, "jpeg_quality"),
            f"{CONFIG_PREFIX}.jpeg_quality",
        )
        if jpeg_quality > 100:
            raise ValueError(f"{CONFIG_PREFIX}.jpeg_quality cannot exceed 100")
        return cls(
            project_root=_relative_path(
                _read(source, "project_root"),
                f"{CONFIG_PREFIX}.project_root",
                allow_dot=True,
            ),
            output_dir=_relative_path(
                _read(source, "output_dir"),
                f"{CONFIG_PREFIX}.output_dir",
            ),
            frame_width=_positive_integer(
                _read(source, "frame_width"),
                f"{CONFIG_PREFIX}.frame_width",
            ),
            frame_height=_positive_integer(
                _read(source, "frame_height"),
                f"{CONFIG_PREFIX}.frame_height",
            ),
            histogram_bins=_positive_integer(
                _read(source, "histogram_bins"),
                f"{CONFIG_PREFIX}.histogram_bins",
            ),
            redundancy_threshold=_probability(
                _read(source, "redundancy_threshold"),
                f"{CONFIG_PREFIX}.redundancy_threshold",
            ),
            hard_confidence_min=hard_min,
            hard_confidence_max=hard_max,
            image_extension=extension,
            jpeg_quality=jpeg_quality,
            default_prefix=_string(
                _read(source, "default_prefix"),
                f"{CONFIG_PREFIX}.default_prefix",
            ),
            max_prefix_length=_positive_integer(
                _read(source, "max_prefix_length"),
                f"{CONFIG_PREFIX}.max_prefix_length",
            ),
        )


__all__ = [
    "CONFIG_PREFIX",
    "DataMinerSettings",
]
