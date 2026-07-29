"""Validated configuration for persistent hard-example mining."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any


CONFIG_PREFIX = "hard_example_mining"
_MISSING = object()
_SUPPORTED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})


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
            raise TypeError("Hard-example mining config must provide get()")
        try:
            value = getter(key, _MISSING)
        except TypeError:
            value = getter(key, default=_MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"Missing hard-example mining config: {key}")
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


def _positive_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive finite number") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _probability(value: Any, name: str, *, allow_zero: bool = True) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite probability")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite probability") from exc
    lower_valid = number >= 0.0 if allow_zero else number > 0.0
    if not math.isfinite(number) or not lower_valid or number > 1.0:
        raise ValueError(f"{name} must be a finite probability")
    return number


@dataclass(frozen=True, slots=True)
class HardExampleMiningSettings:
    project_root: str
    root_dir: str
    confidence_min: float
    confidence_max: float
    max_samples_per_run: int
    max_storage_mb: float
    min_free_disk_ratio: float
    image_extension: str
    jpeg_quality: int

    @classmethod
    def from_config(cls, config: Any = None) -> "HardExampleMiningSettings":
        source = _source(config)
        confidence_min = _probability(
            _read(source, "confidence_min"),
            f"{CONFIG_PREFIX}.confidence_min",
        )
        confidence_max = _probability(
            _read(source, "confidence_max"),
            f"{CONFIG_PREFIX}.confidence_max",
        )
        if confidence_min > confidence_max:
            raise ValueError(
                f"{CONFIG_PREFIX}.confidence_min cannot exceed "
                f"{CONFIG_PREFIX}.confidence_max"
            )
        extension = _string(
            _read(source, "image_extension"),
            f"{CONFIG_PREFIX}.image_extension",
        ).casefold()
        if not extension.startswith("."):
            extension = f".{extension}"
        if extension not in _SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported hard-example image extension: {extension}")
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
            root_dir=_relative_path(
                _read(source, "root_dir"),
                f"{CONFIG_PREFIX}.root_dir",
            ),
            confidence_min=confidence_min,
            confidence_max=confidence_max,
            max_samples_per_run=_positive_integer(
                _read(source, "max_samples_per_run"),
                f"{CONFIG_PREFIX}.max_samples_per_run",
            ),
            max_storage_mb=_positive_number(
                _read(source, "max_storage_mb"),
                f"{CONFIG_PREFIX}.max_storage_mb",
            ),
            min_free_disk_ratio=_probability(
                _read(source, "min_free_disk_ratio"),
                f"{CONFIG_PREFIX}.min_free_disk_ratio",
                allow_zero=False,
            ),
            image_extension=extension,
            jpeg_quality=jpeg_quality,
        )


__all__ = [
    "CONFIG_PREFIX",
    "HardExampleMiningSettings",
]
