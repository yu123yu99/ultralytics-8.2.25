"""Validated configuration for YOLO image preprocessing."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


_MISSING = object()
_OUTPUT_COLOR_ORDERS = frozenset({"bgr", "rgb"})


def _source(config: Any) -> Any:
    if config is not None:
        return config
    from yolov8.utils.config import get_config_manager

    return get_config_manager()


def _read(config: Any, key: str) -> Any:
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
            raise TypeError("YOLO preprocessor config must provide get()")
        try:
            value = getter(key, _MISSING)
        except TypeError:
            value = getter(key, default=_MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"Missing YOLO preprocessor config: {key}")
    return value


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive_integer(value: Any, name: str) -> int:
    number = _finite_number(value, name)
    if not number.is_integer() or number <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(number)


def normalize_target_shape(value: Any, name: str) -> tuple[int, int]:
    """Normalize an integer or a two-item height/width sequence."""

    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer or height/width pair")
    if isinstance(value, (int, float, str)):
        size = _positive_integer(value, name)
        return size, size
    if (
        isinstance(value, (str, bytes, bytearray))
        or not isinstance(value, Sequence)
        or len(value) != 2
    ):
        raise ValueError(f"{name} must be a positive integer or height/width pair")
    return (
        _positive_integer(value[0], f"{name}[0]"),
        _positive_integer(value[1], f"{name}[1]"),
    )


def normalize_fill_color(value: Any, name: str) -> tuple[int, int, int]:
    """Normalize a three-channel integer BGR fill color."""

    if (
        isinstance(value, (str, bytes, bytearray))
        or not isinstance(value, Sequence)
        or len(value) != 3
    ):
        raise ValueError(f"{name} must contain three integer channels")
    channels: list[int] = []
    for index, raw_channel in enumerate(value):
        channel = _finite_number(raw_channel, f"{name}[{index}]")
        if not channel.is_integer() or not 0 <= channel <= 255:
            raise ValueError(f"{name} channels must be integers in [0, 255]")
        channels.append(int(channel))
    return channels[0], channels[1], channels[2]


def _float_triplet(
    value: Any,
    name: str,
    *,
    strictly_positive: bool,
) -> tuple[float, float, float]:
    if (
        isinstance(value, (str, bytes, bytearray))
        or not isinstance(value, Sequence)
        or len(value) != 3
    ):
        raise ValueError(f"{name} must contain three finite values")
    channels = tuple(
        _finite_number(raw_channel, f"{name}[{index}]")
        for index, raw_channel in enumerate(value)
    )
    if strictly_positive and any(channel <= 0 for channel in channels):
        raise ValueError(f"{name} values must be positive")
    return channels


def _boolean(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"{name} must be boolean")


def _output_color_order(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be one of {sorted(_OUTPUT_COLOR_ORDERS)}")
    normalized = value.strip().casefold()
    if normalized not in _OUTPUT_COLOR_ORDERS:
        raise ValueError(f"{name} must be one of {sorted(_OUTPUT_COLOR_ORDERS)}")
    return normalized


@dataclass(frozen=True, slots=True)
class YOLOPreprocessorSettings:
    target_shape: tuple[int, int]
    fill_color: tuple[int, int, int]
    normalize_mean: tuple[float, float, float]
    normalize_std: tuple[float, float, float]
    auto_orient: bool
    auto_pad: bool
    scale_fill: bool
    scale_up: bool
    stride: int
    output_color_order: str

    @classmethod
    def from_config(cls, config: Any = None) -> "YOLOPreprocessorSettings":
        source = _source(config)
        auto_pad = _boolean(
            _read(source, "data_pipeline.preprocess.auto_pad"),
            "data_pipeline.preprocess.auto_pad",
        )
        scale_fill = _boolean(
            _read(source, "data_pipeline.preprocess.scale_fill"),
            "data_pipeline.preprocess.scale_fill",
        )
        if auto_pad and scale_fill:
            raise ValueError(
                "data_pipeline.preprocess.auto_pad and scale_fill cannot both be enabled"
            )
        return cls(
            target_shape=normalize_target_shape(
                _read(source, "training.imgsz"),
                "training.imgsz",
            ),
            fill_color=normalize_fill_color(
                _read(source, "data_pipeline.preprocess.letterbox_fill_color"),
                "data_pipeline.preprocess.letterbox_fill_color",
            ),
            normalize_mean=_float_triplet(
                _read(source, "data_pipeline.preprocess.normalize_mean"),
                "data_pipeline.preprocess.normalize_mean",
                strictly_positive=False,
            ),
            normalize_std=_float_triplet(
                _read(source, "data_pipeline.preprocess.normalize_std"),
                "data_pipeline.preprocess.normalize_std",
                strictly_positive=True,
            ),
            auto_orient=_boolean(
                _read(source, "data_pipeline.preprocess.auto_orient"),
                "data_pipeline.preprocess.auto_orient",
            ),
            auto_pad=auto_pad,
            scale_fill=scale_fill,
            scale_up=_boolean(
                _read(source, "data_pipeline.preprocess.scale_up"),
                "data_pipeline.preprocess.scale_up",
            ),
            stride=_positive_integer(
                _read(source, "data_pipeline.preprocess.stride"),
                "data_pipeline.preprocess.stride",
            ),
            output_color_order=_output_color_order(
                _read(source, "data_pipeline.preprocess.output_color_order"),
                "data_pipeline.preprocess.output_color_order",
            ),
        )


__all__ = [
    "YOLOPreprocessorSettings",
    "normalize_fill_color",
    "normalize_target_shape",
]
