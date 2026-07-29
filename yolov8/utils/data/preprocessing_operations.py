"""Validated built-in image operations for the preprocessing pipeline."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Callable

import cv2
import numpy as np

from yolov8.utils.data.preprocessing_pipeline_config import (
    PreprocessingPipelineSettings,
)


_INTERPOLATION_FLAGS = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
    "lanczos4": cv2.INTER_LANCZOS4,
}


def _positive_integer(value: Any, name: str, *, odd: bool = False) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if not math.isfinite(number) or not number.is_integer() or number <= 0:
        raise ValueError(f"{name} must be a positive integer")
    result = int(number)
    if odd and result % 2 == 0:
        raise ValueError(f"{name} must be odd")
    return result


def _finite_float(
    value: Any,
    name: str,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    if positive and number <= 0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and number < 0:
        raise ValueError(f"{name} must be non-negative")
    return number


def _vector(value: Sequence[float], channels: int, name: str) -> np.ndarray:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a number sequence")
    try:
        vector = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a number sequence") from exc
    if vector.ndim != 1 or vector.size not in {1, channels}:
        raise ValueError(f"{name} must contain one value or {channels} channel values")
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain finite values")
    return vector.reshape((1, 1, vector.size)) if channels > 1 else vector


def _cast_like(values: np.ndarray, image: np.ndarray) -> np.ndarray:
    if np.issubdtype(image.dtype, np.integer):
        limits = np.iinfo(image.dtype)
        values = np.clip(values, limits.min, limits.max)
    return values.astype(image.dtype)


class BuiltinPreprocessingOperations:
    """Provide deterministic, validated OpenCV operations."""

    def __init__(self, settings: PreprocessingPipelineSettings) -> None:
        self.settings = settings

    def functions(self) -> dict[str, Callable[..., np.ndarray]]:
        return {
            "resize": self.resize,
            "normalize": self.normalize,
            "grayscale": self.grayscale,
            "blur": self.blur,
            "sharpen": self.sharpen,
            "brightness": self.adjust_brightness,
            "contrast": self.adjust_contrast,
            "crop": self.crop,
            "flip": self.flip,
            "rotate": self.rotate,
        }

    def resize(
        self,
        image: np.ndarray,
        width: int | None = None,
        height: int | None = None,
        interpolation: str | None = None,
        **_kwargs: Any,
    ) -> np.ndarray:
        width_value = _positive_integer(
            self.settings.resize_width if width is None else width,
            "width",
        )
        height_value = _positive_integer(
            self.settings.resize_height if height is None else height,
            "height",
        )
        method = (
            self.settings.resize_interpolation
            if interpolation is None
            else str(interpolation).strip().casefold()
        )
        if method not in _INTERPOLATION_FLAGS:
            raise ValueError(f"unsupported resize interpolation: {interpolation}")
        return cv2.resize(
            image,
            (width_value, height_value),
            interpolation=_INTERPOLATION_FLAGS[method],
        )

    def normalize(
        self,
        image: np.ndarray,
        mean: Sequence[float] | None = None,
        std: Sequence[float] | None = None,
        scale: float | None = None,
        **_kwargs: Any,
    ) -> np.ndarray:
        channels = image.shape[2] if image.ndim == 3 else 1
        mean_values = _vector(
            self.settings.normalize_mean if mean is None else mean,
            channels,
            "mean",
        )
        std_values = _vector(
            self.settings.normalize_std if std is None else std,
            channels,
            "std",
        )
        if np.any(std_values == 0):
            raise ValueError("std must not contain zero")
        scale_value = _finite_float(
            self.settings.normalize_scale if scale is None else scale,
            "scale",
            positive=True,
        )
        normalized = image.astype(np.float32) / scale_value
        if image.ndim == 2:
            return (normalized - float(mean_values[0])) / float(std_values[0])
        return (normalized - mean_values) / std_values

    @staticmethod
    def grayscale(image: np.ndarray, **_kwargs: Any) -> np.ndarray:
        if image.ndim == 2:
            return image.copy()
        channels = image.shape[2]
        if channels == 1:
            return image[:, :, 0].copy()
        if channels == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if channels == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        raise ValueError(f"unsupported channel count for grayscale: {channels}")

    def blur(
        self,
        image: np.ndarray,
        kernel_size: int | None = None,
        **_kwargs: Any,
    ) -> np.ndarray:
        size = _positive_integer(
            self.settings.blur_kernel_size if kernel_size is None else kernel_size,
            "kernel_size",
            odd=True,
        )
        return cv2.GaussianBlur(image, (size, size), 0)

    def sharpen(
        self,
        image: np.ndarray,
        kernel: Sequence[Sequence[float]] | None = None,
        **_kwargs: Any,
    ) -> np.ndarray:
        values = self.settings.sharpen_kernel if kernel is None else kernel
        kernel_array = np.asarray(values, dtype=np.float32)
        if (
            kernel_array.ndim != 2
            or kernel_array.shape[0] != kernel_array.shape[1]
            or kernel_array.shape[0] % 2 == 0
        ):
            raise ValueError("sharpen kernel must be an odd square matrix")
        if not np.isfinite(kernel_array).all():
            raise ValueError("sharpen kernel must contain finite values")
        return cv2.filter2D(image, -1, kernel_array)

    def adjust_brightness(
        self,
        image: np.ndarray,
        factor: float | None = None,
        **_kwargs: Any,
    ) -> np.ndarray:
        value = _finite_float(
            self.settings.brightness_factor if factor is None else factor,
            "factor",
            nonnegative=True,
        )
        offset = (value - 1.0) * self.settings.brightness_offset_scale
        return _cast_like(image.astype(np.float32) + offset, image)

    def adjust_contrast(
        self,
        image: np.ndarray,
        factor: float | None = None,
        **_kwargs: Any,
    ) -> np.ndarray:
        value = _finite_float(
            self.settings.contrast_factor if factor is None else factor,
            "factor",
            nonnegative=True,
        )
        return _cast_like(image.astype(np.float32) * value, image)

    @staticmethod
    def crop(
        image: np.ndarray,
        x: int = 0,
        y: int = 0,
        width: int | None = None,
        height: int | None = None,
        **_kwargs: Any,
    ) -> np.ndarray:
        x_value = int(x)
        y_value = int(y)
        if isinstance(x, bool) or isinstance(y, bool) or x_value != x or y_value != y:
            raise ValueError("crop coordinates must be integers")
        image_height, image_width = image.shape[:2]
        if x_value < 0 or y_value < 0 or x_value >= image_width or y_value >= image_height:
            raise ValueError("crop origin is outside the image")
        width_value = image_width - x_value if width is None else _positive_integer(width, "width")
        height_value = (
            image_height - y_value if height is None else _positive_integer(height, "height")
        )
        if x_value + width_value > image_width or y_value + height_value > image_height:
            raise ValueError("crop rectangle exceeds image bounds")
        return image[
            y_value : y_value + height_value,
            x_value : x_value + width_value,
        ].copy()

    @staticmethod
    def flip(
        image: np.ndarray,
        direction: str = "horizontal",
        **_kwargs: Any,
    ) -> np.ndarray:
        directions = {"horizontal": 1, "vertical": 0, "both": -1}
        normalized = str(direction).strip().casefold()
        if normalized not in directions:
            raise ValueError("flip direction must be horizontal, vertical, or both")
        return cv2.flip(image, directions[normalized])

    def rotate(
        self,
        image: np.ndarray,
        angle: float | None = None,
        scale: float | None = None,
        **_kwargs: Any,
    ) -> np.ndarray:
        angle_value = _finite_float(
            self.settings.rotation_angle_degrees if angle is None else angle,
            "angle",
        )
        scale_value = _finite_float(
            self.settings.rotation_scale if scale is None else scale,
            "scale",
            positive=True,
        )
        height, width = image.shape[:2]
        center = (width / 2.0, height / 2.0)
        matrix = cv2.getRotationMatrix2D(center, angle_value, scale_value)
        return cv2.warpAffine(
            image,
            matrix,
            (width, height),
            flags=_INTERPOLATION_FLAGS[self.settings.resize_interpolation],
        )


__all__ = ["BuiltinPreprocessingOperations"]
