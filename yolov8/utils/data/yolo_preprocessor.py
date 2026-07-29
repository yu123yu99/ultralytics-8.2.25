"""Validated YOLO image preprocessing primitives."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from yolov8.utils.data.yolo_preprocessor_config import (
    YOLOPreprocessorSettings,
    normalize_fill_color,
    normalize_target_shape,
)


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LetterboxTransform:
    """Immutable geometry needed to map boxes through a letterbox operation."""

    original_shape: tuple[int, int]
    target_shape: tuple[int, int]
    resized_shape: tuple[int, int]
    network_shape: tuple[int, int]
    ratio: tuple[float, float]
    pad: tuple[float, float]
    borders: tuple[int, int, int, int]


class YOLOPreprocessor:
    """Prepare BGR images for YOLO inference while preserving transform metadata."""

    def __init__(self, config: Any = None, logger: logging.Logger | None = None) -> None:
        self.settings = YOLOPreprocessorSettings.from_config(config)
        self._config = config
        self.logger = logger if logger is not None else LOGGER

    def letterbox(
        self,
        img: np.ndarray,
        new_shape: int | Sequence[int] | None = None,
        color: Sequence[int] | None = None,
        auto: bool | None = None,
        scaleFill: bool | None = None,
        scaleup: bool | None = None,
        stride: int | None = None,
    ) -> tuple[np.ndarray, tuple[float, float], tuple[float, float]]:
        """Resize with preserved aspect ratio and return image, ratios, and half-padding."""

        image = self._validate_image(img, validate_range=True)
        fill_color = (
            self.settings.fill_color
            if color is None
            else normalize_fill_color(color, "color")
        )
        transform = self.compute_letterbox_transform(
            image.shape[:2],
            new_shape=new_shape,
            auto=auto,
            scaleFill=scaleFill,
            scaleup=scaleup,
            stride=stride,
        )
        resized_h, resized_w = transform.resized_shape
        if image.shape[1] != resized_w or image.shape[0] != resized_h:
            image = cv2.resize(
                image,
                (resized_w, resized_h),
                interpolation=cv2.INTER_LINEAR,
            )
        top, bottom, left, right = transform.borders
        image = cv2.copyMakeBorder(
            image,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=fill_color,
        )
        return image, transform.ratio, transform.pad

    def compute_letterbox_transform(
        self,
        original_shape: Sequence[int],
        new_shape: int | Sequence[int] | None = None,
        *,
        auto: bool | None = None,
        scaleFill: bool | None = None,
        scaleup: bool | None = None,
        stride: int | None = None,
    ) -> LetterboxTransform:
        """Compute letterbox geometry without reading or mutating an image."""

        original_h, original_w = self._normalize_original_shape(original_shape)
        target_h, target_w = (
            self.settings.target_shape
            if new_shape is None
            else normalize_target_shape(new_shape, "new_shape")
        )
        auto_pad = (
            self.settings.auto_pad
            if auto is None
            else self._runtime_boolean(auto, "auto")
        )
        scale_fill = (
            self.settings.scale_fill
            if scaleFill is None
            else self._runtime_boolean(scaleFill, "scaleFill")
        )
        scale_up = (
            self.settings.scale_up
            if scaleup is None
            else self._runtime_boolean(scaleup, "scaleup")
        )
        resolved_stride = (
            self.settings.stride
            if stride is None
            else self._runtime_positive_integer(stride, "stride")
        )
        if auto_pad and scale_fill:
            raise ValueError("auto and scaleFill cannot both be enabled")

        scale = min(target_h / original_h, target_w / original_w)
        if not scale_up:
            scale = min(scale, 1.0)

        if scale_fill:
            resized_w, resized_h = target_w, target_h
        else:
            resized_w = max(1, min(target_w, int(round(original_w * scale))))
            resized_h = max(1, min(target_h, int(round(original_h * scale))))

        pad_w = target_w - resized_w
        pad_h = target_h - resized_h
        if auto_pad:
            pad_w %= resolved_stride
            pad_h %= resolved_stride

        ratio = (resized_w / original_w, resized_h / original_h)
        half_pad_w = pad_w / 2.0
        half_pad_h = pad_h / 2.0
        top = int(round(half_pad_h - 0.1))
        bottom = int(round(half_pad_h + 0.1))
        left = int(round(half_pad_w - 0.1))
        right = int(round(half_pad_w + 0.1))
        return LetterboxTransform(
            original_shape=(original_h, original_w),
            target_shape=(target_h, target_w),
            resized_shape=(resized_h, resized_w),
            network_shape=(
                resized_h + top + bottom,
                resized_w + left + right,
            ),
            ratio=ratio,
            pad=(half_pad_w, half_pad_h),
            borders=(top, bottom, left, right),
        )

    def normalize(self, img: np.ndarray) -> np.ndarray:
        """Normalize a three-channel image from [0, 255] using configured mean/std."""

        image = self._validate_image(img, validate_range=True)
        normalized = image.astype(np.float32) / 255.0
        mean = np.asarray(self.settings.normalize_mean, dtype=np.float32)
        std = np.asarray(self.settings.normalize_std, dtype=np.float32)
        if np.any(mean != 0.0) or np.any(std != 1.0):
            normalized = (normalized - mean) / std
        return normalized

    def to_tensor(self, img: np.ndarray) -> np.ndarray:
        """Convert a finite HWC array to contiguous CHW form."""

        image = self._validate_image(img, validate_range=False)
        return np.ascontiguousarray(image.transpose((2, 0, 1)))

    def process_for_inference(
        self,
        img: np.ndarray | str | Path,
    ) -> dict[str, Any]:
        """Load if needed, letterbox, convert color, normalize, and return CHW metadata."""

        image = self._coerce_image(img)
        original_shape = image.shape[:2]
        transform = self.compute_letterbox_transform(original_shape)
        letterboxed, ratio, pad = self.letterbox(image)
        if self.settings.output_color_order == "rgb":
            letterboxed = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
        normalized = self.normalize(letterboxed)
        processed = self.to_tensor(normalized)
        return {
            "processed": processed,
            "ratio": ratio,
            "pad": pad,
            "original_shape": original_shape,
            "network_shape": letterboxed.shape[:2],
            "color_order": self.settings.output_color_order.upper(),
            "transform": transform,
        }

    def _coerce_image(self, value: np.ndarray | str | Path) -> np.ndarray:
        if isinstance(value, np.ndarray):
            return self._validate_image(value, validate_range=True)
        if not isinstance(value, (str, Path)):
            raise TypeError("img must be a numpy array or image path")
        path = Path(value).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Image path does not exist: {path}")
        if not path.is_file():
            raise IsADirectoryError(f"Image path is not a file: {path}")
        try:
            encoded = np.fromfile(path, dtype=np.uint8)
        except OSError as exc:
            raise OSError(f"Unable to read image file: {path}") from exc
        if encoded.size == 0:
            raise ValueError(f"Image file is empty: {path}")
        flags = cv2.IMREAD_COLOR
        if not self.settings.auto_orient:
            flags |= cv2.IMREAD_IGNORE_ORIENTATION
        try:
            decoded = cv2.imdecode(encoded, flags)
        except cv2.error as exc:
            raise ValueError(f"Unable to decode image file: {path}") from exc
        if decoded is None:
            raise ValueError(f"Unable to decode image file: {path}")
        return self._validate_image(decoded, validate_range=True)

    @staticmethod
    def _validate_image(
        value: Any,
        *,
        validate_range: bool,
    ) -> np.ndarray:
        if not isinstance(value, np.ndarray):
            raise TypeError("Image must be a numpy array")
        if value.ndim != 3 or value.shape[2] != 3:
            raise ValueError(
                f"Image must have shape (height, width, 3), got {value.shape}"
            )
        if value.shape[0] <= 0 or value.shape[1] <= 0 or value.size == 0:
            raise ValueError("Image dimensions must be non-empty")
        if np.issubdtype(value.dtype, np.bool_) or not (
            np.issubdtype(value.dtype, np.integer)
            or np.issubdtype(value.dtype, np.floating)
        ):
            raise TypeError("Image dtype must be a real numeric type")
        if np.issubdtype(value.dtype, np.floating) and not np.isfinite(value).all():
            raise ValueError("Image values must be finite")
        if validate_range:
            minimum = float(value.min())
            maximum = float(value.max())
            if minimum < 0.0 or maximum > 255.0:
                raise ValueError("Image values must stay in [0, 255]")
        return np.ascontiguousarray(value)

    @staticmethod
    def _normalize_original_shape(value: Any) -> tuple[int, int]:
        if (
            isinstance(value, (str, bytes, bytearray))
            or not isinstance(value, Sequence)
            or len(value) != 2
        ):
            raise ValueError("original_shape must be a height/width pair")
        dimensions: list[int] = []
        for raw_dimension in value:
            if (
                isinstance(raw_dimension, bool)
                or not isinstance(raw_dimension, (int, np.integer))
                or int(raw_dimension) <= 0
            ):
                raise ValueError(
                    "original_shape dimensions must be positive integers"
                )
            dimensions.append(int(raw_dimension))
        return dimensions[0], dimensions[1]

    @staticmethod
    def _runtime_boolean(value: Any, name: str) -> bool:
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be boolean")
        return value

    @staticmethod
    def _runtime_positive_integer(value: Any, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
        return value


__all__ = ["LetterboxTransform", "YOLOPreprocessor"]
