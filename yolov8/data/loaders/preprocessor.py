"""Batch-oriented compatibility facade over the validated YOLO preprocessor."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from yolov8.utils.data.yolo_preprocessor import (
    LetterboxTransform,
    YOLOPreprocessor,
)


LOGGER = logging.getLogger(__name__)


class Preprocessor:
    """Return batched YOLO inputs and restore boxes without mutable frame state."""

    def __init__(self, cfg: Any, logger: logging.Logger | None = None) -> None:
        self.logger = logger if logger is not None else LOGGER
        self._backend = YOLOPreprocessor(cfg, logger=self.logger)
        self.settings = self._backend.settings
        target_h, target_w = self.settings.target_shape
        self.img_size: int | tuple[int, int] = (
            target_h if target_h == target_w else (target_h, target_w)
        )

        # Compatibility attributes retained for callers that inspect configuration.
        self._fill_color = self.settings.fill_color
        self._normalize_mean = self.settings.normalize_mean
        self._normalize_std = self.settings.normalize_std
        self._auto_orient = self.settings.auto_orient
        self.logger.info(
            "[Preprocessor] initialized: image_shape=%s fill_color=%s",
            self.settings.target_shape,
            self._fill_color,
        )

    def letterbox(self, image: np.ndarray) -> np.ndarray:
        """Return the configured letterboxed BGR image."""

        processed, _ratio, _pad = self._backend.letterbox(image)
        return processed

    def preprocess_with_metadata(self, image: np.ndarray) -> dict[str, Any]:
        """Return a batch tensor together with immutable transform metadata."""

        result = self._backend.process_for_inference(image)
        return {
            **result,
            "processed": np.ascontiguousarray(
                np.expand_dims(result["processed"], axis=0),
                dtype=np.float32,
            ),
        }

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Return a contiguous float32 tensor shaped (1, C, H, W)."""

        return self.preprocess_with_metadata(image)["processed"]

    def postprocess_coords(
        self,
        boxes: Iterable[Sequence[Any]],
        original_shape: Sequence[int],
        *,
        transform: LetterboxTransform | None = None,
    ) -> list[list[float]]:
        """Restore boxes to the original image using explicit or recomputed geometry."""

        resolved_transform = transform or self._backend.compute_letterbox_transform(
            original_shape
        )
        normalized_shape = self._backend._normalize_original_shape(original_shape)
        if resolved_transform.original_shape != normalized_shape:
            raise ValueError("transform original_shape does not match original_shape")

        if isinstance(boxes, (str, bytes, bytearray)) or not isinstance(
            boxes, Iterable
        ):
            raise TypeError("boxes must be an iterable of coordinate sequences")

        orig_h, orig_w = normalized_shape
        ratio_x, ratio_y = resolved_transform.ratio
        pad_x, pad_y = resolved_transform.pad
        restored: list[list[float]] = []
        for index, box in enumerate(boxes):
            if isinstance(box, (str, bytes, bytearray)):
                raise ValueError(f"boxes[{index}] must be a coordinate sequence")
            try:
                values = [float(value) for value in box]
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"boxes[{index}] must contain numeric values") from exc
            if len(values) < 4:
                raise ValueError(f"boxes[{index}] must contain at least four values")
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"boxes[{index}] values must be finite")

            x1 = (values[0] - pad_x) / ratio_x
            y1 = (values[1] - pad_y) / ratio_y
            x2 = (values[2] - pad_x) / ratio_x
            y2 = (values[3] - pad_y) / ratio_y
            restored.append(
                [
                    max(0.0, min(x1, float(orig_w))),
                    max(0.0, min(y1, float(orig_h))),
                    max(0.0, min(x2, float(orig_w))),
                    max(0.0, min(y2, float(orig_h))),
                    *values[4:],
                ]
            )
        return restored


__all__ = ["Preprocessor"]
