"""Reproducible image and detection-box transformations for augmentation."""

from __future__ import annotations

import random
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Mapping

import cv2
import numpy as np

from yolov8.data.dataset_augmentation_config import DatasetAugmentationSettings
from yolov8.data.dataset_augmentation_geometry import (
    YoloBox,
    compose_mosaic,
    flip_boxes,
    transform_boxes,
)
from yolov8.utils.data.augmentation_pipeline import (
    FlipStrategy,
    create_augmentation_pipeline,
)


ADVANCED_OPERATIONS = frozenset(
    {
        "flip_h",
        "flip_v",
        "rotate",
        "bright",
        "hsv",
        "noise",
        "blur",
        "scale",
        "cutout",
        "mosaic",
    }
)


def normalize_operations(
    operations: Mapping[str, Any] | None,
) -> dict[str, bool] | None:
    if operations is None:
        return None
    unknown = set(operations) - ADVANCED_OPERATIONS
    if unknown:
        raise ValueError(f"Unsupported augmentation operations: {sorted(unknown)}")
    return {
        name: bool(operations.get(name, False))
        for name in sorted(ADVANCED_OPERATIONS)
    }


@contextmanager
def _seeded_random(seed: int) -> Iterator[None]:
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


class DatasetAugmentationTransformer:
    """Apply one configured, reproducible transform sequence."""

    def __init__(
        self,
        settings: DatasetAugmentationSettings,
        operations: Mapping[str, Any] | None,
        legacy_config: dict[str, Any] | None,
        logger: Any,
        read_image: Callable[[Any], np.ndarray],
    ) -> None:
        self.settings = settings
        self.operations = normalize_operations(operations)
        self.pipeline = create_augmentation_pipeline(
            config=(legacy_config if operations is None else {"strategies": []}),
            logger=logger,
        )
        self.read_image = read_image

    def apply_legacy(
        self,
        image: np.ndarray,
        boxes: tuple[YoloBox, ...],
        seed: int,
    ) -> tuple[np.ndarray, tuple[YoloBox, ...]]:
        augmented = image.copy()
        transformed = boxes
        with _seeded_random(seed):
            for strategy in self.pipeline.pipeline:
                if isinstance(strategy, FlipStrategy):
                    if random.random() < self.settings.flip_h_probability:
                        augmented = cv2.flip(augmented, 1)
                        transformed = flip_boxes(transformed, "h")
                    continue
                augmented = strategy.apply(augmented)
        return augmented, transformed

    def _mosaic(
        self,
        current: Any,
        samples: list[Any],
        width: int,
        height: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, tuple[YoloBox, ...]]:
        if len(samples) < self.settings.mosaic_sample_count:
            return self.read_image(current), current.boxes
        candidates = [sample for sample in samples if sample is not current]
        picked_indices = rng.choice(
            len(candidates),
            size=self.settings.mosaic_sample_count - 1,
            replace=len(candidates) < self.settings.mosaic_sample_count - 1,
        )
        picked = [current, *(candidates[int(index)] for index in picked_indices)]
        entries = [(self.read_image(sample), sample.boxes) for sample in picked]
        return compose_mosaic(entries, width, height)

    def _scale(
        self,
        image: np.ndarray,
        boxes: tuple[YoloBox, ...],
        scale: float,
    ) -> tuple[np.ndarray, tuple[YoloBox, ...]]:
        height, width = image.shape[:2]
        resized_width = max(1, int(round(width * scale)))
        resized_height = max(1, int(round(height * scale)))
        resized = cv2.resize(image, (resized_width, resized_height))
        output = np.zeros_like(image)
        if resized_width <= width:
            source_x = 0
            target_x = (width - resized_width) // 2
            copy_width = resized_width
        else:
            source_x = (resized_width - width) // 2
            target_x = 0
            copy_width = width
        if resized_height <= height:
            source_y = 0
            target_y = (height - resized_height) // 2
            copy_height = resized_height
        else:
            source_y = (resized_height - height) // 2
            target_y = 0
            copy_height = height
        output[
            target_y : target_y + copy_height,
            target_x : target_x + copy_width,
        ] = resized[
            source_y : source_y + copy_height,
            source_x : source_x + copy_width,
        ]
        matrix = np.asarray(
            [
                [resized_width / width, 0.0, (width - resized_width) / 2.0],
                [0.0, resized_height / height, (height - resized_height) / 2.0],
            ],
            dtype=np.float64,
        )
        return output, transform_boxes(
            boxes,
            matrix,
            width,
            height,
            width,
            height,
            self.settings.min_box_size,
        )

    def apply(
        self,
        sample: Any,
        samples: list[Any],
        seed: int,
    ) -> tuple[np.ndarray, tuple[YoloBox, ...]]:
        if self.operations is None:
            return self.apply_legacy(self.read_image(sample), sample.boxes, seed)
        rng = np.random.default_rng(seed)
        image = self.read_image(sample)
        boxes = sample.boxes
        height, width = image.shape[:2]
        if self.operations["mosaic"]:
            image, boxes = self._mosaic(sample, samples, width, height, rng)
        if self.operations["flip_h"] and rng.random() < self.settings.flip_h_probability:
            image = cv2.flip(image, 1)
            boxes = flip_boxes(boxes, "h")
        if self.operations["flip_v"] and rng.random() < self.settings.flip_v_probability:
            image = cv2.flip(image, 0)
            boxes = flip_boxes(boxes, "v")
        if self.operations["rotate"]:
            angle = float(
                rng.uniform(
                    -self.settings.rotate_max_degrees,
                    self.settings.rotate_max_degrees,
                )
            )
            height, width = image.shape[:2]
            matrix = cv2.getRotationMatrix2D(
                (width / 2.0, height / 2.0), angle, 1.0
            )
            image = cv2.warpAffine(
                image,
                matrix,
                (width, height),
                borderMode=cv2.BORDER_REFLECT_101,
            )
            boxes = transform_boxes(
                boxes,
                matrix,
                width,
                height,
                width,
                height,
                self.settings.min_box_size,
            )
        if self.operations["bright"]:
            alpha = float(
                rng.uniform(
                    self.settings.brightness_alpha_min,
                    self.settings.brightness_alpha_max,
                )
            )
            beta = int(
                rng.integers(
                    -self.settings.brightness_beta,
                    self.settings.brightness_beta + 1,
                )
            )
            image = np.clip(
                image.astype(np.float32) * alpha + beta, 0, 255
            ).astype(np.uint8)
        if self.operations["hsv"]:
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 0] = (
                hsv[:, :, 0]
                + rng.uniform(
                    -self.settings.hsv_hue_delta, self.settings.hsv_hue_delta
                )
            ) % 180
            hsv[:, :, 1] = np.clip(
                hsv[:, :, 1]
                * rng.uniform(
                    self.settings.hsv_scale_min, self.settings.hsv_scale_max
                ),
                0,
                255,
            )
            hsv[:, :, 2] = np.clip(
                hsv[:, :, 2]
                * rng.uniform(
                    self.settings.hsv_scale_min, self.settings.hsv_scale_max
                ),
                0,
                255,
            )
            image = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        if self.operations["noise"] and self.settings.noise_stddev > 0:
            noise = rng.normal(0.0, self.settings.noise_stddev, image.shape)
            image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(
                np.uint8
            )
        if self.operations["blur"] and rng.random() < self.settings.blur_probability:
            image = self._blur(image, rng)
        if self.operations["scale"]:
            image, boxes = self._scale(
                image,
                boxes,
                float(
                    rng.uniform(self.settings.scale_min, self.settings.scale_max)
                ),
            )
        if self.operations["cutout"]:
            self._cutout(image, rng)
        return image, boxes

    def _blur(
        self,
        image: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        blur_kind = int(rng.integers(0, 3))
        kernel_size = int(rng.choice(self.settings.blur_kernels))
        if blur_kind == 0:
            return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        if blur_kind == 1:
            return cv2.medianBlur(image, kernel_size)
        degree = int(
            rng.integers(
                self.settings.motion_blur_min,
                self.settings.motion_blur_max + 1,
            )
        )
        kernel = np.zeros((degree, degree), dtype=np.float32)
        kernel[degree // 2, :] = 1.0 / degree
        angle = float(rng.uniform(0.0, 360.0))
        rotation = cv2.getRotationMatrix2D(
            (degree / 2.0, degree / 2.0), angle, 1.0
        )
        kernel = cv2.warpAffine(kernel, rotation, (degree, degree))
        total = float(kernel.sum())
        if total > 0:
            kernel /= total
        return cv2.filter2D(image, -1, kernel)

    def _cutout(self, image: np.ndarray, rng: np.random.Generator) -> None:
        height, width = image.shape[:2]
        count = int(
            rng.integers(
                self.settings.cutout_count_min,
                self.settings.cutout_count_max + 1,
            )
        )
        for _ in range(count):
            cut_width = max(
                1,
                min(
                    width,
                    int(
                        round(
                            width
                            * rng.uniform(
                                self.settings.cutout_fraction_min,
                                self.settings.cutout_fraction_max,
                            )
                        )
                    ),
                ),
            )
            cut_height = max(
                1,
                min(
                    height,
                    int(
                        round(
                            height
                            * rng.uniform(
                                self.settings.cutout_fraction_min,
                                self.settings.cutout_fraction_max,
                            )
                        )
                    ),
                ),
            )
            start_x = int(rng.integers(0, width - cut_width + 1))
            start_y = int(rng.integers(0, height - cut_height + 1))
            image[
                start_y : start_y + cut_height,
                start_x : start_x + cut_width,
            ] = 0


__all__ = [
    "ADVANCED_OPERATIONS",
    "DatasetAugmentationTransformer",
    "normalize_operations",
]
