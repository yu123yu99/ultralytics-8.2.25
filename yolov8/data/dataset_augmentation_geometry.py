"""Validated YOLO detection geometry used by dataset augmentation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from yolov8.data.dataset_augmentation_config import DatasetAugmentationSettings


@dataclass(frozen=True)
class YoloBox:
    class_id: int
    center_x: float
    center_y: float
    width: float
    height: float


def parse_yolo_boxes(
    labels_raw: str,
    *,
    fail_on_invalid: bool = True,
) -> tuple[YoloBox, ...]:
    boxes: list[YoloBox] = []
    for line_number, line in enumerate(labels_raw.splitlines(), start=1):
        parts = line.strip().split()
        if not parts:
            continue
        try:
            if len(parts) != 5:
                raise ValueError("expected exactly five columns")
            class_id = int(parts[0])
            values = tuple(float(value) for value in parts[1:])
            if class_id < 0 or not all(math.isfinite(value) for value in values):
                raise ValueError("class and coordinates must be finite and non-negative")
            center_x, center_y, width, height = values
            if not (
                0.0 <= center_x <= 1.0
                and 0.0 <= center_y <= 1.0
                and 0.0 < width <= 1.0
                and 0.0 < height <= 1.0
            ):
                raise ValueError("normalized coordinates are outside their valid range")
        except (TypeError, ValueError) as exc:
            if fail_on_invalid:
                raise ValueError(
                    f"Invalid YOLO detection label at line {line_number}: {exc}"
                ) from exc
            continue
        boxes.append(YoloBox(class_id, center_x, center_y, width, height))
    return tuple(boxes)


def format_yolo_boxes(boxes: tuple[YoloBox, ...] | list[YoloBox]) -> str:
    if not boxes:
        return ""
    return "".join(
        f"{box.class_id} {box.center_x:.6f} {box.center_y:.6f} "
        f"{box.width:.6f} {box.height:.6f}\n"
        for box in boxes
    )


def flip_boxes(boxes: tuple[YoloBox, ...], axis: str) -> tuple[YoloBox, ...]:
    if axis not in {"h", "v"}:
        raise ValueError(f"Unsupported label flip axis: {axis}")
    return tuple(
        YoloBox(
            box.class_id,
            1.0 - box.center_x if axis == "h" else box.center_x,
            1.0 - box.center_y if axis == "v" else box.center_y,
            box.width,
            box.height,
        )
        for box in boxes
    )


def transform_boxes(
    boxes: tuple[YoloBox, ...],
    matrix: np.ndarray,
    source_width: int,
    source_height: int,
    output_width: int,
    output_height: int,
    min_box_size: float,
) -> tuple[YoloBox, ...]:
    transformed: list[YoloBox] = []
    for box in boxes:
        center_x = box.center_x * source_width
        center_y = box.center_y * source_height
        half_width = box.width * source_width / 2.0
        half_height = box.height * source_height / 2.0
        corners = np.asarray(
            [
                [center_x - half_width, center_y - half_height, 1.0],
                [center_x + half_width, center_y - half_height, 1.0],
                [center_x + half_width, center_y + half_height, 1.0],
                [center_x - half_width, center_y + half_height, 1.0],
            ],
            dtype=np.float64,
        )
        mapped = (matrix @ corners.T).T
        x_min = float(np.clip(mapped[:, 0].min(), 0.0, output_width))
        y_min = float(np.clip(mapped[:, 1].min(), 0.0, output_height))
        x_max = float(np.clip(mapped[:, 0].max(), 0.0, output_width))
        y_max = float(np.clip(mapped[:, 1].max(), 0.0, output_height))
        width = (x_max - x_min) / output_width
        height = (y_max - y_min) / output_height
        if width <= min_box_size or height <= min_box_size:
            continue
        transformed.append(
            YoloBox(
                box.class_id,
                ((x_min + x_max) / 2.0) / output_width,
                ((y_min + y_max) / 2.0) / output_height,
                width,
                height,
            )
        )
    return tuple(transformed)


def flip_yolo_labels(labels_raw: str, axis: str) -> str:
    """Flip validated YOLO detection boxes on one normalized axis."""
    return format_yolo_boxes(flip_boxes(parse_yolo_boxes(labels_raw), axis))


def rotate_yolo_image_and_labels(
    image: np.ndarray,
    labels_raw: str,
    angle: float,
    *,
    min_box_size: float,
) -> tuple[np.ndarray, str]:
    """Rotate an image and return enclosing axis-aligned detection boxes."""
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        borderMode=cv2.BORDER_REFLECT_101,
    )
    boxes = transform_boxes(
        parse_yolo_boxes(labels_raw),
        matrix,
        width,
        height,
        width,
        height,
        min_box_size,
    )
    return rotated, format_yolo_boxes(boxes).rstrip("\n")


def compose_mosaic(
    entries: list[tuple[np.ndarray, tuple[YoloBox, ...]]],
    width: int,
    height: int,
) -> tuple[np.ndarray, tuple[YoloBox, ...]]:
    if len(entries) != 4:
        raise ValueError("YOLO mosaic requires exactly four image entries")
    half_width = width // 2
    half_height = height // 2
    if half_width < 1 or half_height < 1:
        raise ValueError("Mosaic input dimensions are too small")
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    placements = (
        (0, 0, half_width, half_height),
        (half_width, 0, width - half_width, half_height),
        (0, half_height, half_width, height - half_height),
        (half_width, half_height, width - half_width, height - half_height),
    )
    output_boxes: list[YoloBox] = []
    for (source, boxes), (offset_x, offset_y, cell_width, cell_height) in zip(
        entries, placements, strict=True
    ):
        canvas[
            offset_y : offset_y + cell_height,
            offset_x : offset_x + cell_width,
        ] = cv2.resize(source, (cell_width, cell_height))
        for box in boxes:
            output_boxes.append(
                YoloBox(
                    box.class_id,
                    (box.center_x * cell_width + offset_x) / width,
                    (box.center_y * cell_height + offset_y) / height,
                    box.width * cell_width / width,
                    box.height * cell_height / height,
                )
            )
    return canvas, tuple(output_boxes)


def make_yolo_mosaic(
    image_paths: list[Path],
    labels_dir: Path,
    width: int,
    height: int,
    *,
    cfg: Any = None,
) -> tuple[np.ndarray | None, str]:
    """Compatibility helper backed by the validated detection mosaic transform."""
    settings = DatasetAugmentationSettings.from_config(cfg)
    if len(image_paths) != settings.mosaic_sample_count:
        raise ValueError(
            f"YOLO mosaic requires {settings.mosaic_sample_count} image paths"
        )
    entries: list[tuple[np.ndarray, tuple[YoloBox, ...]]] = []
    for image_path in image_paths:
        payload = image_path.read_bytes()
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return None, ""
        label_path = labels_dir / image_path.with_suffix(
            settings.label_extension
        ).name
        labels_raw = label_path.read_text(encoding="utf-8") if label_path.exists() else ""
        entries.append(
            (
                image,
                parse_yolo_boxes(
                    labels_raw,
                    fail_on_invalid=settings.fail_on_invalid_labels,
                ),
            )
        )
    mosaic, boxes = compose_mosaic(entries, width, height)
    return mosaic, format_yolo_boxes(boxes).rstrip("\n")


__all__ = [
    "YoloBox",
    "compose_mosaic",
    "flip_boxes",
    "flip_yolo_labels",
    "format_yolo_boxes",
    "make_yolo_mosaic",
    "parse_yolo_boxes",
    "rotate_yolo_image_and_labels",
    "transform_boxes",
]
