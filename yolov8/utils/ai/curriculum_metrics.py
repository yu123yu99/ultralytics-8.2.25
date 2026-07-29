"""YOLO annotation parsing and evidence-based sample difficulty metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .curriculum_config import CurriculumSettings


@dataclass(frozen=True)
class YoloObject:
    """Normalized bounding box parsed from a detection or polygon label."""

    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        half_width = self.width / 2.0
        half_height = self.height / 2.0
        return (
            self.x_center - half_width,
            self.y_center - half_height,
            self.x_center + half_width,
            self.y_center + half_height,
        )

    def as_tuple(self) -> tuple[int, float, float, float, float]:
        return (
            self.class_id,
            self.x_center,
            self.y_center,
            self.width,
            self.height,
        )


def _finite_float(value: str, field: str, line_number: int) -> float:
    try:
        normalized = float(value)
    except ValueError as exc:
        raise ValueError(f"第 {line_number} 行 {field} 不是数值") from exc
    if not math.isfinite(normalized):
        raise ValueError(f"第 {line_number} 行 {field} 不是有限数值")
    return normalized


def _class_id(value: str, line_number: int) -> int:
    normalized = _finite_float(value, "class_id", line_number)
    if normalized < 0 or not normalized.is_integer():
        raise ValueError(f"第 {line_number} 行 class_id 必须是非负整数")
    return int(normalized)


def _validate_box(box: YoloObject, line_number: int) -> YoloObject:
    values = (box.x_center, box.y_center, box.width, box.height)
    if any(not math.isfinite(value) for value in values):
        raise ValueError(f"第 {line_number} 行边界框包含非有限数值")
    if not 0.0 <= box.x_center <= 1.0 or not 0.0 <= box.y_center <= 1.0:
        raise ValueError(f"第 {line_number} 行中心坐标必须位于 [0, 1]")
    if not 0.0 < box.width <= 1.0 or not 0.0 < box.height <= 1.0:
        raise ValueError(f"第 {line_number} 行宽高必须位于 (0, 1]")
    tolerance = 1e-9
    x1, y1, x2, y2 = box.bounds
    if x1 < -tolerance or y1 < -tolerance or x2 > 1.0 + tolerance or y2 > 1.0 + tolerance:
        raise ValueError(f"第 {line_number} 行边界框超出归一化图像范围")
    return box


def _parse_polygon(parts: list[str], class_id: int, line_number: int) -> YoloObject:
    coordinate_count = len(parts) - 1
    if coordinate_count < 6 or coordinate_count % 2:
        raise ValueError(f"第 {line_number} 行既不是检测框也不是有效多边形")
    coordinates = [
        _finite_float(value, "polygon_coordinate", line_number)
        for value in parts[1:]
    ]
    if any(value < 0.0 or value > 1.0 for value in coordinates):
        raise ValueError(f"第 {line_number} 行多边形坐标必须位于 [0, 1]")
    xs = coordinates[0::2]
    ys = coordinates[1::2]
    width = max(xs) - min(xs)
    height = max(ys) - min(ys)
    return _validate_box(
        YoloObject(
            class_id=class_id,
            x_center=(min(xs) + max(xs)) / 2.0,
            y_center=(min(ys) + max(ys)) / 2.0,
            width=width,
            height=height,
        ),
        line_number,
    )


def parse_yolo_label(label_file: Path) -> list[YoloObject]:
    """Parse a complete YOLO detection/polygon label or fail the sample."""

    objects: list[YoloObject] = []
    with label_file.open("r", encoding="utf-8-sig") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            parts = raw_line.strip().split()
            if not parts:
                continue
            class_id = _class_id(parts[0], line_number)
            if len(parts) == 5:
                box = YoloObject(
                    class_id=class_id,
                    x_center=_finite_float(parts[1], "x_center", line_number),
                    y_center=_finite_float(parts[2], "y_center", line_number),
                    width=_finite_float(parts[3], "width", line_number),
                    height=_finite_float(parts[4], "height", line_number),
                )
                objects.append(_validate_box(box, line_number))
            else:
                objects.append(_parse_polygon(parts, class_id, line_number))
    if not objects:
        raise ValueError("标签文件不包含有效目标")
    return objects


def _intersection_area(left: YoloObject, right: YoloObject) -> float:
    left_x1, left_y1, left_x2, left_y2 = left.bounds
    right_x1, right_y1, right_x2, right_y2 = right.bounds
    width = max(0.0, min(left_x2, right_x2) - max(left_x1, right_x1))
    height = max(0.0, min(left_y2, right_y2) - max(left_y1, right_y1))
    return width * height


def estimate_occlusion(objects: list[YoloObject]) -> float:
    """Estimate per-object occlusion using overlap over the smaller box."""

    if len(objects) < 2:
        return 0.0
    maximum_overlaps = [0.0] * len(objects)
    for left_index, left in enumerate(objects):
        for right_index in range(left_index + 1, len(objects)):
            right = objects[right_index]
            intersection = _intersection_area(left, right)
            denominator = min(left.area, right.area)
            overlap = intersection / denominator if denominator > 0.0 else 0.0
            maximum_overlaps[left_index] = max(maximum_overlaps[left_index], overlap)
            maximum_overlaps[right_index] = max(maximum_overlaps[right_index], overlap)
    return float(np.clip(np.mean(maximum_overlaps), 0.0, 1.0))


def _rectangle_union_area(objects: list[YoloObject]) -> float:
    x_edges = sorted({edge for obj in objects for edge in (obj.bounds[0], obj.bounds[2])})
    union_area = 0.0
    for left, right in zip(x_edges, x_edges[1:]):
        if right <= left:
            continue
        intervals = []
        for obj in objects:
            x1, y1, x2, y2 = obj.bounds
            if x1 < right and x2 > left:
                intervals.append((y1, y2))
        if not intervals:
            continue
        intervals.sort()
        covered_y = 0.0
        start, end = intervals[0]
        for interval_start, interval_end in intervals[1:]:
            if interval_start <= end:
                end = max(end, interval_end)
            else:
                covered_y += end - start
                start, end = interval_start, interval_end
        covered_y += end - start
        union_area += (right - left) * covered_y
    return float(np.clip(union_area, 0.0, 1.0))


class DifficultyScorer:
    """Calculate normalized and independently meaningful difficulty factors."""

    def __init__(self, settings: CurriculumSettings) -> None:
        self.settings = settings

    def estimate_image_complexity(self, image: np.ndarray) -> float:
        if not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("图像数组为空")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(
            gray,
            self.settings.canny_low_threshold,
            self.settings.canny_high_threshold,
        )
        edge_density = float(np.count_nonzero(edges) / edges.size)
        texture_score = min(
            float(np.var(gray)) / self.settings.texture_variance_reference,
            1.0,
        )
        complexity = (
            edge_density * self.settings.edge_complexity_weight
            + texture_score * self.settings.texture_complexity_weight
        )
        return float(np.clip(complexity, 0.0, 1.0))

    def calculate(
        self,
        image: np.ndarray,
        objects: list[YoloObject],
    ) -> tuple[float, dict[str, float]]:
        if not objects:
            raise ValueError("难度计算至少需要一个目标")
        object_count = len(objects)
        average_area = float(np.mean([obj.area for obj in objects]))
        occupied_area = _rectangle_union_area(objects)
        factors = {
            "object_count": min(
                object_count / self.settings.object_count_reference,
                1.0,
            ),
            "object_size": 1.0
            - min(average_area / self.settings.object_area_reference, 1.0),
            "object_density": min(
                occupied_area / self.settings.object_density_reference,
                1.0,
            ),
            "occlusion": estimate_occlusion(objects),
            "image_complexity": self.estimate_image_complexity(image),
            "class_diversity": min(
                len({obj.class_id for obj in objects})
                / self.settings.class_diversity_reference,
                1.0,
            ),
        }
        score = sum(
            factors[name] * self.settings.weights[name]
            for name in self.settings.weights
        )
        return float(np.clip(score, 0.0, 1.0)), factors


__all__ = [
    "DifficultyScorer",
    "YoloObject",
    "estimate_occlusion",
    "parse_yolo_label",
]
