"""Validation for normalized YOLO segmentation annotations."""

from __future__ import annotations

import logging
import math
from typing import Any, Optional

from yolov8.data.validators._label_validation import (
    atomic_write_lines,
    collect_label_files,
    normalize_labels_directory,
)

logger = logging.getLogger(__name__)

MIN_POLYGON_POINTS = 3
_GEOMETRY_EPSILON = 1e-12


def _orientation(
    first: tuple[float, float],
    second: tuple[float, float],
    third: tuple[float, float],
) -> float:
    return (second[0] - first[0]) * (third[1] - first[1]) - (
        second[1] - first[1]
    ) * (third[0] - first[0])


def _point_on_segment(
    first: tuple[float, float],
    point: tuple[float, float],
    second: tuple[float, float],
) -> bool:
    return (
        min(first[0], second[0]) - _GEOMETRY_EPSILON
        <= point[0]
        <= max(first[0], second[0]) + _GEOMETRY_EPSILON
        and min(first[1], second[1]) - _GEOMETRY_EPSILON
        <= point[1]
        <= max(first[1], second[1]) + _GEOMETRY_EPSILON
    )


def _segments_intersect(
    first_start: tuple[float, float],
    first_end: tuple[float, float],
    second_start: tuple[float, float],
    second_end: tuple[float, float],
) -> bool:
    o1 = _orientation(first_start, first_end, second_start)
    o2 = _orientation(first_start, first_end, second_end)
    o3 = _orientation(second_start, second_end, first_start)
    o4 = _orientation(second_start, second_end, first_end)
    if (o1 > _GEOMETRY_EPSILON and o2 < -_GEOMETRY_EPSILON) or (
        o1 < -_GEOMETRY_EPSILON and o2 > _GEOMETRY_EPSILON
    ):
        if (o3 > _GEOMETRY_EPSILON and o4 < -_GEOMETRY_EPSILON) or (
            o3 < -_GEOMETRY_EPSILON and o4 > _GEOMETRY_EPSILON
        ):
            return True
    for orientation, point, start, end in (
        (o1, second_start, first_start, first_end),
        (o2, second_end, first_start, first_end),
        (o3, first_start, second_start, second_end),
        (o4, first_end, second_start, second_end),
    ):
        if (
            abs(orientation) <= _GEOMETRY_EPSILON
            and _point_on_segment(start, point, end)
        ):
            return True
    return False


def _polygon_self_intersects(points: list[tuple[float, float]]) -> bool:
    count = len(points)
    for first_index in range(count):
        first_end_index = (first_index + 1) % count
        for second_index in range(first_index + 1, count):
            second_end_index = (second_index + 1) % count
            if first_end_index == second_index or second_end_index == first_index:
                continue
            if _segments_intersect(
                points[first_index],
                points[first_end_index],
                points[second_index],
                points[second_end_index],
            ):
                return True
    return False


class SegmentValidator:
    """Validate YOLO ``class_id x1 y1 ... xN yN`` label files."""

    def __init__(
        self,
        labels_dir: str,
        classes: Optional[list[str]] = None,
    ) -> None:
        self.labels_dir = normalize_labels_directory(labels_dir)
        if isinstance(classes, str):
            raise TypeError("classes must be a sequence of class names")
        self.classes = tuple(classes or ())
        self.logger = logging.getLogger(self.__class__.__name__)

    def validate(self, auto_fix: bool = False) -> dict[str, Any]:
        if not isinstance(auto_fix, bool):
            raise TypeError("auto_fix must be a boolean")
        txt_files, errors = collect_label_files(self.labels_dir)
        warnings: list[str] = []
        fixed: list[str] = []
        total_polygons = 0
        simple_polygons = 0
        if not txt_files and not errors:
            warnings.append(f"标签目录中未发现 .txt 文件: {self.labels_dir}")

        for txt in txt_files:
            try:
                lines = txt.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError) as exc:
                errors.append(f"{txt.name} 读取失败: {exc}")
                continue

            output_lines = list(lines)
            file_fixes: list[str] = []
            for line_index, line in enumerate(lines):
                line_number = line_index + 1
                parts = line.strip().split()
                if not parts:
                    continue
                if len(parts) < MIN_POLYGON_POINTS * 2 + 1 or (
                    len(parts) - 1
                ) % 2:
                    errors.append(
                        f"{txt.name}:{line_number} 格式错误：需要 class_id "
                        f"+ 至少 {MIN_POLYGON_POINTS} 对坐标"
                    )
                    continue
                try:
                    class_id = int(parts[0])
                    coords = [float(value) for value in parts[1:]]
                except ValueError as exc:
                    errors.append(
                        f"{txt.name}:{line_number} 数值解析失败: {exc}"
                    )
                    continue
                if not all(math.isfinite(value) for value in coords):
                    errors.append(
                        f"{txt.name}:{line_number} 坐标包含 NaN 或 Inf"
                    )
                    continue

                total_polygons += 1
                if class_id < 0 or (
                    self.classes and class_id >= len(self.classes)
                ):
                    errors.append(
                        f"{txt.name}:{line_number} class_id={class_id} "
                        "超出类别范围"
                    )

                out_of_range = [
                    value for value in coords if not 0.0 <= value <= 1.0
                ]
                if out_of_range:
                    if auto_fix:
                        coords = [
                            max(0.0, min(1.0, value)) for value in coords
                        ]
                        file_fixes.append(
                            f"{txt.name}:{line_number} 坐标裁剪至 [0,1]"
                        )
                        output_lines[line_index] = (
                            f"{class_id} "
                            + " ".join(f"{value:.6f}" for value in coords)
                        )
                    else:
                        errors.append(
                            f"{txt.name}:{line_number} "
                            f"{len(out_of_range)} 个坐标超出 [0,1] 范围"
                        )

                points = list(zip(coords[0::2], coords[1::2], strict=True))
                if len(points) <= 4:
                    simple_polygons += 1
                    warnings.append(
                        f"{txt.name}:{line_number} 多边形仅 "
                        f"{len(points)} 个顶点，建议精细化标注"
                    )
                area = abs(
                    sum(
                        points[index][0] * points[(index + 1) % len(points)][1]
                        - points[(index + 1) % len(points)][0]
                        * points[index][1]
                        for index in range(len(points))
                    )
                ) / 2.0
                if area < _GEOMETRY_EPSILON:
                    warnings.append(
                        f"{txt.name}:{line_number} 多边形面积近似为零"
                    )
                if _polygon_self_intersects(points):
                    errors.append(
                        f"{txt.name}:{line_number} 多边形存在自相交"
                    )

            if auto_fix and file_fixes:
                try:
                    atomic_write_lines(txt, output_lines)
                except OSError as exc:
                    errors.append(f"{txt.name} 自动修复写入失败: {exc}")
                else:
                    fixed.extend(file_fixes)

        return {
            "total_files": len(txt_files),
            "total_polygons": total_polygons,
            "simple_polygons": simple_polygons,
            "errors": errors,
            "warnings": warnings,
            "fixed": fixed,
            "is_valid": not errors,
        }


__all__ = ["MIN_POLYGON_POINTS", "SegmentValidator"]
