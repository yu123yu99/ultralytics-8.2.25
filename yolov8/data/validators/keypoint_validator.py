"""Validation for normalized YOLO pose annotations."""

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


class KeypointValidator:
    """Validate YOLO pose rows with ``x, y, visibility`` keypoints."""

    VISIBILITY_ABSENT = 0
    VISIBILITY_OCCLUDED = 1
    VISIBILITY_VISIBLE = 2

    def __init__(
        self,
        labels_dir: str,
        num_keypoints: int = 17,
        classes: Optional[list[str]] = None,
    ) -> None:
        self.labels_dir = normalize_labels_directory(labels_dir)
        if isinstance(num_keypoints, bool) or not isinstance(
            num_keypoints,
            int,
        ):
            raise TypeError("num_keypoints must be an integer")
        if num_keypoints <= 0:
            raise ValueError("num_keypoints must be greater than zero")
        if isinstance(classes, str):
            raise TypeError("classes must be a sequence of class names")
        self.num_keypoints = num_keypoints
        self.classes = tuple(classes or ())
        self.logger = logging.getLogger(self.__class__.__name__)

    def validate(self, auto_fix: bool = False) -> dict[str, Any]:
        if not isinstance(auto_fix, bool):
            raise TypeError("auto_fix must be a boolean")
        expected_fields = 5 + self.num_keypoints * 3
        txt_files, errors = collect_label_files(self.labels_dir)
        warnings: list[str] = []
        fixed: list[str] = []
        total_instances = 0
        all_occluded_count = 0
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
                if len(parts) != expected_fields:
                    errors.append(
                        f"{txt.name}:{line_number} 字段数错误：期望 "
                        f"{expected_fields}，实际 {len(parts)}"
                    )
                    continue
                try:
                    class_id = int(parts[0])
                    bbox = [float(value) for value in parts[1:5]]
                    keypoints = [float(value) for value in parts[5:]]
                except ValueError as exc:
                    errors.append(
                        f"{txt.name}:{line_number} 数值解析失败: {exc}"
                    )
                    continue
                if not all(
                    math.isfinite(value) for value in bbox + keypoints
                ):
                    errors.append(
                        f"{txt.name}:{line_number} 标注包含 NaN 或 Inf"
                    )
                    continue

                total_instances += 1
                if class_id < 0 or (
                    self.classes and class_id >= len(self.classes)
                ):
                    errors.append(
                        f"{txt.name}:{line_number} class_id={class_id} "
                        "超出类别范围"
                    )

                bbox_out_of_range = [
                    value for value in bbox if not 0.0 <= value <= 1.0
                ]
                line_changed = False
                if bbox_out_of_range:
                    if auto_fix:
                        bbox = [
                            max(0.0, min(1.0, value)) for value in bbox
                        ]
                        line_changed = True
                        file_fixes.append(
                            f"{txt.name}:{line_number} BBox 坐标裁剪"
                        )
                    else:
                        errors.append(
                            f"{txt.name}:{line_number} "
                            "BBox 坐标超出 [0,1]"
                        )
                if bbox[2] <= 0.0 or bbox[3] <= 0.0:
                    errors.append(
                        f"{txt.name}:{line_number} BBox 宽高必须大于零"
                    )

                visible_count = 0
                for keypoint_index in range(self.num_keypoints):
                    offset = keypoint_index * 3
                    x = keypoints[offset]
                    y = keypoints[offset + 1]
                    visibility_value = keypoints[offset + 2]
                    if visibility_value not in (0.0, 1.0, 2.0):
                        errors.append(
                            f"{txt.name}:{line_number} 关键点 "
                            f"{keypoint_index + 1} 可见性值 "
                            f"{visibility_value} 不合法"
                        )
                        continue
                    if visibility_value == 0.0:
                        continue

                    visible_count += 1
                    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                        if auto_fix:
                            keypoints[offset] = max(0.0, min(1.0, x))
                            keypoints[offset + 1] = max(0.0, min(1.0, y))
                            line_changed = True
                            file_fixes.append(
                                f"{txt.name}:{line_number} "
                                f"kp{keypoint_index + 1} 坐标裁剪"
                            )
                        else:
                            errors.append(
                                f"{txt.name}:{line_number} 关键点 "
                                f"{keypoint_index + 1} 坐标超出 [0,1]"
                            )

                if visible_count == 0:
                    all_occluded_count += 1
                    warnings.append(
                        f"{txt.name}:{line_number} "
                        "该实例所有关键点均为遮挡/缺失状态"
                    )
                if line_changed:
                    bbox_text = " ".join(
                        f"{value:.6f}" for value in bbox
                    )
                    keypoint_text = " ".join(
                        f"{value:.6f}" for value in keypoints
                    )
                    output_lines[line_index] = (
                        f"{class_id} {bbox_text} {keypoint_text}"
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
            "total_instances": total_instances,
            "all_occluded_instances": all_occluded_count,
            "num_keypoints_expected": self.num_keypoints,
            "errors": errors,
            "warnings": warnings,
            "fixed": fixed,
            "is_valid": not errors,
        }


__all__ = ["KeypointValidator"]
