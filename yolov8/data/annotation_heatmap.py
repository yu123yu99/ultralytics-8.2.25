"""Spatial distribution analysis for YOLO annotations."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from yolov8.data.annotation_heatmap_config import AnnotationHeatmapSettings
from yolov8.data.validators._label_validation import (
    collect_label_files,
    normalize_labels_directory,
)


class AnnotationHeatmap:
    """Build a heatmap and bias metrics from detection, pose, or polygon labels."""

    def __init__(self, labels_dir: str | Path, cfg: Any = None):
        self.labels_dir = normalize_labels_directory(labels_dir)
        self.settings = AnnotationHeatmapSettings.from_config(cfg)
        self.logger = logging.getLogger(self.__class__.__name__)

    @staticmethod
    def _class_id(parts: list[str]) -> int:
        try:
            class_id = int(parts[0])
        except (IndexError, TypeError, ValueError) as exc:
            raise ValueError("类别 ID 必须是整数") from exc
        if class_id < 0:
            raise ValueError("类别 ID 不能为负数")
        return class_id

    @staticmethod
    def _finite_values(values: list[str], field: str) -> list[float]:
        try:
            normalized = [float(value) for value in values]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} 必须全部为数值") from exc
        if not all(math.isfinite(value) for value in normalized):
            raise ValueError(f"{field} 不能包含 NaN 或 Inf")
        return normalized

    @classmethod
    def _box_center(cls, parts: list[str]) -> tuple[float, float]:
        cx, cy, width, height = cls._finite_values(parts[1:5], "边界框")
        if not all(0.0 <= value <= 1.0 for value in (cx, cy, width, height)):
            raise ValueError("边界框坐标必须位于 [0, 1]")
        if width <= 0.0 or height <= 0.0:
            raise ValueError("边界框宽高必须大于 0")
        return cx, cy

    @classmethod
    def _segment_center(cls, parts: list[str]) -> tuple[float, float]:
        coordinate_count = len(parts) - 1
        if coordinate_count < 6 or coordinate_count % 2:
            raise ValueError("分割标签至少需要 3 个坐标点")
        coordinates = cls._finite_values(parts[1:], "分割坐标")
        if not all(0.0 <= value <= 1.0 for value in coordinates):
            raise ValueError("分割坐标必须位于 [0, 1]")
        xs = coordinates[0::2]
        ys = coordinates[1::2]
        return (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0

    @classmethod
    def _pose_center(cls, parts: list[str]) -> tuple[float, float]:
        keypoint_count = len(parts) - 5
        if keypoint_count < 3 or keypoint_count % 3:
            raise ValueError("姿态标签的关键点字段必须按 x y visibility 成组")
        keypoints = cls._finite_values(parts[5:], "关键点")
        if not all(0.0 <= value <= 1.0 for index, value in enumerate(keypoints) if index % 3 != 2):
            raise ValueError("关键点坐标必须位于 [0, 1]")
        if not all(value in (0.0, 1.0, 2.0) for value in keypoints[2::3]):
            raise ValueError("关键点可见性必须是 0、1 或 2")
        return cls._box_center(parts)

    @classmethod
    def _looks_like_pose(cls, parts: list[str]) -> bool:
        if len(parts) < 8 or (len(parts) - 5) % 3:
            return False
        try:
            visibility = cls._finite_values(parts[7::3], "关键点可见性")
        except ValueError:
            return False
        return all(value in (0.0, 1.0, 2.0) for value in visibility)

    @classmethod
    def _annotation_center(
        cls,
        parts: list[str],
        annotation_format: str,
    ) -> tuple[float, float]:
        if annotation_format == "detect":
            if len(parts) != 5:
                raise ValueError("检测标签必须包含 5 个字段")
            return cls._box_center(parts)
        if annotation_format == "segment":
            return cls._segment_center(parts)
        if annotation_format == "pose":
            return cls._pose_center(parts)
        if len(parts) == 5:
            return cls._box_center(parts)
        if cls._looks_like_pose(parts):
            return cls._pose_center(parts)
        if len(parts) >= 7 and (len(parts) - 1) % 2 == 0:
            return cls._segment_center(parts)
        raise ValueError("无法自动识别标签格式")

    def _base_result(
        self,
        canvas_size: int,
        *,
        scanned_files: int,
        invalid_annotations: int,
        failed_files: int,
        warnings: list[str],
        errors: list[str],
    ) -> dict[str, Any]:
        return {
            "heatmap_bgr": np.zeros(
                (canvas_size, canvas_size, 3),
                dtype=np.uint8,
            ),
            "center_bias": 0.0,
            "edge_bias": 0.0,
            "horizontal_bias": 0.0,
            "vertical_bias": 0.0,
            "total_annotations": 0,
            "scanned_files": scanned_files,
            "invalid_annotations": invalid_annotations,
            "failed_files": failed_files,
            "warnings": warnings,
            "errors": errors,
            "thresholds": self.settings.thresholds(),
            "annotation_format": self.settings.annotation_format,
        }

    def compute_heatmap(
        self,
        canvas_size: int | None = None,
        sigma: float | None = None,
        class_filter: int | None = None,
        annotation_format: str | None = None,
    ) -> dict[str, Any]:
        """Compute the heatmap and return metrics plus bounded diagnostics."""
        resolved_size = self.settings.resolve_canvas_size(canvas_size)
        resolved_sigma = self.settings.resolve_sigma(sigma)
        resolved_format = (
            self.settings.annotation_format
            if annotation_format is None
            else str(annotation_format).strip().lower()
        )
        if resolved_format not in {"auto", "detect", "segment", "pose"}:
            raise ValueError("annotation_format 必须是 auto、detect、segment 或 pose")
        if isinstance(class_filter, bool) or (
            class_filter is not None
            and (not isinstance(class_filter, int) or class_filter < 0)
        ):
            raise ValueError("class_filter 必须是非负整数或 None")

        txt_files, directory_errors = collect_label_files(self.labels_dir)
        warnings: list[str] = []
        errors = list(directory_errors)
        if not directory_errors and not txt_files:
            warnings.append(f"标签目录中没有 TXT 文件: {self.labels_dir}")
        result = self._base_result(
            resolved_size,
            scanned_files=len(txt_files),
            invalid_annotations=0,
            failed_files=0,
            warnings=warnings,
            errors=errors,
        )
        result["annotation_format"] = resolved_format
        if directory_errors or not txt_files:
            return result

        centers: list[tuple[float, float]] = []
        invalid_annotations = 0
        failed_files = 0
        for txt_file in txt_files:
            try:
                lines = txt_file.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError) as exc:
                failed_files += 1
                if len(errors) < self.settings.max_error_records:
                    errors.append(f"读取标签失败 {txt_file}: {exc}")
                continue
            for line_number, line in enumerate(lines, start=1):
                parts = line.strip().split()
                if not parts:
                    continue
                try:
                    class_id = self._class_id(parts)
                    if class_filter is not None and class_id != class_filter:
                        continue
                    centers.append(self._annotation_center(parts, resolved_format))
                except ValueError as exc:
                    invalid_annotations += 1
                    if len(errors) < self.settings.max_error_records:
                        errors.append(f"{txt_file}:{line_number}: {exc}")

        result["invalid_annotations"] = invalid_annotations
        result["failed_files"] = failed_files
        result["errors"] = errors
        if not centers:
            return result

        density = np.zeros((resolved_size, resolved_size), dtype=np.float32)
        for center_x, center_y in centers:
            pixel_x = min(int(center_x * resolved_size), resolved_size - 1)
            pixel_y = min(int(center_y * resolved_size), resolved_size - 1)
            density[pixel_y, pixel_x] += 1.0

        blurred = cv2.GaussianBlur(
            density,
            (0, 0),
            sigmaX=resolved_sigma,
            sigmaY=resolved_sigma,
        )
        maximum = float(blurred.max())
        if maximum > 0.0:
            blurred /= maximum
        heatmap = cv2.applyColorMap(
            (blurred * 255).astype(np.uint8),
            cv2.COLORMAP_JET,
        )

        centers_array = np.asarray(centers, dtype=np.float32)
        center_mask = (
            (centers_array[:, 0] >= self.settings.center_min)
            & (centers_array[:, 0] <= self.settings.center_max)
            & (centers_array[:, 1] >= self.settings.center_min)
            & (centers_array[:, 1] <= self.settings.center_max)
        )
        edge_limit = 1.0 - self.settings.edge_margin
        edge_mask = (
            (centers_array[:, 0] < self.settings.edge_margin)
            | (centers_array[:, 0] > edge_limit)
            | (centers_array[:, 1] < self.settings.edge_margin)
            | (centers_array[:, 1] > edge_limit)
        )
        center_bias = float(center_mask.mean())
        edge_bias = float(edge_mask.mean())
        horizontal_bias = (
            float((centers_array[:, 0] > self.settings.split_position).mean())
            - 0.5
        )
        vertical_bias = (
            float((centers_array[:, 1] > self.settings.split_position).mean())
            - 0.5
        )

        overlay = heatmap.copy()
        for index, text in enumerate(
            (
                f"Total Boxes: {len(centers)}",
                f"Center Bias: {center_bias:.1%}",
                f"Edge Bias:   {edge_bias:.1%}",
            )
        ):
            cv2.putText(
                overlay,
                text,
                (8, 18 + index * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        result.update(
            {
                "heatmap_bgr": overlay,
                "center_bias": center_bias,
                "edge_bias": edge_bias,
                "horizontal_bias": horizontal_bias,
                "vertical_bias": vertical_bias,
                "total_annotations": len(centers),
            }
        )
        return result

    def save_heatmap(
        self,
        output_path: str | Path,
        canvas_size: int | None = None,
        sigma: float | None = None,
    ) -> str:
        """Compute and save a heatmap, raising when the image cannot be written."""
        value = str(output_path).strip()
        if not value:
            raise ValueError("output_path 不能为空")
        path = Path(value).expanduser()
        result = self.compute_heatmap(canvas_size=canvas_size, sigma=sigma)
        if result["errors"] and result["scanned_files"] == 0:
            raise RuntimeError(result["errors"][0])
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            written = cv2.imwrite(str(path), result["heatmap_bgr"])
        except cv2.error as exc:
            raise OSError(f"保存热力图失败: {path}") from exc
        if not written:
            raise OSError(f"保存热力图失败: {path}")
        self.logger.info("热力图已保存至: %s", path)
        return str(path)

    def generate_report(self) -> str:
        """Generate a text report using the configured bias thresholds."""
        result = self.compute_heatmap()
        thresholds = result["thresholds"]
        center_problem = result["center_bias"] > thresholds["center_bias"]
        edge_problem = result["edge_bias"] > thresholds["edge_bias"]
        horizontal_problem = (
            abs(result["horizontal_bias"]) > thresholds["directional_bias"]
        )
        vertical_problem = (
            abs(result["vertical_bias"]) > thresholds["directional_bias"]
        )
        lines = [
            "=== 标注空间分布偏见分析报告 ===",
            f"扫描标签文件: {result['scanned_files']}",
            f"有效标注数量: {result['total_annotations']}",
            f"无效标注数量: {result['invalid_annotations']}",
            "",
            f"中心区域密度: {result['center_bias']:.1%}"
            + ("  存在中心偏见" if center_problem else "  正常"),
            f"边缘区域密度: {result['edge_bias']:.1%}"
            + ("  存在边缘偏见" if edge_problem else "  正常"),
            f"水平偏差: {result['horizontal_bias']:+.1%}"
            + ("  偏差过大" if horizontal_problem else "  正常"),
            f"垂直偏差: {result['vertical_bias']:+.1%}"
            + ("  偏差过大" if vertical_problem else "  正常"),
        ]
        if result["warnings"]:
            lines.extend(("", "警告:", *result["warnings"]))
        if result["errors"]:
            lines.extend(("", "错误:", *result["errors"]))
        if center_problem:
            lines.extend(("", "建议: 增加偏角和边缘位置目标的图片采集。"))
        return "\n".join(lines)


__all__ = ["AnnotationHeatmap"]
