#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
标注自动修复模块
自动检测和修复标注错误
"""

import cv2
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import logging
import shutil
from dataclasses import dataclass

from yolov8.utils.data.image_extensions import iter_image_files

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


@dataclass
class FixResult:
    """修复结果"""

    fixed_count: int = 0
    errors_found: int = 0
    warnings: List[str] = None
    fixed_files: List[str] = None

    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []
        if self.fixed_files is None:
            self.fixed_files = []


class AnnotationAutoFixer:
    """
    标注自动修复器
    自动检测和修复标注错误
    """

    def __init__(self, model_path: Optional[str] = None, logger: Optional[logging.Logger] = None, backup: bool = True):
        """
        初始化标注修复器

        Args:
            model_path: 用于辅助修复的模型路径（可选）
            logger: 日志记录器
            backup: 是否自动备份原文件
        """
        self.logger = logger or logging.getLogger(__name__)
        self.model_path = model_path
        self.backup = backup

        # 加载模型（如果提供）
        self.model = None
        if model_path and YOLO is not None:
            try:
                self.model = YOLO(model_path)
                self.logger.info(f"辅助模型已加载: {model_path}")
            except Exception as e:
                self.logger.warning(f"模型加载失败，将使用基础修复方法: {e}")

        # 统计信息
        self._total_fixes = 0
        self._total_errors_found = 0
        self._total_files_processed = 0

    def fix_annotations(
        self,
        images_dir: str,
        labels_dir: str,
        fix_types: Optional[List[str]] = None,
        classes_file: Optional[str] = None,
    ) -> FixResult:
        """
        修复标注

        Args:
            images_dir: 图像目录
            labels_dir: 标签目录
            fix_types: 要修复的问题类型（None则修复所有）
            classes_file: 类别文件路径（可选）

        Returns:
            修复结果
        """
        images_dir = Path(images_dir)
        labels_dir = Path(labels_dir)

        if not images_dir.exists():
            raise FileNotFoundError(f"图像目录不存在: {images_dir}")
        if not labels_dir.exists():
            raise FileNotFoundError(f"标签目录不存在: {labels_dir}")

        # 加载类别
        class_count = None
        if classes_file and Path(classes_file).exists():
            with open(classes_file, "r", encoding="utf-8") as f:
                classes = [line.strip() for line in f if line.strip()]
            if classes:
                class_count = len(classes)

        # 创建备份
        if self.backup:
            self._create_backup(labels_dir)

        result = FixResult()

        # 获取所有图像文件
        image_files = iter_image_files(images_dir)

        for image_file in image_files:
            label_file = labels_dir / f"{image_file.stem}.txt"

            if not label_file.exists():
                result.warnings.append(f"标签文件不存在: {label_file}")
                continue

            self._total_files_processed += 1

            # 读取图像和标签
            image = cv2.imread(str(image_file))
            if image is None:
                result.warnings.append(f"无法读取图像: {image_file}")
                continue

            h, w = image.shape[:2]

            # 读取标签
            annotations = self._read_yolo_label(label_file)

            # 修复标注
            fixed_annotations, errors = self._fix_annotation_file(
                annotations,
                w,
                h,
                fix_types,
                class_count=class_count,
            )

            if errors:
                result.errors_found += len(errors)
                self._total_errors_found += len(errors)
                result.warnings.extend(errors)

            # 如果有修复，保存文件
            if fixed_annotations != annotations:
                self._write_yolo_label(label_file, fixed_annotations)
                result.fixed_count += 1
                result.fixed_files.append(str(label_file))
                self._total_fixes += 1

        self.logger.info(
            f"标注修复完成: 处理 {self._total_files_processed} 个文件, "
            f"修复 {result.fixed_count} 个文件, 发现 {result.errors_found} 个错误"
        )

        return result

    def _create_backup(self, labels_dir: Path):
        """创建备份"""
        backup_dir = labels_dir.parent / f"{labels_dir.name}_backup"
        if backup_dir.exists():
            shutil.rmtree(backup_dir)

        shutil.copytree(labels_dir, backup_dir)
        self.logger.info(f"已创建备份: {backup_dir}")

    def _read_yolo_label(self, label_file: Path) -> List[Tuple[int, float, float, float, float]]:
        """读取YOLO格式标签"""
        annotations = []

        if not label_file.exists():
            return annotations

        try:
            with open(label_file, "r", encoding="utf-8") as f:
                for line in f:
                    stripped_line = line.strip()
                    if not stripped_line:
                        continue

                    parts = stripped_line.split()
                    if len(parts) != 5:
                        continue

                    try:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])

                        annotations.append((class_id, x_center, y_center, width, height))
                    except ValueError:
                        continue
        except Exception as e:
            self.logger.warning(f"读取标签文件失败: {label_file}, 错误: {e}")

        return annotations

    def _write_yolo_label(self, label_file: Path, annotations: List[Tuple[int, float, float, float, float]]):
        """写入YOLO格式标签"""
        try:
            with open(label_file, "w", encoding="utf-8") as f:
                for ann in annotations:
                    class_id, x_center, y_center, width, height = ann
                    f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        except Exception as e:
            self.logger.error(f"写入标签文件失败: {label_file}, 错误: {e}")
            raise

    def _fix_annotation_file(
        self,
        annotations: List[Tuple[int, float, float, float, float]],
        img_width: int,
        img_height: int,
        fix_types: Optional[List[str]] = None,
        class_count: Optional[int] = None,
    ) -> Tuple[List[Tuple[int, float, float, float, float]], List[str]]:
        """
        修复单个标注文件

        Args:
            annotations: 原始标注列表
            img_width: 图像宽度
            img_height: 图像高度
            fix_types: 要修复的问题类型

        Returns:
            (修复后的标注列表, 错误列表)
        """
        if fix_types is None:
            fix_types = ["out_of_bounds", "duplicate", "invalid"]

        fixed_annotations = []
        errors = []

        for ann in annotations:
            class_id, x_center, y_center, width, height = ann

            # 检查边界
            if "out_of_bounds" in fix_types:
                # 修复超出边界的标注
                x_min = x_center - width / 2
                y_min = y_center - height / 2
                x_max = x_center + width / 2
                y_max = y_center + height / 2

                # 裁剪到[0, 1]范围
                x_min = max(0.0, min(1.0, x_min))
                y_min = max(0.0, min(1.0, y_min))
                x_max = max(0.0, min(1.0, x_max))
                y_max = max(0.0, min(1.0, y_max))

                # 重新计算中心点和宽高
                x_center = (x_min + x_max) / 2
                y_center = (y_min + y_max) / 2
                width = x_max - x_min
                height = y_max - y_min

                if width <= 0 or height <= 0:
                    errors.append(f"无效的标注框: width={width}, height={height}")
                    continue

            # 检查有效性
            if "invalid" in fix_types:
                if class_id < 0 or (class_count is not None and class_id >= class_count):
                    valid_max = class_count - 1 if class_count is not None else "∞"
                    errors.append(f"无效的类别 ID: class_id={class_id}, 有效范围=0..{valid_max}")
                    continue
                if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 0 < width <= 1 and 0 < height <= 1):
                    errors.append(f"无效的标注值: x={x_center}, y={y_center}, w={width}, h={height}")
                    continue

            fixed_annotations.append((class_id, x_center, y_center, width, height))

        # 检查重复
        if "duplicate" in fix_types:
            seen = set()
            unique_annotations = []
            for ann in fixed_annotations:
                ann_key = tuple(ann)
                if ann_key not in seen:
                    seen.add(ann_key)
                    unique_annotations.append(ann)
                else:
                    errors.append(f"发现重复标注: {ann}")
            fixed_annotations = unique_annotations

        return fixed_annotations, errors

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "total_fixes": self._total_fixes,
            "total_errors_found": self._total_errors_found,
            "total_files_processed": self._total_files_processed,
        }


def create_annotation_fixer(
    model_path: Optional[str] = None, logger: Optional[logging.Logger] = None, backup: bool = True
) -> AnnotationAutoFixer:
    """
    创建标注修复器实例

    Args:
        model_path: 辅助模型路径（可选）
        logger: 日志记录器
        backup: 是否自动备份

    Returns:
        AnnotationAutoFixer实例
    """
    return AnnotationAutoFixer(model_path, logger, backup)
