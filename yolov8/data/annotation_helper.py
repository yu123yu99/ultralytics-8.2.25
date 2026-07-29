#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据标注辅助工具模块
提供标注验证、修复和统计功能
"""

import cv2
import numpy as np
import logging
from typing import Dict, List, Optional, Any
from pathlib import Path
from collections import Counter


class AnnotationHelper:
    """
    标注辅助工具
    提供标注验证、修复和统计功能
    """
    
    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        classes: Optional[List[str]] = None,
        logger: Optional[logging.Logger] = None
    ):
        """
        初始化标注辅助工具
        
        Args:
            images_dir: 图像目录
            labels_dir: 标签目录
            classes: 类别列表
            logger: 日志记录器
        """
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.classes = classes or []
        self.logger = logger or logging.getLogger(__name__)
        
        # ✅ 新增：标注统计
        self._total_validations = 0
        self._total_fixes = 0
        self._total_annotations_processed = 0
    
    def validate_annotations(
        self,
        fix_errors: bool = False
    ) -> Dict[str, Any]:
        """
        验证所有标注
        
        Args:
            fix_errors: 是否自动修复错误
            
        Returns:
            验证结果字典
        """
        self._total_validations += 1
        
        errors = []
        warnings = []
        fixed = []
        
        label_files = list(self.labels_dir.glob('*.txt'))
        
        for label_file in label_files:
            image_file = self.images_dir / f"{label_file.stem}.jpg"
            if not image_file.exists():
                image_file = self.images_dir / f"{label_file.stem}.png"
            
            if not image_file.exists():
                warnings.append(f"图像文件不存在: {label_file.stem}")
                continue
            
            # 读取图像尺寸
            img = cv2.imread(str(image_file))
            if img is None:
                warnings.append(f"无法读取图像: {image_file}")
                continue
            
            img_height, img_width = img.shape[:2]
            
            # 验证标注
            validation_result = self._validate_label_file(
                label_file, img_width, img_height, fix_errors
            )
            
            if validation_result['errors']:
                errors.extend(validation_result['errors'])
            if validation_result['warnings']:
                warnings.extend(validation_result['warnings'])
            if validation_result['fixed']:
                fixed.extend(validation_result['fixed'])
            
            self._total_annotations_processed += len(validation_result.get('annotations', []))
        
        if fix_errors:
            self._total_fixes += len(fixed)
        
        return {
            'total_files': len(label_files),
            'errors': errors,
            'warnings': warnings,
            'fixed': fixed,
            'is_valid': len(errors) == 0
        }
    
    def _validate_label_file(
        self,
        label_file: Path,
        img_width: int,
        img_height: int,
        fix_errors: bool
    ) -> Dict[str, Any]:
        """
        验证单个标注文件
        
        Args:
            label_file: 标签文件路径
            img_width: 图像宽度
            img_height: 图像高度
            fix_errors: 是否修复错误
            
        Returns:
            验证结果字典
        """
        errors = []
        warnings = []
        fixed = []
        annotations = []
        
        try:
            with open(label_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            fixed_lines = []
            
            for line_num, line in enumerate(lines, 1):
                stripped_line = line.strip()
                if not stripped_line:
                    continue
                
                parts = stripped_line.split()
                if len(parts) != 5:
                    errors.append(f"{label_file.name}:{line_num} 格式错误")
                    continue
                
                try:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])

                    values = [x_center, y_center, width, height]
                    if not np.all(np.isfinite(values)):
                        errors.append(f"{label_file.name}:{line_num} 坐标包含非有限数值")
                        continue
                    if width <= 0 or height <= 0:
                        errors.append(f"{label_file.name}:{line_num} 边界框宽高必须为正")
                        continue
                    if class_id < 0:
                        if fix_errors and self.classes:
                            class_id = 0
                            fixed.append(f"{label_file.name}:{line_num} 类别ID已修复")
                        else:
                            errors.append(f"{label_file.name}:{line_num} 类别ID不能为负数")
                            continue
                    
                    # 验证值范围
                    if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 
                           0 < width <= 1 and 0 < height <= 1):
                        if fix_errors:
                            # 修复超出范围的值
                            x_center = max(0, min(1, x_center))
                            y_center = max(0, min(1, y_center))
                            width = max(0, min(1, width))
                            height = max(0, min(1, height))
                            fixed.append(f"{label_file.name}:{line_num} 坐标已修复")
                        else:
                            errors.append(f"{label_file.name}:{line_num} 坐标超出范围")
                    
                    # 检查边界框是否在图像内
                    x_min = (x_center - width / 2) * img_width
                    y_min = (y_center - height / 2) * img_height
                    x_max = (x_center + width / 2) * img_width
                    y_max = (y_center + height / 2) * img_height
                    
                    if x_min < 0 or y_min < 0 or x_max > img_width or y_max > img_height:
                        if fix_errors:
                            # 修复边界框
                            x_center = max(width/2, min(1-width/2, x_center))
                            y_center = max(height/2, min(1-height/2, y_center))
                            fixed.append(f"{label_file.name}:{line_num} 边界框已修复")
                        else:
                            warnings.append(f"{label_file.name}:{line_num} 边界框超出图像")
                    
                    # 检查类别ID
                    if self.classes and class_id >= len(self.classes):
                        if fix_errors:
                            class_id = len(self.classes) - 1
                            fixed.append(f"{label_file.name}:{line_num} 类别ID已修复")
                        else:
                            errors.append(f"{label_file.name}:{line_num} 类别ID超出范围")
                    
                    fixed_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
                    annotations.append({
                        'class_id': class_id,
                        'bbox': [x_center, y_center, width, height]
                    })
                    
                except ValueError as e:
                    errors.append(f"{label_file.name}:{line_num} 数值解析错误: {e}")
            
            # 如果修复了错误，保存文件
            if fix_errors and fixed:
                with open(label_file, 'w', encoding='utf-8') as f:
                    f.writelines(fixed_lines)
        
        except Exception as e:
            errors.append(f"{label_file.name} 读取失败: {e}")
        
        return {
            'errors': errors,
            'warnings': warnings,
            'fixed': fixed,
            'annotations': annotations
        }
    
    def get_annotation_statistics(self) -> Dict[str, Any]:
        """
        获取标注统计信息
        
        Returns:
            统计字典
        """
        label_files = list(self.labels_dir.glob('*.txt'))
        
        total_annotations = 0
        class_counts = Counter()
        bbox_sizes = []
        
        for label_file in label_files:
            try:
                with open(label_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) == 5:
                            class_id = int(parts[0])
                            x_center = float(parts[1])
                            y_center = float(parts[2])
                            width = float(parts[3])
                            height = float(parts[4])
                            if (
                                class_id < 0
                                or not np.all(np.isfinite([x_center, y_center, width, height]))
                                or width <= 0
                                or height <= 0
                            ):
                                continue
                            
                            total_annotations += 1
                            class_counts[class_id] += 1
                            bbox_sizes.append(width * height)
            except Exception as _e:
                self.logger.debug("Annotation statistics read failed for %s: %s", label_file, _e, exc_info=True)
        return {
            'total_files': len(label_files),
            'total_annotations': total_annotations,
            'average_annotations_per_file': total_annotations / len(label_files) if label_files else 0,
            'class_distribution': dict(class_counts),
            'average_bbox_size': np.mean(bbox_sizes) if bbox_sizes else 0,
            'min_bbox_size': np.min(bbox_sizes) if bbox_sizes else 0,
            'max_bbox_size': np.max(bbox_sizes) if bbox_sizes else 0
        }
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取工具统计信息
        
        Returns:
            统计字典
        """
        return {
            'total_validations': self._total_validations,
            'total_fixes': self._total_fixes,
            'total_annotations_processed': self._total_annotations_processed
        }
    
    def reset_statistics(self):
        """重置统计信息"""
        self._total_validations = 0
        self._total_fixes = 0
        self._total_annotations_processed = 0
        self.logger.info("标注辅助工具统计信息已重置。")
    
    def __enter__(self):
        """上下文管理器入口"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        if self.logger:
            self.logger.info("标注辅助工具退出。")
        return False


def create_annotation_helper(
    images_dir: str,
    labels_dir: str,
    classes: Optional[List[str]] = None,
    logger: Optional[logging.Logger] = None
) -> AnnotationHelper:
    """
    创建标注辅助工具实例
    
    Args:
        images_dir: 图像目录
        labels_dir: 标签目录
        classes: 类别列表
        logger: 日志记录器
        
    Returns:
        AnnotationHelper实例
    """
    return AnnotationHelper(images_dir, labels_dir, classes, logger)
