#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLO 数据集格式校验脚本 (Dataset Validator)
专门检查 YOLO TXT 格式数据集的完整性、合法性和质量问题。
支持：
1. 图像损坏/空图检查
2. TXT 标签坐标越界检查 (cx, cy, w, h 是否属于 [0, 1])
3. 孤立文件检查 (图无标签, 标签无图)
4. 多线程并行加速
"""

import os
import cv2
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Set, Tuple
from concurrent.futures import ThreadPoolExecutor

from yolov8.utils.data.image_extensions import get_configured_image_extensions

logger = logging.getLogger(__name__)


@dataclass
class ValidationError:
    """单个校验错误信息"""
    file_path: str
    error_type: str  # 'CORRUPT', 'OUT_OF_BOUNDS', 'ORPHAN', 'INVALID_FORMAT'
    detail: str
    line_no: Optional[int] = None


@dataclass
class ValidationReport:
    """数据集校验总报告"""
    dataset_dir: str
    is_valid: bool = True
    errors: List[ValidationError] = field(default_factory=list)
    summary: Dict[str, int] = field(default_factory=lambda: {
        "total_images": 0,
        "total_labels": 0,
        "corrupt_images": 0,
        "out_of_bound_labels": 0,
        "orphan_images": 0,
        "orphan_labels": 0
    })


class DatasetValidator:
    """
    针对 YOLO 格式的数据集校验器。
    """

    def __init__(self, config=None):
        """
        初始化校验器。
        """
        if config is None:
            from yolov8.utils.config import get_config_manager
            config = get_config_manager()
        self._config = config

        # 从配置读取参数
        dp_val = "data_pipeline.dataset_validation."
        self._check_bounds: bool = config.get(dp_val + "check_label_bounds", True)
        self._check_empty: bool = config.get(dp_val + "check_empty_images", True)
        self._check_orphans: bool = config.get(dp_val + "check_orphan_files", True)
        self._max_workers: int = config.get(dp_val + "max_workers", 4)
        self._img_extensions: Set[str] = set(get_configured_image_extensions(config))

    def validate_dataset(self, dataset_dir: str) -> ValidationReport:
        """
        全量校验数据集。
        期望结构：
        dataset_dir/
          ├── images/
          └── labels/
        """
        root = Path(dataset_dir)
        img_dir = root / "images"
        lbl_dir = root / "labels"

        report = ValidationReport(dataset_dir=str(root))

        if not img_dir.exists() or not lbl_dir.exists():
            report.is_valid = False
            report.errors.append(ValidationError(
                str(root), "INVALID_FORMAT", "缺少 images/ 或 labels/ 子目录"
            ))
            return report

        # 1. 扫描文件系统
        img_files = {f.stem: f for f in img_dir.glob("*") if f.suffix.lower() in self._img_extensions}
        lbl_files = {f.stem: f for f in lbl_dir.glob("*.txt")}
        
        report.summary["total_images"] = len(img_files)
        report.summary["total_labels"] = len(lbl_files)

        # 2. 孤立文件检查
        if self._check_orphans:
            img_stems = set(img_files.keys())
            lbl_stems = set(lbl_files.keys())

            # 图片没标签
            for stem in (img_stems - lbl_stems):
                report.summary["orphan_images"] += 1
                report.errors.append(ValidationError(str(img_files[stem]), "ORPHAN", "图片缺少对应的 .txt 标签文件"))

            # 标签没图片
            for stem in (lbl_stems - img_stems):
                report.summary["orphan_labels"] += 1
                report.errors.append(ValidationError(str(lbl_files[stem]), "ORPHAN", "标签缺少对应的图片文件"))

        # 3. 内容深度检查 (并行处理)
        common_stems = set(img_files.keys()) & set(lbl_files.keys())
        tasks = [(img_files[s], lbl_files[s]) for s in common_stems]

        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            results = list(executor.map(lambda p: self._check_item(p[0], p[1]), tasks))

        # 合并结果
        for res_errors, res_stats in results:
            if res_errors:
                report.errors.extend(res_errors)
            for k, v in res_stats.items():
                report.summary[k] += v

        # 更新最终状态
        if report.errors:
            report.is_valid = False

        return report

    def _check_item(self, img_path: Path, lbl_path: Path) -> Tuple[List[ValidationError], Dict[str, int]]:
        """检查单对 [图片, 标签]"""
        local_errors = []
        local_stats = {"corrupt_images": 0, "out_of_bound_labels": 0}

        # 检查图像
        if self._check_empty:
            img = cv2.imread(str(img_path))
            if img is None or img.size == 0:
                local_errors.append(ValidationError(str(img_path), "CORRUPT", "图像无法读取或像素为空"))
                local_stats["corrupt_images"] = 1

        # 检查标签
        if self._check_bounds:
            try:
                with open(lbl_path, "r") as f:
                    for i, line in enumerate(f, 1):
                        parts = line.strip().split()
                        if not parts:
                            continue
                        if len(parts) < 5:
                            local_errors.append(ValidationError(str(lbl_path), "INVALID_FORMAT", f"标签行格式错误", i))
                            continue
                        
                        # YOLO format: class cx cy w h
                        try:
                            vals = [float(x) for x in parts[1:5]]
                            for val in vals:
                                if val < 0.0 or val > 1.0:
                                    local_errors.append(ValidationError(
                                        str(lbl_path), "OUT_OF_BOUNDS", f"坐标值 {val} 越界 (应在 [0, 1] 之间)", i
                                    ))
                                    local_stats["out_of_bound_labels"] = 1
                                    break # 该行已报错，不再检查其他坐标
                        except ValueError:
                            local_errors.append(ValidationError(str(lbl_path), "INVALID_FORMAT", "标签坐标非数值", i))
            except Exception as e:
                local_errors.append(ValidationError(str(lbl_path), "INVALID_FORMAT", f"读取标签失败: {e}"))

        return local_errors, local_stats
