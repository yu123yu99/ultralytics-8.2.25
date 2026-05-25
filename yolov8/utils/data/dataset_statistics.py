#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集统计分析模块
提供详细的数据集统计分析和可视化
"""

import cv2
import numpy as np
import logging
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from collections import Counter, defaultdict
from dataclasses import dataclass
import json

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


@dataclass
class DatasetStatistics:
    """数据集统计信息"""

    total_images: int
    total_annotations: int
    classes: List[str]
    class_distribution: Dict[str, int]
    image_sizes: List[Tuple[int, int]]
    aspect_ratios: List[float]
    annotation_density: float
    average_objects_per_image: float


class DatasetStatisticsAnalyzer:
    """
    数据集统计分析器
    """

    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self._total_analyses = 0

    def analyze_dataset(
        self, images_dir: str, labels_dir: str, classes: Optional[List[str]] = None
    ) -> DatasetStatistics:
        """
        分析数据集

        Args:
            images_dir: 图像目录
            labels_dir: 标签目录
            classes: 类别列表（可选）

        Returns:
            数据集统计信息
        """
        try:
            images_dir = Path(images_dir)
            labels_dir = Path(labels_dir)

            # 统计图像
            image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
            total_images = len(image_files)

            # 统计标注
            label_files = list(labels_dir.glob("*.txt"))
            total_annotations = 0
            class_counts = Counter()
            image_sizes = []
            aspect_ratios = []

            for label_file in label_files:
                image_file = images_dir / f"{label_file.stem}.jpg"
                if not image_file.exists():
                    image_file = images_dir / f"{label_file.stem}.png"

                if image_file.exists():
                    img = cv2.imread(str(image_file))
                    if img is not None:
                        h, w = img.shape[:2]
                        image_sizes.append((w, h))
                        aspect_ratios.append(w / h if h > 0 else 1.0)

                # 读取标注
                with open(label_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue

                        parts = line.split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            class_name = (
                                classes[class_id] if classes and class_id < len(classes) else f"class_{class_id}"
                            )
                            class_counts[class_name] += 1
                            total_annotations += 1

            # 计算统计信息
            average_objects_per_image = total_annotations / max(total_images, 1)
            
            # ✅ 新增：小目标与标注密度分析
            all_areas = []
            for label_file in label_files:
                img_file = images_dir / f"{label_file.stem}.jpg"
                if not img_file.exists(): img_file = images_dir / f"{label_file.stem}.png"
                if not img_file.exists(): continue
                
                img = cv2.imread(str(img_file))
                if img is None: continue
                h, w = img.shape[:2]
                img_area = w * h
                
                with open(label_file, "r") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            # YOLO 格式: cls x_c y_c w h (归一化)
                            bw, bh = float(parts[3]), float(parts[4])
                            all_areas.append(bw * bh) # 这是相对面积

            small_object_ratio = len([a for a in all_areas if a < 0.01]) / max(len(all_areas), 1)

            stats = DatasetStatistics(
                total_images=total_images,
                total_annotations=total_annotations,
                classes=classes or [],
                class_distribution=dict(class_counts),
                image_sizes=image_sizes,
                aspect_ratios=aspect_ratios,
                annotation_density=small_object_ratio, # 临时借用此字段存储小目标比例
                average_objects_per_image=average_objects_per_image,
            )
            
            # 扩展 stats 字典以包含更多信息
            stats_dict = stats.__dict__.copy()
            stats_dict["small_object_ratio"] = small_object_ratio

            self._total_analyses += 1
            return stats

        except Exception as e:
            self.logger.error(f"数据集分析失败: {e}")
            raise

    def generate_visualization(self, stats: DatasetStatistics, output_dir: str) -> Dict[str, str]:
        """
        生成可视化图表

        Args:
            stats: 统计信息
            output_dir: 输出目录

        Returns:
            生成的图表路径字典
        """
        if not MATPLOTLIB_AVAILABLE:
            self.logger.warning("matplotlib未安装，无法生成可视化")
            return {}

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        charts = {}

        try:
            # 类别分布图
            if stats.class_distribution:
                plt.figure(figsize=(12, 6))
                classes = list(stats.class_distribution.keys())
                counts = list(stats.class_distribution.values())

                plt.bar(classes, counts)
                plt.xlabel("Class")
                plt.ylabel("Count")
                plt.title("Class Distribution")
                plt.xticks(rotation=45, ha="right")
                plt.tight_layout()

                chart_path = output_dir / "class_distribution.png"
                plt.savefig(chart_path, dpi=150, bbox_inches="tight")
                plt.close()
                charts["class_distribution"] = str(chart_path)

            # 图像尺寸分布
            if stats.image_sizes:
                widths = [w for w, h in stats.image_sizes]
                heights = [h for w, h in stats.image_sizes]

                plt.figure(figsize=(10, 6))
                plt.scatter(widths, heights, alpha=0.5)
                plt.xlabel("Width")
                plt.ylabel("Height")
                plt.title("Image Size Distribution")
                plt.grid(True)

                chart_path = output_dir / "image_size_distribution.png"
                plt.savefig(chart_path, dpi=150, bbox_inches="tight")
                plt.close()
                charts["image_size"] = str(chart_path)

            # 宽高比分布
            if stats.aspect_ratios:
                plt.figure(figsize=(10, 6))
                plt.hist(stats.aspect_ratios, bins=30, edgecolor="black")
                plt.xlabel("Aspect Ratio (Width/Height)")
                plt.ylabel("Frequency")
                plt.title("Aspect Ratio Distribution")
                plt.grid(True)

                chart_path = output_dir / "aspect_ratio_distribution.png"
                plt.savefig(chart_path, dpi=150, bbox_inches="tight")
                plt.close()
                charts["aspect_ratio"] = str(chart_path)

            return charts

        except Exception as e:
            self.logger.error(f"生成可视化失败: {e}")
            return {}

    def export_statistics(self, stats: DatasetStatistics, output_path: str) -> bool:
        """
        导出统计信息

        Args:
            stats: 统计信息
            output_path: 输出路径

        Returns:
            是否成功
        """
        try:
            data = {
                "total_images": stats.total_images,
                "total_annotations": stats.total_annotations,
                "classes": stats.classes,
                "class_distribution": stats.class_distribution,
                "average_objects_per_image": stats.average_objects_per_image,
                "annotation_density": stats.annotation_density,
                "image_size_stats": {
                    "min": (
                        (min([w for w, h in stats.image_sizes]), min([h for w, h in stats.image_sizes]))
                        if stats.image_sizes
                        else None
                    ),
                    "max": (
                        (max([w for w, h in stats.image_sizes]), max([h for w, h in stats.image_sizes]))
                        if stats.image_sizes
                        else None
                    ),
                    "average": (
                        (np.mean([w for w, h in stats.image_sizes]), np.mean([h for w, h in stats.image_sizes]))
                        if stats.image_sizes
                        else None
                    ),
                },
                "aspect_ratio_stats": {
                    "min": min(stats.aspect_ratios) if stats.aspect_ratios else None,
                    "max": max(stats.aspect_ratios) if stats.aspect_ratios else None,
                    "average": np.mean(stats.aspect_ratios) if stats.aspect_ratios else None,
                },
            }

            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            self.logger.info(f"统计信息已导出: {output_path}")
            return True

        except Exception as e:
            self.logger.error(f"导出统计信息失败: {e}")
            return False

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {"total_analyses": self._total_analyses}


def create_dataset_statistics_analyzer(logger: Optional[logging.Logger] = None) -> DatasetStatisticsAnalyzer:
    """创建数据集统计分析器实例"""
    return DatasetStatisticsAnalyzer(logger=logger)
