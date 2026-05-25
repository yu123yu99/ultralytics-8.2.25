#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
课程学习模块
按难度自动排序训练样本，实现渐进式训练
"""

import os
import logging
import numpy as np
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path
from dataclasses import dataclass
from collections import defaultdict
import cv2


@dataclass
class SampleDifficulty:
    """样本难度信息"""

    image_path: str
    label_path: str
    difficulty_score: float
    factors: Dict[str, float]  # 难度因子
    metadata: Dict[str, Any] = None


class CurriculumLearning:
    """
    课程学习管理器
    按难度排序样本，实现渐进式训练
    """

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        初始化课程学习管理器

        Args:
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)

        # 难度评估因子权重
        self.weights = {
            "object_count": 0.2,
            "object_size": 0.25,
            "object_density": 0.15,
            "occlusion": 0.15,
            "image_complexity": 0.15,
            "class_diversity": 0.1,
        }

        # 统计信息
        self._total_samples_analyzed = 0
        self._total_curriculums_created = 0

    def analyze_dataset(
        self, images_dir: str, labels_dir: str, sample_size: Optional[int] = None
    ) -> List[SampleDifficulty]:
        """
        分析数据集，计算每个样本的难度

        Args:
            images_dir: 图像目录
            labels_dir: 标签目录
            sample_size: 采样数量（None则分析全部）

        Returns:
            样本难度列表（已排序）
        """
        self.logger.info(f"开始分析数据集难度: {images_dir}")

        images_path = Path(images_dir)
        labels_path = Path(labels_dir)

        # 收集图像文件
        image_files = list(images_path.glob("*.jpg")) + list(images_path.glob("*.png"))

        if sample_size and len(image_files) > sample_size:
            import random

            image_files = random.sample(image_files, sample_size)
            self.logger.info(f"采样 {sample_size} 张图像进行分析")

        # 分析每个样本
        sample_difficulties = []

        for img_file in image_files:
            difficulty = self._analyze_sample(img_file, labels_path)
            if difficulty:
                sample_difficulties.append(difficulty)

        # 按难度排序（从易到难）
        sample_difficulties.sort(key=lambda x: x.difficulty_score)

        self._total_samples_analyzed += len(sample_difficulties)
        self.logger.info(f"数据集分析完成: {len(sample_difficulties)} 个样本")

        return sample_difficulties

    def _analyze_sample(self, image_file: Path, labels_path: Path) -> Optional[SampleDifficulty]:
        """
        分析单个样本的难度

        Args:
            image_file: 图像文件路径
            labels_path: 标签目录路径

        Returns:
            样本难度信息
        """
        try:
            # 读取图像
            img = cv2.imread(str(image_file))
            if img is None:
                return None

            h, w = img.shape[:2]
            img_area = w * h

            # 读取标签
            label_file = labels_path / f"{image_file.stem}.txt"
            if not label_file.exists():
                return None

            objects = self._parse_label_file(label_file, w, h)
            if not objects:
                return None

            # 计算难度因子
            factors = {}

            # 1. 物体数量（越多越难）
            object_count = len(objects)
            factors["object_count"] = min(object_count / 10.0, 1.0)  # 归一化到[0,1]

            # 2. 物体大小（越小越难）
            object_areas = []
            for obj in objects:
                _, x_center, y_center, width, height = obj
                obj_area = width * height * img_area
                object_areas.append(obj_area / img_area)  # 相对面积

            avg_object_size = np.mean(object_areas) if object_areas else 0.0
            factors["object_size"] = 1.0 - min(avg_object_size * 10, 1.0)  # 越小得分越高（越难）

            # 3. 物体密度（越高越难）
            factors["object_density"] = min(object_count / 5.0, 1.0)

            # 4. 遮挡程度（简化：基于物体重叠）
            occlusion_score = self._estimate_occlusion(objects, w, h)
            factors["occlusion"] = occlusion_score

            # 5. 图像复杂度（基于边缘和纹理）
            complexity = self._estimate_image_complexity(img)
            factors["image_complexity"] = complexity

            # 6. 类别多样性（类别越多越难）
            unique_classes = len(set(obj[0] for obj in objects))
            factors["class_diversity"] = min(unique_classes / 5.0, 1.0)

            # 计算总难度得分
            difficulty_score = sum(factors[key] * self.weights.get(key, 0.0) for key in factors)

            return SampleDifficulty(
                image_path=str(image_file),
                label_path=str(label_file),
                difficulty_score=difficulty_score,
                factors=factors,
                metadata={"object_count": object_count, "image_size": (w, h)},
            )

        except Exception as e:
            self.logger.warning(f"分析样本失败 {image_file}: {e}")
            return None

    def _parse_label_file(
        self, label_file: Path, img_w: int, img_h: int
    ) -> List[Tuple[int, float, float, float, float]]:
        """解析YOLO格式标签文件"""
        objects = []
        try:
            with open(label_file, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        objects.append((class_id, x_center, y_center, width, height))
        except Exception as e:
            self.logger.warning(f"解析标签文件失败 {label_file}: {e}")

        return objects

    def _estimate_occlusion(
        self, objects: List[Tuple[int, float, float, float, float]], img_w: int, img_h: int
    ) -> float:
        """
        估算遮挡程度

        Args:
            objects: 物体列表
            img_w: 图像宽度
            img_h: 图像高度

        Returns:
            遮挡得分 [0, 1]
        """
        if len(objects) < 2:
            return 0.0

        # 计算IoU（简化实现）
        total_overlap = 0.0
        total_objects = len(objects)

        for i in range(total_objects):
            for j in range(i + 1, total_objects):
                _, x1, y1, w1, h1 = objects[i]
                _, x2, y2, w2, h2 = objects[j]

                # 转换为像素坐标
                x1_min = (x1 - w1 / 2) * img_w
                y1_min = (y1 - h1 / 2) * img_h
                x1_max = (x1 + w1 / 2) * img_w
                y1_max = (y1 + h1 / 2) * img_h

                x2_min = (x2 - w2 / 2) * img_w
                y2_min = (y2 - h2 / 2) * img_h
                x2_max = (x2 + w2 / 2) * img_w
                y2_max = (y2 + h2 / 2) * img_h

                # 计算交集
                inter_x_min = max(x1_min, x2_min)
                inter_y_min = max(y1_min, y2_min)
                inter_x_max = min(x1_max, x2_max)
                inter_y_max = min(y1_max, y2_max)

                if inter_x_max > inter_x_min and inter_y_max > inter_y_min:
                    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
                    area1 = (x1_max - x1_min) * (y1_max - y1_min)
                    area2 = (x2_max - x2_min) * (y2_max - y2_min)
                    union_area = area1 + area2 - inter_area

                    if union_area > 0:
                        iou = inter_area / union_area
                        total_overlap += iou

        # 归一化
        max_possible_overlap = total_objects * (total_objects - 1) / 2
        occlusion_score = min(total_overlap / max_possible_overlap if max_possible_overlap > 0 else 0.0, 1.0)

        return occlusion_score

    def _estimate_image_complexity(self, img: np.ndarray) -> float:
        """
        估算图像复杂度

        Args:
            img: 图像数组

        Returns:
            复杂度得分 [0, 1]
        """
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # 使用边缘检测估算复杂度
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges > 0) / edges.size

            # 使用纹理（方差）
            texture_variance = np.var(gray)
            texture_score = min(texture_variance / 1000.0, 1.0)

            # 组合得分
            complexity = edge_density * 0.6 + texture_score * 0.4

            return min(complexity, 1.0)

        except Exception as e:
            self.logger.warning(f"估算图像复杂度失败: {e}")
            return 0.5  # 默认中等复杂度

    def create_curriculum(
        self, sample_difficulties: List[SampleDifficulty], num_stages: int = 5, strategy: str = "linear"
    ) -> Dict[int, List[str]]:
        """
        创建课程学习计划

        Args:
            sample_difficulties: 样本难度列表（已排序）
            num_stages: 阶段数量
            strategy: 分配策略 ('linear', 'exponential', 'adaptive')

        Returns:
            课程计划 {stage: [image_paths]}
        """
        self.logger.info(f"创建课程学习计划: {num_stages} 个阶段, 策略={strategy}")

        total_samples = len(sample_difficulties)
        curriculum = {}

        if strategy == "linear":
            # 线性分配
            samples_per_stage = total_samples // num_stages
            for stage in range(num_stages):
                start_idx = stage * samples_per_stage
                end_idx = start_idx + samples_per_stage if stage < num_stages - 1 else total_samples
                curriculum[stage] = [sd.image_path for sd in sample_difficulties[start_idx:end_idx]]

        elif strategy == "exponential":
            # 指数分配（前期少，后期多）
            ratios = [2**i for i in range(num_stages)]
            total_ratio = sum(ratios)

            current_idx = 0
            for stage in range(num_stages):
                stage_ratio = ratios[stage] / total_ratio
                stage_size = int(total_samples * stage_ratio)
                end_idx = min(current_idx + stage_size, total_samples)
                curriculum[stage] = [sd.image_path for sd in sample_difficulties[current_idx:end_idx]]
                current_idx = end_idx

        elif strategy == "adaptive":
            # 自适应分配（基于难度分布）
            difficulty_scores = [sd.difficulty_score for sd in sample_difficulties]
            thresholds = np.linspace(0, 1, num_stages + 1)

            for stage in range(num_stages):
                stage_samples = [
                    sd.image_path
                    for sd in sample_difficulties
                    if thresholds[stage] <= sd.difficulty_score < thresholds[stage + 1]
                ]
                curriculum[stage] = stage_samples

        # 记录统计信息
        for stage, paths in curriculum.items():
            self.logger.info(f"阶段 {stage + 1}: {len(paths)} 个样本")

        self._total_curriculums_created += 1

        return curriculum

    def get_training_schedule(
        self, curriculum: Dict[int, List[str]], epochs_per_stage: int = 10, warmup_epochs: int = 3
    ) -> Dict[str, Any]:
        """
        生成训练计划

        Args:
            curriculum: 课程计划
            epochs_per_stage: 每个阶段的训练轮数
            warmup_epochs: 预热轮数

        Returns:
            训练计划配置
        """
        schedule = {
            "total_stages": len(curriculum),
            "epochs_per_stage": epochs_per_stage,
            "warmup_epochs": warmup_epochs,
            "total_epochs": len(curriculum) * epochs_per_stage + warmup_epochs,
            "stages": {},
        }

        for stage, image_paths in curriculum.items():
            schedule["stages"][stage] = {
                "image_paths": image_paths,
                "num_samples": len(image_paths),
                "start_epoch": stage * epochs_per_stage + warmup_epochs,
                "end_epoch": (stage + 1) * epochs_per_stage + warmup_epochs,
            }

        self.logger.info(f"训练计划生成完成: {schedule['total_epochs']} 轮, {schedule['total_stages']} 个阶段")

        return schedule

    def export_curriculum(self, curriculum: Dict[int, List[str]], output_path: str):
        """
        导出课程计划

        Args:
            curriculum: 课程计划
            output_path: 输出路径
        """
        import json

        data = {
            "stages": {str(stage): paths for stage, paths in curriculum.items()},
            "total_stages": len(curriculum),
            "total_samples": sum(len(paths) for paths in curriculum.values()),
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        self.logger.info(f"课程计划已导出: {output_path}")

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息

        Returns:
            统计字典
        """
        return {
            "total_samples_analyzed": self._total_samples_analyzed,
            "total_curriculums_created": self._total_curriculums_created,
        }


def create_curriculum_learning(logger: Optional[logging.Logger] = None) -> CurriculumLearning:
    """
    创建课程学习管理器实例

    Args:
        logger: 日志记录器

    Returns:
        CurriculumLearning实例
    """
    return CurriculumLearning(logger)
