#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
主动学习系统
自动选择最有价值的样本进行标注，最大化标注效率
"""

import os
import logging
import numpy as np
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path
from dataclasses import dataclass, field
from collections import defaultdict
import cv2

from yolov8.utils.data.image_extensions import iter_image_files


@dataclass
class SampleScore:
    """样本评分"""

    image_path: str
    score: float
    uncertainty: float
    diversity: float
    representativeness: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ActiveLearningConfig:
    """主动学习配置"""

    strategy: str  # 'uncertainty', 'diversity', 'representative', 'hybrid'
    num_samples: int  # 每轮选择的样本数
    uncertainty_threshold: float = 0.5
    diversity_weight: float = 0.3
    uncertainty_weight: float = 0.5
    representativeness_weight: float = 0.2


class ActiveLearningSelector:
    """
    主动学习选择器
    自动选择最有价值的样本进行标注
    """

    def __init__(self, model_path: str, logger: Optional[logging.Logger] = None):
        """
        初始化主动学习选择器

        Args:
            model_path: 模型路径
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        self.model_path = model_path
        self.model = None

        # 已标注样本
        self.labeled_samples: List[str] = []

        # 未标注样本池
        self.unlabeled_pool: List[str] = []

        # 样本特征缓存
        self.sample_features: Dict[str, np.ndarray] = {}

        # 统计信息
        self._total_selections = 0
        self._total_rounds = 0

    def _load_model(self):
        """加载模型"""
        if self.model is None:
            try:
                from ultralytics import YOLO

                self.model = YOLO(self.model_path)
                self.logger.info(f"模型已加载: {self.model_path}")
            except Exception as e:
                self.logger.error(f"加载模型失败: {e}")
                raise

    def initialize_pool(self, images_dir: str, labels_dir: Optional[str] = None):
        """
        初始化样本池

        Args:
            images_dir: 图像目录
            labels_dir: 标签目录（None则所有样本视为未标注）
        """
        self.logger.info(f"初始化样本池: {images_dir}")

        images_path = Path(images_dir)
        image_files = iter_image_files(images_path)

        if labels_dir:
            labels_path = Path(labels_dir)
            # 区分已标注和未标注
            for img_file in image_files:
                label_file = labels_path / f"{img_file.stem}.txt"
                if label_file.exists():
                    self.labeled_samples.append(str(img_file))
                else:
                    self.unlabeled_pool.append(str(img_file))
        else:
            # 所有样本都视为未标注
            self.unlabeled_pool = [str(f) for f in image_files]

        self.logger.info(f"样本池初始化完成: {len(self.labeled_samples)} 已标注, {len(self.unlabeled_pool)} 未标注")

    def select_samples(
        self,
        num_samples: int,
        strategy: str = "hybrid",
        uncertainty_weight: float = 0.5,
        diversity_weight: float = 0.3,
        representativeness_weight: float = 0.2,
    ) -> List[SampleScore]:
        """
        选择最有价值的样本

        Args:
            num_samples: 选择的样本数
            strategy: 选择策略 ('uncertainty', 'diversity', 'representative', 'hybrid')
            uncertainty_weight: 不确定性权重
            diversity_weight: 多样性权重
            representativeness_weight: 代表性权重

        Returns:
            选中的样本评分列表
        """
        if not self.unlabeled_pool:
            self.logger.warning("未标注样本池为空")
            return []

        self._load_model()

        self.logger.info(f"开始选择样本: 策略={strategy}, 数量={num_samples}")

        # 计算所有未标注样本的评分
        sample_scores = []

        for img_path in self.unlabeled_pool:
            score = self._calculate_sample_score(
                img_path, strategy, uncertainty_weight, diversity_weight, representativeness_weight
            )
            if score:
                sample_scores.append(score)

        # 按评分排序
        sample_scores.sort(key=lambda x: x.score, reverse=True)

        # 选择前N个
        selected = sample_scores[:num_samples]

        self._total_selections += len(selected)
        self._total_rounds += 1

        self.logger.info(f"样本选择完成: 选择了 {len(selected)} 个样本")

        return selected

    def _calculate_sample_score(
        self,
        image_path: str,
        strategy: str,
        uncertainty_weight: float,
        diversity_weight: float,
        representativeness_weight: float,
    ) -> Optional[SampleScore]:
        """
        计算样本评分

        Args:
            image_path: 图像路径
            strategy: 选择策略
            uncertainty_weight: 不确定性权重
            diversity_weight: 多样性权重
            representativeness_weight: 代表性权重

        Returns:
            样本评分
        """
        try:
            # 1. 计算不确定性
            uncertainty = self._calculate_uncertainty(image_path)

            # 2. 计算多样性
            diversity = self._calculate_diversity(image_path)

            # 3. 计算代表性
            representativeness = self._calculate_representativeness(image_path)

            # 4. 综合评分
            if strategy == "uncertainty":
                score = uncertainty
            elif strategy == "diversity":
                score = diversity
            elif strategy == "representative":
                score = representativeness
            else:  # hybrid
                score = (
                    uncertainty * uncertainty_weight
                    + diversity * diversity_weight
                    + representativeness * representativeness_weight
                )

            return SampleScore(
                image_path=image_path,
                score=score,
                uncertainty=uncertainty,
                diversity=diversity,
                representativeness=representativeness,
                metadata={},
            )

        except Exception as e:
            self.logger.warning(f"计算样本评分失败 {image_path}: {e}")
            return None

    def _calculate_uncertainty(self, image_path: str) -> float:
        """
        计算样本不确定性（基于模型预测的熵）

        Args:
            image_path: 图像路径

        Returns:
            不确定性得分 [0, 1]，越高越不确定
        """
        try:
            results = self.model.predict(image_path, verbose=False)

            if not results or len(results) == 0:
                return 1.0

            result = results[0]
            if result.boxes is None or len(result.boxes) == 0:
                return 1.0

            # ✅ 增强：使用熵 (Entropy) 来衡量不确定性
            # 获取所有框的平均置信度作为基础，并考虑预测的离散度
            confidences = result.boxes.conf.cpu().numpy()
            if len(confidences) == 0:
                return 1.0
            
            avg_confidence = np.mean(confidences)
            
            # 使用简单的熵公式改进不确定性：-p*log(p) - (1-p)*log(1-p)
            # 这里简化为基于置信度偏离 0.5 的程度
            uncertainties = 1.0 - np.abs(confidences - 0.5) * 2.0
            uncertainty = np.mean(uncertainties)

            # 考虑检测框数量：数量异常多通常也意味着模型困惑
            num_detections = len(confidences)
            if num_detections > 50: # 太密集的检测通常是误检
                uncertainty = min(1.0, uncertainty + 0.2)

            return float(uncertainty)

        except Exception as e:
            self.logger.warning(f"计算不确定性失败 {image_path}: {e}")
            return 0.5

    def _get_image_feature(self, image_path: str) -> Optional[np.ndarray]:
        """获取并缓存图像特征"""
        if image_path in self.sample_features:
            return self.sample_features[image_path]

        try:
            img = cv2.imread(image_path)
            if img is None:
                return None
            
            # 使用颜色直方图作为特征
            hist = cv2.calcHist([img], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
            hist = hist.flatten()
            hist = hist / (hist.sum() + 1e-6)
            
            self.sample_features[image_path] = hist
            return hist
        except Exception:
            return None

    def _calculate_diversity(self, image_path: str) -> float:
        """
        计算样本多样性（与已标注样本的差异，使用缓存）
        """
        try:
            hist = self._get_image_feature(image_path)
            if hist is None:
                return 0.5

            if not self.labeled_samples:
                return 1.0

            max_similarity = 0.0
            # 抽样对比以提升效率
            check_samples = self.labeled_samples if len(self.labeled_samples) < 50 else np.random.choice(self.labeled_samples, 50, replace=False)

            for labeled_path in check_samples:
                labeled_hist = self._get_image_feature(labeled_path)
                if labeled_hist is None:
                    continue

                similarity = np.dot(hist, labeled_hist) / (
                    np.linalg.norm(hist) * np.linalg.norm(labeled_hist) + 1e-6
                )
                max_similarity = max(max_similarity, similarity)

            return float(1.0 - max_similarity)

        except Exception as e:
            self.logger.warning(f"计算多样性失败 {image_path}: {e}")
            return 0.5

    def _calculate_representativeness(self, image_path: str) -> float:
        """
        计算样本代表性（在未标注池中的代表性）

        Args:
            image_path: 图像路径

        Returns:
            代表性得分 [0, 1]，越高越有代表性
        """
        try:
            # 提取图像特征
            img = cv2.imread(image_path)
            if img is None:
                return 0.5

            hist = cv2.calcHist([img], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
            hist = hist.flatten()
            hist = hist / (hist.sum() + 1e-6)

            # 与未标注池中的其他样本比较
            if len(self.unlabeled_pool) < 2:
                return 1.0

            similarities = []
            for other_path in self.unlabeled_pool[:100]:  # 只比较前100个
                if other_path == image_path:
                    continue

                try:
                    other_img = cv2.imread(other_path)
                    if other_img is None:
                        continue

                    other_hist = cv2.calcHist([other_img], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
                    other_hist = other_hist.flatten()
                    other_hist = other_hist / (other_hist.sum() + 1e-6)

                    similarity = np.dot(hist, other_hist) / (np.linalg.norm(hist) * np.linalg.norm(other_hist) + 1e-6)
                    similarities.append(similarity)
                except Exception:
                    continue

            if not similarities:
                return 0.5

            # 代表性 = 平均相似度（与未标注池相似度高，说明有代表性）
            representativeness = np.mean(similarities)

            return float(representativeness)

        except Exception as e:
            self.logger.warning(f"计算代表性失败 {image_path}: {e}")
            return 0.5

    def update_labeled_samples(self, image_paths: List[str]):
        """
        更新已标注样本列表

        Args:
            image_paths: 新标注的图像路径列表
        """
        for img_path in image_paths:
            if img_path in self.unlabeled_pool:
                self.unlabeled_pool.remove(img_path)
            if img_path not in self.labeled_samples:
                self.labeled_samples.append(img_path)

        self.logger.info(f"已更新标注状态: {len(image_paths)} 个样本")

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息

        Returns:
            统计字典
        """
        return {
            "total_selections": self._total_selections,
            "total_rounds": self._total_rounds,
            "labeled_samples_count": len(self.labeled_samples),
            "unlabeled_pool_count": len(self.unlabeled_pool),
            "labeling_progress": (
                len(self.labeled_samples) / (len(self.labeled_samples) + len(self.unlabeled_pool)) * 100
                if (len(self.labeled_samples) + len(self.unlabeled_pool)) > 0
                else 0.0
            ),
        }

    def export_selection_report(self, selected_samples: List[SampleScore], output_path: str):
        """
        导出选择报告

        Args:
            selected_samples: 选中的样本列表
            output_path: 输出路径
        """
        import json

        data = {
            "selection_round": self._total_rounds,
            "num_selected": len(selected_samples),
            "samples": [
                {
                    "image_path": s.image_path,
                    "score": s.score,
                    "uncertainty": s.uncertainty,
                    "diversity": s.diversity,
                    "representativeness": s.representativeness,
                }
                for s in selected_samples
            ],
            "statistics": self.get_statistics(),
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        self.logger.info(f"选择报告已导出: {output_path}")


def create_active_learning_selector(model_path: str, logger: Optional[logging.Logger] = None) -> ActiveLearningSelector:
    """
    创建主动学习选择器实例

    Args:
        model_path: 模型路径
        logger: 日志记录器

    Returns:
        ActiveLearningSelector实例
    """
    return ActiveLearningSelector(model_path, logger)
