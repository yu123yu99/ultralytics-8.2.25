#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据增强策略自动选择模块
基于数据集特征自动选择增强策略
"""

import logging
from typing import Dict, List, Optional, Any
from pathlib import Path
from dataclasses import dataclass


@dataclass
class AugmentationStrategy:
    """增强策略"""

    name: str
    parameters: Dict[str, Any]
    score: float = 0.0


class AutoAugmentationSelector:
    """
    自动增强策略选择器
    """

    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)

    def select_strategy(self, images_dir: str, labels_dir: str, sample_size: int = 100) -> List[AugmentationStrategy]:
        """
        自动选择增强策略

        Args:
            images_dir: 图像目录
            labels_dir: 标签目录
            sample_size: 采样大小

        Returns:
            推荐的增强策略列表
        """
        try:
            from yolov8.data.quality_checker import DatasetQualityChecker

            self.logger.info("分析数据集特征...")

            checker = DatasetQualityChecker(images_dir, labels_dir, logger=self.logger)
            quality_result = checker.check_dataset_quality()

            # 基于数据集特征推荐策略
            strategies = []

            # 如果类别不平衡，推荐类别平衡增强
            if quality_result.get("class_distribution", {}).get("imbalance_score", 0) > 0.5:
                strategies.append(
                    AugmentationStrategy(name="class_balance", parameters={"weighted_sampling": True}, score=0.8)
                )

            # 如果图像质量较低，推荐质量增强
            if quality_result.get("image_quality", {}).get("average_score", 100) < 70:
                strategies.append(
                    AugmentationStrategy(
                        name="quality_enhancement", parameters={"brightness": 0.2, "contrast": 0.2}, score=0.7
                    )
                )

            # 默认推荐基础增强
            strategies.append(
                AugmentationStrategy(
                    name="basic_augmentation", parameters={"flip": 0.5, "rotate": 10, "scale": 0.2}, score=0.6
                )
            )

            # 按评分排序
            strategies.sort(key=lambda x: x.score, reverse=True)

            self.logger.info(f"推荐 {len(strategies)} 个增强策略")
            return strategies

        except Exception as e:
            self.logger.error(f"自动选择增强策略失败: {e}")
            return []


def create_auto_augmentation_selector(logger: Optional[logging.Logger] = None) -> AutoAugmentationSelector:
    """创建自动增强策略选择器实例"""
    return AutoAugmentationSelector(logger=logger)
