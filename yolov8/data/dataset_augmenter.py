#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集增强工具模块
自动增强数据集，生成更多训练样本
"""

import cv2
import numpy as np
import logging
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import shutil
import random
from yolov8.utils.data.augmentation_pipeline import AugmentationPipeline, create_augmentation_pipeline


class DatasetAugmenter:
    """
    数据集增强器
    自动增强数据集图像和标注
    """
    
    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        output_images_dir: Optional[str] = None,
        output_labels_dir: Optional[str] = None,
        augmentation_config: Optional[Dict[str, Any]] = None,
        logger: Optional[logging.Logger] = None
    ):
        """
        初始化数据集增强器
        
        Args:
            images_dir: 输入图像目录
            labels_dir: 输入标签目录
            output_images_dir: 输出图像目录
            output_labels_dir: 输出标签目录
            augmentation_config: 增强配置
            logger: 日志记录器
        """
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.output_images_dir = Path(output_images_dir) if output_images_dir else self.images_dir.parent / 'augmented_images'
        self.output_labels_dir = Path(output_labels_dir) if output_labels_dir else self.labels_dir.parent / 'augmented_labels'
        
        self.logger = logger or logging.getLogger(__name__)
        
        # 创建输出目录
        self.output_images_dir.mkdir(parents=True, exist_ok=True)
        self.output_labels_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化增强管道
        self.augmentation_pipeline = create_augmentation_pipeline(
            config=augmentation_config,
            logger=self.logger
        )
        
        # ✅ 新增：增强统计
        self._total_augmentations = 0
        self._successful_augmentations = 0
        self._failed_augmentations = 0
        self._total_images_augmented = 0
    
    def augment_dataset(
        self,
        num_augmentations_per_image: int = 1,
        copy_original: bool = True
    ) -> Dict[str, Any]:
        """
        增强数据集
        
        Args:
            num_augmentations_per_image: 每张图像的增强次数
            copy_original: 是否复制原始图像
            
        Returns:
            增强结果字典
        """
        self.logger.info(f"开始数据集增强: {num_augmentations_per_image} 次/图像")
        
        if num_augmentations_per_image < 0:
            raise ValueError("num_augmentations_per_image must be non-negative")

        image_files = list(self.images_dir.glob('*.jpg')) + list(self.images_dir.glob('*.png'))
        total_images = len(image_files)
        
        augmented_count = 0
        failed_count = 0
        
        for img_file in image_files:
            try:
                # 复制原始图像（如果需要）
                if copy_original:
                    shutil.copy2(img_file, self.output_images_dir / img_file.name)
                    label_file = self.labels_dir / f"{img_file.stem}.txt"
                    if label_file.exists():
                        shutil.copy2(label_file, self.output_labels_dir / f"{img_file.stem}.txt")
                
                # 增强图像
                for i in range(num_augmentations_per_image):
                    augmented_img = self._augment_image(img_file)
                    if augmented_img is not None:
                        aug_name = f"{img_file.stem}_aug{i}{img_file.suffix}"
                        aug_path = self.output_images_dir / aug_name
                        cv2.imwrite(str(aug_path), augmented_img)
                        
                        # 复制标签（增强不改变标注位置）
                        label_file = self.labels_dir / f"{img_file.stem}.txt"
                        if label_file.exists():
                            aug_label_path = self.output_labels_dir / f"{Path(aug_name).stem}.txt"  # ✅ 修复：使用 Path() 包装
                            shutil.copy2(label_file, aug_label_path)
                        
                        augmented_count += 1
                        self._successful_augmentations += 1
                    else:
                        failed_count += 1
                        self._failed_augmentations += 1
                
                self._total_images_augmented += 1
                
            except Exception as e:
                self.logger.error(f"增强图像失败 {img_file}: {e}")
                failed_count += 1
                self._failed_augmentations += 1
        
        self._total_augmentations += total_images * num_augmentations_per_image
        
        result = {
            'total_images': total_images,
            'augmented_images': augmented_count,
            'failed_augmentations': failed_count,
            'output_images_dir': str(self.output_images_dir),
            'output_labels_dir': str(self.output_labels_dir)
        }
        
        self.logger.info(f"数据集增强完成: {augmented_count} 张增强图像")
        return result
    
    def _augment_image(self, image_path: Path) -> Optional[np.ndarray]:
        """
        增强单张图像
        
        Args:
            image_path: 图像路径
            
        Returns:
            增强后的图像或None
        """
        try:
            image = cv2.imread(str(image_path))
            if image is None:
                return None
            
            # 使用增强管道处理
            augmented = self.augmentation_pipeline.process(image)
            return augmented
            
        except Exception as e:
            self.logger.error(f"增强图像失败 {image_path}: {e}")
            return None
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取增强统计信息
        
        Returns:
            统计字典
        """
        return {
            'total_augmentations': self._total_augmentations,
            'successful_augmentations': self._successful_augmentations,
            'failed_augmentations': self._failed_augmentations,
            'success_rate': self._successful_augmentations / self._total_augmentations if self._total_augmentations > 0 else 0.0,
            'total_images_augmented': self._total_images_augmented
        }
    
    def reset_statistics(self):
        """重置统计信息"""
        self._total_augmentations = 0
        self._successful_augmentations = 0
        self._failed_augmentations = 0
        self._total_images_augmented = 0
        self.logger.info("数据集增强器统计信息已重置。")
    
    def __enter__(self):
        """上下文管理器入口"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        if self.logger:
            self.logger.info("数据集增强器退出。")
        return False


def create_dataset_augmenter(
    images_dir: str,
    labels_dir: str,
    output_images_dir: Optional[str] = None,
    output_labels_dir: Optional[str] = None,
    augmentation_config: Optional[Dict[str, Any]] = None,
    logger: Optional[logging.Logger] = None
) -> DatasetAugmenter:
    """
    创建数据集增强器实例
    
    Args:
        images_dir: 输入图像目录
        labels_dir: 输入标签目录
        output_images_dir: 输出图像目录
        output_labels_dir: 输出标签目录
        augmentation_config: 增强配置
        logger: 日志记录器
        
    Returns:
        DatasetAugmenter实例
    """
    return DatasetAugmenter(
        images_dir, labels_dir, output_images_dir, output_labels_dir,
        augmentation_config, logger
    )
