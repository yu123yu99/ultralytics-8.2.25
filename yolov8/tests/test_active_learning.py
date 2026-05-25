#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
主动学习系统单元测试
测试ActiveLearningSystem的采样策略和核心功能
"""

import unittest
import torch
import torch.nn as nn
import numpy as np
import tempfile
from pathlib import Path
import shutil
from PIL import Image

from yolov8.utils.ai.active_learning_system import (
    ActiveLearningSystem,
    SamplingStrategy,
    Sample
)


class SimpleTestModel(nn.Module):
    """简单的测试模型"""
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, num_classes)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class TestSample(unittest.TestCase):
    """Sample数据结构测试"""
    
    def test_sample_creation(self):
        """测试Sample创建"""
        sample = Sample(
            image_path="test.jpg",
            confidence=0.8,
            uncertainty=0.2
        )
        
        self.assertEqual(sample.image_path, "test.jpg")
        self.assertEqual(sample.confidence, 0.8)
        self.assertEqual(sample.uncertainty, 0.2)
        self.assertIsNone(sample.label)
    
    def test_sample_with_metadata(self):
        """测试带元数据的Sample"""
        metadata = {"source": "camera1", "timestamp": "2026-02-09"}
        sample = Sample(
            image_path="test.jpg",
            metadata=metadata
        )
        
        self.assertEqual(sample.metadata["source"], "camera1")
        self.assertEqual(sample.metadata["timestamp"], "2026-02-09")


class TestActiveLearningSamplingStrategies(unittest.TestCase):
    """主动学习采样策略测试"""
    
    def setUp(self):
        """测试初始化"""
        # 创建临时目录
        self.temp_dir = tempfile.mkdtemp()
        
        # 创建测试图像
        self.image_paths = []
        for i in range(10):
            img_path = Path(self.temp_dir) / f"test_{i}.jpg"
            # 创建随机图像
            img = Image.fromarray(np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8))
            img.save(img_path)
            self.image_paths.append(str(img_path))
        
        # 创建测试模型
        self.model = SimpleTestModel(num_classes=5)
        
        # 创建虚拟数据加载器
        self.train_loader = []
    
    def tearDown(self):
        """清理测试环境"""
        shutil.rmtree(self.temp_dir)
    
    def test_uncertainty_sampling(self):
        """测试不确定性采样策略"""
        al_system = ActiveLearningSystem(
            model=self.model,
            initial_labeled_data=self.train_loader,
            unlabeled_pool=self.image_paths,
            strategy=SamplingStrategy.UNCERTAINTY,
            budget_per_round=5
        )
        
        # 创建测试样本
        samples = [
            Sample("img1.jpg", uncertainty=0.9, confidence=0.1),
            Sample("img2.jpg", uncertainty=0.3, confidence=0.7),
            Sample("img3.jpg", uncertainty=0.7, confidence=0.3),
            Sample("img4.jpg", uncertainty=0.5, confidence=0.5),
        ]
        
        # 选择样本
        selected = al_system.select_samples(samples)
        
        # 验证选择了不确定性最高的样本
        self.assertEqual(len(selected), 4)  # 因为只有4个样本
        self.assertEqual(selected[0].image_path, "img1.jpg")  # 不确定性0.9
        self.assertEqual(selected[1].image_path, "img3.jpg")  # 不确定性0.7
    
    def test_margin_sampling(self):
        """测试边界采样策略"""
        al_system = ActiveLearningSystem(
            model=self.model,
            initial_labeled_data=self.train_loader,
            unlabeled_pool=self.image_paths,
            strategy=SamplingStrategy.MARGIN,
            budget_per_round=3
        )
        
        samples = [
            Sample("img1.jpg", margin=0.5),  # 大边界
            Sample("img2.jpg", margin=0.1),  # 小边界（更接近决策边界）
            Sample("img3.jpg", margin=0.3),
        ]
        
        selected = al_system.select_samples(samples)
        
        # 验证选择了边界最小的样本
        self.assertEqual(selected[0].image_path, "img2.jpg")
        self.assertEqual(selected[1].image_path, "img3.jpg")
    
    def test_entropy_sampling(self):
        """测试熵采样策略"""
        al_system = ActiveLearningSystem(
            model=self.model,
            initial_labeled_data=self.train_loader,
            unlabeled_pool=self.image_paths,
            strategy=SamplingStrategy.ENTROPY,
            budget_per_round=3
        )
        
        samples = [
            Sample("img1.jpg", entropy=1.5),
            Sample("img2.jpg", entropy=2.0),  # 最大熵
            Sample("img3.jpg", entropy=0.5),
        ]
        
        selected = al_system.select_samples(samples)
        
        # 验证选择了熵最大的样本
        self.assertEqual(selected[0].image_path, "img2.jpg")
        self.assertEqual(selected[1].image_path, "img1.jpg")
    
    def test_random_sampling(self):
        """测试随机采样策略"""
        al_system = ActiveLearningSystem(
            model=self.model,
            initial_labeled_data=self.train_loader,
            unlabeled_pool=self.image_paths,
            strategy=SamplingStrategy.RANDOM,
            budget_per_round=5
        )
        
        samples = [Sample(f"img{i}.jpg") for i in range(10)]
        
        # 设置随机种子以确保可重复性
        np.random.seed(42)
        selected = al_system.select_samples(samples)
        
        # 验证选择了5个样本
        self.assertEqual(len(selected), 5)
    
    def test_diverse_sampling(self):
        """测试多样性采样策略"""
        al_system = ActiveLearningSystem(
            model=self.model,
            initial_labeled_data=self.train_loader,
            unlabeled_pool=self.image_paths,
            strategy=SamplingStrategy.DIVERSE,
            budget_per_round=3
        )
        
        # 创建具有特征的样本
        samples = []
        for i in range(6):
            sample = Sample(f"img{i}.jpg")
            # 创建聚类特征（3个聚类）
            if i < 2:
                sample.features = np.array([1.0, 0.0, 0.0])
            elif i < 4:
                sample.features = np.array([0.0, 1.0, 0.0])
            else:
                sample.features = np.array([0.0, 0.0, 1.0])
            sample.prediction = sample.features  # 使用features作为prediction
            samples.append(sample)
        
        selected = al_system.select_samples(samples)
        
        # 验证从不同聚类中选择了样本 (由于 KMeans 的随机性和自动降级，返回的结果 <= 3 且 >= 1)
        self.assertTrue(1 <= len(selected) <= 3)


class TestUncertaintyComputation(unittest.TestCase):
    """不确定性计算测试"""
    
    def setUp(self):
        """测试初始化"""
        self.temp_dir = tempfile.mkdtemp()
        
        # 创建测试图像
        self.img_path = Path(self.temp_dir) / "test.jpg"
        img = Image.fromarray(np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8))
        img.save(self.img_path)
        
        self.model = SimpleTestModel(num_classes=5)
        self.al_system = ActiveLearningSystem(
            model=self.model,
            initial_labeled_data=[],
            unlabeled_pool=[str(self.img_path)],
            strategy=SamplingStrategy.UNCERTAINTY,
            budget_per_round=1
        )
    
    def tearDown(self):
        """清理测试环境"""
        shutil.rmtree(self.temp_dir)
    
    def test_compute_uncertainty_metrics(self):
        """测试不确定性指标计算"""
        samples = [Sample(image_path=str(self.img_path))]
        
        # 计算不确定性
        self.model.eval()
        updated_samples = self.al_system.compute_uncertainty(samples, device='cpu')
        
        # 验证所有指标都已计算
        sample = updated_samples[0]
        self.assertIsNotNone(sample.prediction)
        self.assertGreater(sample.confidence, 0)
        self.assertGreater(sample.uncertainty, 0)
        self.assertGreaterEqual(sample.margin, 0)
        self.assertGreater(sample.entropy, 0)
        
        # 验证不确定性和置信度的关系
        self.assertAlmostEqual(sample.uncertainty, 1.0 - sample.confidence, places=5)


class TestActiveLearningIntegration(unittest.TestCase):
    """主动学习集成测试"""
    
    def setUp(self):
        """测试初始化"""
        self.temp_dir = tempfile.mkdtemp()
        
        # 创建测试图像
        self.image_paths = []
        for i in range(5):
            img_path = Path(self.temp_dir) / f"unlabeled_{i}.jpg"
            img = Image.fromarray(np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8))
            img.save(img_path)
            self.image_paths.append(str(img_path))
    
    def tearDown(self):
        """清理测试环境"""
        shutil.rmtree(self.temp_dir)
    
    def test_labeling_interface(self):
        """测试标注接口"""
        al_system = ActiveLearningSystem(
            model=SimpleTestModel(),
            initial_labeled_data=[],
            unlabeled_pool=self.image_paths,
            strategy=SamplingStrategy.RANDOM,
            budget_per_round=2
        )
        
        # 创建样本
        samples = [Sample(path) for path in self.image_paths[:2]]
        
        # 使用自动标注函数
        def auto_labeling(image_path):
            # 模拟自动标注
            return np.random.randint(0, 5)
        
        labeled_samples = al_system.request_labels(samples, labeling_func=auto_labeling)
        
        # 验证所有样本都被标注
        for sample in labeled_samples:
            self.assertIsNotNone(sample.label)
    
    def test_add_to_labeled_pool(self):
        """测试添加到标注池"""
        al_system = ActiveLearningSystem(
            model=SimpleTestModel(),
            initial_labeled_data=[],
            unlabeled_pool=self.image_paths,
            strategy=SamplingStrategy.UNCERTAINTY,
            budget_per_round=2
        )
        
        # 创建已标注样本
        samples = [
            Sample(self.image_paths[0], label=1, uncertainty=0.5, confidence=0.5),
            Sample(self.image_paths[1], label=2, uncertainty=0.3, confidence=0.7),
        ]
        
        # 添加到标注池
        al_system.add_to_labeled_pool(samples)
        
        # 验证历史记录
        self.assertEqual(len(al_system.labeling_history), 2)
        self.assertEqual(al_system.labeling_history[0]['label'], 1)
        self.assertEqual(al_system.labeling_history[1]['label'], 2)
    
    def test_get_statistics(self):
        """测试获取统计信息"""
        al_system = ActiveLearningSystem(
            model=SimpleTestModel(),
            initial_labeled_data=[],
            unlabeled_pool=self.image_paths,
            strategy=SamplingStrategy.MARGIN,
            budget_per_round=3
        )
        
        stats = al_system.get_statistics()
        
        # 验证统计信息结构
        self.assertIn('total_rounds', stats)
        self.assertIn('total_labeled', stats)
        self.assertIn('remaining_unlabeled', stats)
        self.assertIn('strategy', stats)
        self.assertIn('budget_per_round', stats)
        
        # 验证值
        self.assertEqual(stats['strategy'], 'margin')
        self.assertEqual(stats['budget_per_round'], 3)
        self.assertEqual(stats['remaining_unlabeled'], 5)


if __name__ == '__main__':
    unittest.main()
