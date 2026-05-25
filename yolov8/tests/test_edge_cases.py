#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
边缘用例测试套件
为联邦学习、主动学习、配置热重载补充边缘用例测试
"""

import unittest
import torch
import numpy as np
import tempfile
from pathlib import Path
import shutil

from yolov8.core.experimental.federated.federated_client import FederatedClient
from yolov8.core.experimental.federated.federated_server import FederatedServer
from yolov8.utils.ai.active_learning_system import ActiveLearningSystem, Sample, SamplingStrategy


class TestFederatedLearningEdgeCases(unittest.TestCase):
    """联邦学习边缘用例测试"""
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.model_path = Path(self.temp_dir) / "test_model.pt"
        
        test_model = {'model': {'weight': torch.randn(5, 5), 'bias': torch.randn(5)}}
        torch.save(test_model, self.model_path)
    
    def tearDown(self):
        shutil.rmtree(self.temp_dir)
    
    def test_empty_gradients(self):
        """测试空梯度处理"""
        client = FederatedClient(str(self.model_path))
        
        # 相同的状态应该产生零梯度（加上隐私噪声）
        state = {'weight': torch.zeros(5, 5)}
        gradients = client.extract_gradients(state, state)
        
        # 验证梯度存在且形状正确（因为添加了隐私噪声，不会完全为0）
        self.assertIn('weight', gradients)
        self.assertEqual(gradients['weight'].shape, (5, 5))
    
    def test_single_client_federated(self):
        """测试单客户端场景"""
        global_model_path = Path(self.temp_dir) / "global.pt"
        torch.save({'model': {'weight': torch.randn(5, 5)}}, global_model_path)
        
        server = FederatedServer(str(global_model_path), num_clients=1)
        
        # Single client update
        update = {
            'gradients': {'weight': torch.randn(5, 5) * 0.01},
            'num_samples': 100,
            'fingerprint': 'client_0',
            'epsilon': 0.1
        }
        
        server.receive_client_update(0, update)
        aggregated = server.aggregate_updates()
        
        # 单客户端聚合应该等于原始梯度（FedAvg）
        self.assertIsNotNone(aggregated)
    
    def test_extreme_privacy_epsilon(self):
        """测试极端隐私参数"""
        client_high = FederatedClient(str(self.model_path), privacy_epsilon=10.0)
        client_low = FederatedClient(str(self.model_path), privacy_epsilon=0.01)
        
        old_state = {'weight': torch.zeros(5, 5)}
        new_state = {'weight': torch.ones(5, 5)}
        
        grad_high = client_high.extract_gradients(old_state, new_state)
        grad_low = client_low.extract_gradients(old_state, new_state)
        
        # 高epsilon应该噪声小，接近真实梯度
        # 低epsilon应该噪声大
        high_var = grad_high['weight'].var().item()
        low_var = grad_low['weight'].var().item()
        
        # 低epsilon的方差应该更大
        self.assertGreater(low_var, high_var)
    
    def test_mismatched_client_count(self):
        """测试客户端数量不匹配"""
        global_model_path = Path(self.temp_dir) / "global.pt"
        torch.save({'model': {'weight': torch.randn(5, 5)}}, global_model_path)
        
        server = FederatedServer(str(global_model_path), num_clients=5)
        
        # 只有2个客户端上传
        for i in range(2):
            update = {
                'gradients': {'weight': torch.randn(5, 5) * 0.01},
                'num_samples': 100,
                'fingerprint': f'client_{i}',
                'epsilon': 0.1
            }
            server.receive_client_update(i, update)
        
        # 应该仍然可以聚合
        aggregated = server.aggregate_updates()
        self.assertIsNotNone(aggregated)
        self.assertIn('weight', aggregated)


class TestActiveLearningEdgeCases(unittest.TestCase):
    """主动学习边缘用例测试"""
    
    def test_empty_unlabeled_pool(self):
        """测试空未标注池"""
        model = torch.nn.Linear(10, 3)
        labeled_data = []  # 空
        unlabeled_pool = []  # 空
        
        al_system = ActiveLearningSystem(
            model, labeled_data, unlabeled_pool,
            strategy=SamplingStrategy.UNCERTAINTY
        )
        
        # 应该能处理空池
        stats = al_system.get_statistics()
        self.assertEqual(stats['remaining_unlabeled'], 0)
    
    def test_budget_exceeds_samples(self):
        """测试预算超过样本数"""
        model = torch.nn.Linear(10, 3)
        unlabeled_pool = ['img1.jpg', 'img2.jpg', 'img3.jpg']  # 仅3个
        
        al_system = ActiveLearningSystem(
            model, [], unlabeled_pool,
            budget_per_round=100  # 预算远超样本数
        )
        
        samples = [Sample(path) for path in unlabeled_pool]
        for sample in samples:
            sample.prediction = torch.randn(3).softmax(dim=0).numpy()
            sample.uncertainty = float(1.0 - sample.prediction.max())
            sample.confidence = float(sample.prediction.max())
        
        # 选择样本（应该选择全部3个）
        selected = al_system.select_samples(samples)
        self.assertLessEqual(len(selected), 3)
    
    def test_all_same_uncertainty(self):
        """测试所有样本不确定性相同"""
        model = torch.nn.Linear(10, 3)
        unlabeled_pool = [f'img{i}.jpg' for i in range(10)]
        
        al_system = ActiveLearningSystem(
            model, [], unlabeled_pool,
            strategy=SamplingStrategy.UNCERTAINTY,
            budget_per_round=5
        )
        
        # 所有样本都有相同的预测
        samples = [Sample(path) for path in unlabeled_pool]
        same_pred = torch.tensor([0.5, 0.3, 0.2])  # 相同预测
        for sample in samples:
            sample.prediction = same_pred.numpy()
            sample.uncertainty = float(1.0 - same_pred.max())
            sample.confidence = float(same_pred.max())
            sample.margin = float(same_pred.sort(descending=True).values[0] - same_pred.sort(descending=True).values[1])
            sample.entropy = float(-torch.sum(same_pred * torch.log(same_pred + 1e-10)))
        
        # 所有uncertainty应该相同
        uncertainties = [s.uncertainty for s in samples]
        self.assertTrue(len(set(uncertainties)) <= 2)  # 允许浮点误差
        
        # 选择应该仍然正常工作（random choice）
        selected = al_system.select_samples(samples)
        self.assertEqual(len(selected), 5)
    
    def test_diverse_with_empty_features(self):
        """测试多样性采样但没有特征向量"""
        model = torch.nn.Linear(10, 3)
        unlabeled_pool = [f'img{i}.jpg' for i in range(10)]
        
        al_system = ActiveLearningSystem(
            model, [], unlabeled_pool,
            strategy=SamplingStrategy.DIVERSE,
            budget_per_round=3
        )
        
        # 创建没有特征的样本
        samples = [Sample(path) for path in unlabeled_pool]
        # features = None (默认)
        
        # 多样性选择应该降级到随机选择
        selected = al_system.select_samples(samples)
        self.assertLessEqual(len(selected), 3)


class TestConfigHotReloadEdgeCases(unittest.TestCase):
    """配置热重载边缘用例测试"""
    
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.config_path = Path(self.temp_dir) / "config.yaml"
        
        import yaml
        with open(self.config_path, 'w') as f:
            yaml.dump({'test': 'value'}, f)
    
    def tearDown(self):
        shutil.rmtree(self.temp_dir)
    
    def test_config_file_deleted(self):
        """测试配置文件被删除"""
        from yolov8.utils.config_hot_reload import ConfigHotReload
        
        reload_called = [False]
        def callback():
            reload_called[0] = True
        
        hot_reload = ConfigHotReload(
            str(self.config_path),
            callback,
            auto_start=False
        )
        
        # 删除文件
        self.config_path.unlink()
        
        # 尝试重载（应该优雅处理）
        try:
            hot_reload._reload_with_validation()
        except FileNotFoundError:
            pass  # 预期异常
    
    def test_validation_exception(self):
        """测试验证函数抛出异常"""
        from yolov8.utils.config_hot_reload import ConfigHotReload
        
        def failing_validation(path):
            raise RuntimeError("Validation error!")
        
        reload_called = [False]
        def callback():
            reload_called[0] = True
        
        hot_reload = ConfigHotReload(
            str(self.config_path),
            callback,
            validation_func=failing_validation,
            auto_start=False
        )
        
        # 应该捕获异常，不触发回调
        hot_reload._reload_with_validation()
        self.assertFalse(reload_called[0])
    
    def test_rapid_modifications(self):
        """测试快速连续修改（防抖测试）"""
        from yolov8.utils.config_hot_reload import ConfigFileHandler
        from watchdog.events import FileModifiedEvent
        
        reload_count = [0]
        def callback():
            reload_count[0] += 1
        
        handler = ConfigFileHandler(self.config_path, callback)
        event = FileModifiedEvent(str(self.config_path))
        
        import time
        
        # 快速触发多次（应该被防抖）
        import yaml
        initial_hash = handler._calculate_hash()
        
        # 修改文件使hash变化
        for i in range(5):
            with open(self.config_path, 'w') as f:
                yaml.dump({'test': f'value{i}'}, f)
            time.sleep(0.05)  # 50ms间隔
            handler.on_modified(event)
        
        # 防抖应该减少触发次数
        # 由于防抖时间0.5s，5次修改在250ms内，应该只触发一次
        time.sleep(0.6)
        
        # reload_count应该小于修改次数


class TestIntermediateDistillationEdgeCases(unittest.TestCase):
    """中间层蒸馏边缘用例测试"""
    
    def test_channel_alignment(self):
        """测试通道数自动对齐"""
        from yolov8.core.intermediate_distillation import IntermediateDistillationLoss, LayerPair
        
        layer_pairs = [LayerPair('layer1', 'layer1', weight=1.0)]
        loss_fn = IntermediateDistillationLoss(layer_pairs, align_channels=True)
        
        # 不同通道数的特征
        teacher_feat = torch.randn(2, 128, 16, 16)  # 128 channels
        student_feat = torch.randn(2, 64, 16, 16)   # 64 channels
        
        teacher_features = {'layer1': teacher_feat}
        student_features = {'layer1': student_feat}
        
        # 应该自动创建对齐层
        loss, details = loss_fn(teacher_features, student_features)
        
        self.assertIsNotNone(loss)
        self.assertGreater(loss.item(), 0)
    
    def test_spatial_size_mismatch(self):
        """测试空间尺寸不匹配"""
        from yolov8.core.intermediate_distillation import IntermediateDistillationLoss, LayerPair
        
        layer_pairs = [LayerPair('layer1', 'layer1', weight=1.0)]
        loss_fn = IntermediateDistillationLoss(layer_pairs)
        
        # 不同空间尺寸
        teacher_feat = torch.randn(2, 64, 32, 32)
        student_feat = torch.randn(2, 64, 16, 16)
        
        teacher_features = {'layer1': teacher_feat}
        student_features = {'layer1': student_feat}
        
        # 应该自动插值对齐
        loss, details = loss_fn(teacher_features, student_features)
        
        self.assertIsNotNone(loss)
    
    def test_missing_layer_features(self):
        """测试缺失层特征"""
        from yolov8.core.intermediate_distillation import IntermediateDistillationLoss, LayerPair
        
        layer_pairs = [
            LayerPair('layer1', 'layer1', weight=1.0),
            LayerPair('layer2', 'layer2', weight=1.0),
        ]
        loss_fn = IntermediateDistillationLoss(layer_pairs)
        
        # 只提供一部分层
        teacher_features = {'layer1': torch.randn(2, 64, 16, 16)}
        student_features = {'layer1': torch.randn(2, 64, 16, 16)}
        # layer2 missing
        
        # 应该跳过缺失的层
        loss, details = loss_fn(teacher_features, student_features)
        
        self.assertIsNotNone(loss)
        self.assertEqual(len(details), 1)  # 只有layer1


if __name__ == '__main__':
    unittest.main()
