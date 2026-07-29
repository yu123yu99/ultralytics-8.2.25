#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
联邦学习系统单元测试
测试FederatedClient和FederatedServer的核心功能
"""

import unittest
import torch
import tempfile
from pathlib import Path
import shutil

from yolov8.core.experimental.federated.federated_client import FederatedClient
from yolov8.core.experimental.federated.federated_server import FederatedServer


class TestFederatedClient(unittest.TestCase):
    """联邦学习客户端测试"""
    
    def setUp(self):
        """测试初始化"""
        # 创建临时模型文件
        self.temp_dir = tempfile.mkdtemp()
        self.model_path = Path(self.temp_dir) / "test_model.pt"
        
        # 创建简单的测试模型
        test_model = {
            'model': {
                'layer1.weight': torch.randn(10, 5),
                'layer1.bias': torch.randn(10),
                'layer2.weight': torch.randn(5, 10),
                'layer2.bias': torch.randn(5),
            }
        }
        torch.save(test_model, self.model_path)
        
        # 创建客户端
        self.client = FederatedClient(
            model_path=str(self.model_path),
            privacy_epsilon=0.1
        )
    
    def tearDown(self):
        """清理测试环境"""
        shutil.rmtree(self.temp_dir)
    
    def test_client_initialization(self):
        """测试客户端初始化"""
        self.assertIsNotNone(self.client)
        self.assertEqual(self.client.epsilon, 0.1)
        self.assertEqual(self.client.model_path, str(self.model_path))
    
    def test_extract_gradients(self):
        """测试梯度提取"""
        # 创建旧状态和新状态
        old_state = {
            'layer1.weight': torch.randn(10, 5),
            'layer1.bias': torch.randn(10),
        }
        new_state = {
            'layer1.weight': old_state['layer1.weight'] + torch.randn(10, 5) * 0.01,
            'layer1.bias': old_state['layer1.bias'] + torch.randn(10) * 0.01,
        }
        
        # 提取梯度
        gradients = self.client.extract_gradients(old_state, new_state)
        
        # 验证梯度
        self.assertEqual(len(gradients), 2)
        self.assertIn('layer1.weight', gradients)
        self.assertIn('layer1.bias', gradients)
        
        # 验证梯度形状
        self.assertEqual(gradients['layer1.weight'].shape, (10, 5))
        self.assertEqual(gradients['layer1.bias'].shape, (10,))
    
    def test_differential_privacy_noise(self):
        """测试差分隐私噪声注入"""
        old_state = {'weight': torch.zeros(5, 5)}
        new_state = {'weight': torch.ones(5, 5)}
        
        # 提取梯度（应该包含噪声）
        gradients = self.client.extract_gradients(old_state, new_state)
        
        # 验证梯度不完全等于1（因为加了噪声）
        self.assertFalse(torch.allclose(gradients['weight'], torch.ones(5, 5)))
    
    def test_model_fingerprint(self):
        """测试模型指纹生成"""
        fingerprint = self.client.get_model_fingerprint()
        
        # 验证指纹格式
        self.assertIsInstance(fingerprint, str)
        self.assertEqual(len(fingerprint), 64)  # SHA256 hex digest长度
        
        # 验证相同文件产生相同指纹
        fingerprint2 = self.client.get_model_fingerprint()
        self.assertEqual(fingerprint, fingerprint2)
    
    def test_apply_global_update(self):
        """测试全局更新应用"""
        # 创建全局梯度
        global_gradients = {
            'layer1.weight': torch.randn(10, 5) * 0.01,
            'layer1.bias': torch.randn(10) * 0.01,
        }
        before = torch.load(
            self.model_path,
            map_location="cpu",
            weights_only=True,
        )["model"]
        
        # 应用更新
        result = self.client.apply_global_update(global_gradients, learning_rate=0.1)
        
        # 验证更新成功
        self.assertTrue(result)
        after = torch.load(
            self.model_path,
            map_location="cpu",
            weights_only=True,
        )["model"]
        self.assertTrue(
            torch.allclose(
                after["layer1.weight"],
                before["layer1.weight"] + 0.1 * global_gradients["layer1.weight"],
            )
        )
        self.assertTrue(
            torch.allclose(
                after["layer1.bias"],
                before["layer1.bias"] + 0.1 * global_gradients["layer1.bias"],
            )
        )
    
    def test_prepare_update_package(self):
        """测试更新包准备"""
        old_state = {
            'weight': torch.zeros(5, 5),
            'bias': torch.zeros(5)
        }
        new_state = {
            'weight': torch.ones(5, 5),
            'bias': torch.ones(5)
        }
        
        # 准备更新包
        package = self.client.prepare_update_package(
            old_state, new_state, num_samples=100
        )
        
        # 验证更新包结构
        self.assertIn('gradients', package)
        self.assertIn('num_samples', package)
        self.assertIn('fingerprint', package)
        self.assertIn('epsilon', package)
        
        # 验证数据
        self.assertEqual(package['num_samples'], 100)
        self.assertEqual(package['epsilon'], 0.1)


class TestFederatedServer(unittest.TestCase):
    """联邦学习服务器测试"""
    
    def setUp(self):
        """测试初始化"""
        # 创建临时目录和全局模型
        self.temp_dir = tempfile.mkdtemp()
        self.global_model_path = Path(self.temp_dir) / "global_model.pt"
        
        # 创建全局模型
        global_model = {
            'model': {
                'layer1.weight': torch.randn(10, 5),
                'layer1.bias': torch.randn(10),
                'layer2.weight': torch.randn(5, 10),
                'layer2.bias': torch.randn(5),
            }
        }
        torch.save(global_model, self.global_model_path)
        
        # 创建服务器
        self.server = FederatedServer(
            global_model_path=str(self.global_model_path),
            num_clients=5,
            aggregation_method='fedavg'
        )
    
    def tearDown(self):
        """清理测试环境"""
        shutil.rmtree(self.temp_dir)
    
    def test_server_initialization(self):
        """测试服务器初始化"""
        self.assertIsNotNone(self.server)
        self.assertEqual(self.server.num_clients, 5)
        self.assertEqual(self.server.aggregation_method, 'fedavg')
        self.assertEqual(self.server.current_round, 0)
    
    def test_receive_client_update(self):
        """测试接收客户端更新"""
        update_package = {
            'gradients': {
                'layer1.weight': torch.randn(10, 5) * 0.01,
                'layer1.bias': torch.randn(10) * 0.01,
            },
            'num_samples': 100,
            'fingerprint': 'test_fingerprint',
            'epsilon': 0.1
        }
        
        # 接收更新
        self.server.receive_client_update(client_id=1, update_package=update_package)
        
        # 验证更新已接收
        self.assertEqual(len(self.server.client_updates), 1)
        self.assertEqual(self.server.client_updates[0]['client_id'], 1)
        self.assertEqual(self.server.client_updates[0]['num_samples'], 100)
    
    def test_federated_averaging(self):
        """测试FedAvg聚合算法"""
        # 创建多个客户端更新
        for i in range(3):
            update = {
                'gradients': {
                    'layer1.weight': torch.ones(10, 5) * (i + 1),
                    'layer1.bias': torch.ones(10) * (i + 1),
                },
                'num_samples': 100 * (i + 1),
                'fingerprint': f'client_{i}',
                'epsilon': 0.1
            }
            self.server.receive_client_update(client_id=i, update_package=update)
        
        # 聚合更新
        aggregated = self.server.aggregate_updates()
        
        # 验证聚合结果
        self.assertIn('layer1.weight', aggregated)
        self.assertIn('layer1.bias', aggregated)
        
        # 验证加权平均
        # 客户端0: 100样本，梯度=1
        # 客户端1: 200样本，梯度=2
        # 客户端2: 300样本，梯度=3
        # 加权平均 = (100*1 + 200*2 + 300*3) / 600 = 1400/600 = 7/3 ≈ 2.33
        expected_avg = (100 * 1 + 200 * 2 + 300 * 3) / 600
        actual_avg = aggregated['layer1.weight'].mean().item()
        self.assertAlmostEqual(actual_avg, expected_avg, places=2)
    
    def test_update_global_model(self):
        """测试全局模型更新"""
        # 创建聚合梯度
        aggregated_gradients = {
            'layer1.weight': torch.randn(10, 5) * 0.01,
            'layer1.bias': torch.randn(10) * 0.01,
        }
        
        # 保存更新前的状态
        old_state = self.server.global_state_dict.copy()
        
        # 更新全局模型
        self.server.update_global_model(aggregated_gradients, learning_rate=1.0)
        
        # 验证模型已更新
        self.assertFalse(
            torch.equal(
                old_state['layer1.weight'],
                self.server.global_state_dict['layer1.weight']
            )
        )
    
    def test_training_round(self):
        """测试完整训练轮次"""
        # 添加客户端更新
        for i in range(2):
            update = {
                'gradients': {
                    'layer1.weight': torch.randn(10, 5) * 0.01,
                    'layer1.bias': torch.randn(10) * 0.01,
                },
                'num_samples': 100,
                'fingerprint': f'client_{i}',
                'epsilon': 0.1
            }
            self.server.receive_client_update(client_id=i, update_package=update)
        
        # 执行训练轮次
        global_state = self.server.run_training_round(learning_rate=1.0)
        
        # 验证训练完成
        self.assertEqual(self.server.current_round, 1)
        self.assertEqual(len(self.server.client_updates), 0)  # 应该被清空
        self.assertEqual(len(self.server.training_history), 1)
        
        # 验证全局状态
        self.assertIsNotNone(global_state)
        self.assertIn('layer1.weight', global_state)
    
    def test_get_summary(self):
        """测试获取训练摘要"""
        summary = self.server.get_summary()
        
        # 验证摘要结构
        self.assertIn('total_rounds', summary)
        self.assertIn('num_clients', summary)
        self.assertIn('aggregation_method', summary)
        self.assertIn('global_model_path', summary)
        self.assertIn('history', summary)
        
        # 验证值
        self.assertEqual(summary['num_clients'], 5)
        self.assertEqual(summary['aggregation_method'], 'fedavg')


class TestFederatedIntegration(unittest.TestCase):
    """联邦学习集成测试"""
    
    def setUp(self):
        """测试初始化"""
        self.temp_dir = tempfile.mkdtemp()
        self.global_model_path = Path(self.temp_dir) / "global_model.pt"
        
        # 创建全局模型
        global_model = {
            'model': {
                'weight': torch.randn(5, 5),
                'bias': torch.randn(5),
            }
        }
        torch.save(global_model, self.global_model_path)
    
    def tearDown(self):
        """清理测试环境"""
        shutil.rmtree(self.temp_dir)
    
    def test_full_federated_round(self):
        """测试完整的联邦学习流程"""
        # 创建服务器
        server = FederatedServer(
            global_model_path=str(self.global_model_path),
            num_clients=3,
            aggregation_method='fedavg'
        )
        
        # 创建3个客户端
        clients = []
        for i in range(3):
            client_model_path = Path(self.temp_dir) / f"client_{i}_model.pt"
            torch.save({'model': {'weight': torch.randn(5, 5), 'bias': torch.randn(5)}}, 
                      client_model_path)
            client = FederatedClient(str(client_model_path), privacy_epsilon=0.1)
            clients.append(client)
        
        # 模拟一轮联邦学习
        for i, client in enumerate(clients):
            # 模拟本地训练（这里简化为随机梯度）
            old_state = {'weight': torch.zeros(5, 5), 'bias': torch.zeros(5)}
            new_state = {'weight': torch.randn(5, 5) * 0.1, 'bias': torch.randn(5) * 0.1}
            
            # 准备更新包
            update_package = client.prepare_update_package(
                old_state, new_state, num_samples=100 * (i + 1)
            )
            
            # 发送到服务器
            server.receive_client_update(client_id=i, update_package=update_package)
        
        # 执行聚合和全局更新
        global_state = server.run_training_round(learning_rate=0.1)
        
        # 验证流程完成
        self.assertEqual(server.current_round, 1)
        self.assertIsNotNone(global_state)
        self.assertIn('weight', global_state)
        self.assertIn('bias', global_state)


if __name__ == '__main__':
    unittest.main()
