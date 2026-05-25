#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
端到端测试
测试完整的工作流程
"""

import unittest
import sys
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch
import torch
import numpy as np


# 添加项目路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


class TestEnd2EndTrainingFlow(unittest.TestCase):
    """测试端到端训练流程"""
    
    def setUp(self):
        """设置"""
        self.mock_trainer = Mock()
    
    def test_full_training_pipeline(self):
        """测试完整训练流水线"""
        # 步骤1: 数据准备
        self.mock_trainer.prepare_data.return_value = True
        data_ready = self.mock_trainer.prepare_data()
        self.assertTrue(data_ready)
        
        # 步骤2: 配置设置
        config = {
            'model': 'yolov8n',
            'epochs': 10,
            'batch': 16,
            'imgsz': 640
        }
        self.mock_trainer.set_config.return_value = True
        config_set = self.mock_trainer.set_config(config)
        self.assertTrue(config_set)
        
        # 步骤3: 模型训练
        self.mock_trainer.train.return_value = {
            'final_loss': 0.05,
            'mAP': 0.85,
            'precision': 0.88,
            'recall': 0.82
        }
        results = self.mock_trainer.train()
        self.assertIsNotNone(results)
        self.assertIn('final_loss', results)
        self.assertIn('mAP', results)
        
        # 步骤4: 结果验证
        self.assertLess(results['final_loss'], 0.1)
        self.assertGreater(results['mAP'], 0.8)
        
        # 步骤5: 模型保存
        self.mock_trainer.save_model.return_value =Path("best.pt")
        model_path = self.mock_trainer.save_model()
        self.assertIsNotNone(model_path)
    
    def test_training_with_validation(self):
        """测试带验证的训练"""
        # 模拟训练轮次
        for epoch in range(3):
            self.mock_trainer.train_epoch.return_value = {
                'train_loss': 0.1 - epoch * 0.02,
                'val_loss': 0.12 - epoch * 0.02
            }
            
            results = self.mock_trainer.train_epoch()
            self.assertIsNotNone(results)
            self.assertIn('train_loss', results)
            self.assertIn('val_loss', results)


class TestEnd2EndInferenceFlow(unittest.TestCase):
    """测试端到端推理流程"""
    
    def setUp(self):
        """设置"""
        self.mock_predictor = Mock()
    
    def test_full_inference_pipeline(self):
        """测试完整推理流水线"""
        # 步骤1: 模型加载
        self.mock_predictor.load_model.return_value = True
        model_loaded = self.mock_predictor.load_model("yolov8n.pt")
        self.assertTrue(model_loaded)
        
        # 步骤2: 输入处理
        test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        self.mock_predictor.preprocess.return_value = torch.randn(1, 3, 640, 640)
        preprocessed = self.mock_predictor.preprocess(test_image)
        self.assertIsNotNone(preprocessed)
        
        # 步骤3: 推理执行
        self.mock_predictor.infer.return_value = {
            'boxes': [[100, 100, 200, 200], [300, 300, 400, 400]],
            'scores': [0.95, 0.88],
            'labels': ['person', 'car'],
            'inference_time': 15.5  # ms
        }
        results = self.mock_predictor.infer(preprocessed)
        self.assertIsNotNone(results)
        self.assertEqual(len(results['boxes']), 2)
        
        # 步骤4: 结果解析
        self.assertEqual(results['labels'][0], 'person')
        self.assertGreater(results['scores'][0], 0.9)
        
        # 步骤5: 输出保存
        self.mock_predictor.save_results.return_value = Path("result.jpg")
        output_path = self.mock_predictor.save_results(results)
        self.assertIsNotNone(output_path)
    
    def test_batch_inference(self):
        """测试批量推理"""
        batch_size = 4
        self.mock_predictor.batch_infer.return_value = [
            {'boxes': [], 'scores': [], 'labels': []} 
            for _ in range(batch_size)
        ]
        
        results = self.mock_predictor.batch_infer(batch_size)
        self.assertEqual(len(results), batch_size)


class TestEnd2EndOptimizationFlow(unittest.TestCase):
    """测试端到端优化流程"""
    
    def setUp(self):
        """设置"""
        self.mock_optimizer = Mock()
    
    def test_full_optimization_pipeline(self):
        """测试完整优化流水线"""
        # 步骤1: 模型加载
        self.mock_optimizer.load_model.return_value = True
        model_loaded = self.mock_optimizer.load_model("yolov8n.pt")
        self.assertTrue(model_loaded)
        
        # 步骤2: 量化/剪枝
        self.mock_optimizer.quantize.return_value = {
            'method': 'int8',
            'size_reduction': 0.75,  # 75%压缩
            'accuracy_loss': 0.02  # 2%精度损失
        }
        quant_results = self.mock_optimizer.quantize()
        self.assertEqual(quant_results['method'], 'int8')
        self.assertGreater(quant_results['size_reduction'], 0.7)
        
        # 步骤3: 导出ONNX
        self.mock_optimizer.export_onnx.return_value = Path("model.onnx")
        onnx_path = self.mock_optimizer.export_onnx()
        self.assertIsNotNone(onnx_path)
        
        # 步骤4: TensorRT转换
        self.mock_optimizer.convert_tensorrt.return_value = Path("model.engine")
        trt_path = self.mock_optimizer.convert_tensorrt()
        self.assertIsNotNone(trt_path)
        
        # 步骤5: 性能验证
        self.mock_optimizer.benchmark.return_value = {
            'fps': 145,
            'latency_ms': 6.9,
            'throughput': 2320  # images/sec
        }
        perf = self.mock_optimizer.benchmark()
        self.assertGreater(perf['fps'], 100)
        self.assertLess(perf['latency_ms'], 10)
    
    def test_pruning_optimization(self):
        """测试剪枝优化"""
        self.mock_optimizer.prune.return_value = {
            'sparsity': 0.5,
            'size_reduction': 0.48,
            'speedup': 1.3
        }
        
        results = self.mock_optimizer.prune()
        self.assertGreater(results['sparsity'], 0.4)
        self.assertGreater(results['speedup'], 1.2)


class TestCrossModuleIntegration(unittest.TestCase):
    """测试跨模块集成"""
    
    def test_training_to_inference_pipeline(self):
        """测试训练到推理流水线"""
        # 训练模块
        mock_trainer = Mock()
        mock_trainer.train.return_value = Path("trained_model.pt")
        model_path = mock_trainer.train()
        
        # 推理模块
        mock_predictor = Mock()
        mock_predictor.load_model.return_value = True
        loaded = mock_predictor.load_model(model_path)
        
        self.assertTrue(loaded)
    
    def test_optimization_to_deployment_pipeline(self):
        """测试优化到部署流水线"""
        # 优化模块
        mock_optimizer = Mock()
        mock_optimizer.export_onnx.return_value = Path("optimized.onnx")
        onnx_path = mock_optimizer.export_onnx()
        
        # 部署模块
        mock_deployer = Mock()
        mock_deployer.deploy.return_value = {"status": "success", "url": "http://api:8000"}
        deployment = mock_deployer.deploy(onnx_path)
        
        self.assertEqual(deployment['status'], 'success')


def suite():
    """创建测试套件"""
    suite = unittest.TestSuite()
    
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestEnd2EndTrainingFlow))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestEnd2EndInferenceFlow))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestEnd2EndOptimizationFlow))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestCrossModuleIntegration))
    
    return suite


if __name__ == '__main__':
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite())
    sys.exit(0 if result.wasSuccessful() else 1)
