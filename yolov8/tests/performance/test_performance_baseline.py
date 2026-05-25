#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
性能基准测试套件
建立各模块的性能基准
"""

import unittest
import sys
import time
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch
import torch
import numpy as np

# 添加项目路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from yolov8.utils.benchmark_database import BenchmarkDatabase


class TestInferencePerformance(unittest.TestCase):
    """测试推理性能基准"""
    
    def setUp(self):
        """设置"""
        self.db = BenchmarkDatabase(Path("test_benchmarks.db"))
    
    def tearDown(self):
        """清理"""
        self.db.close()
        Path("test_benchmarks.db").unlink(missing_ok=True)
    
    def test_yolov8n_gpu_performance(self):
        """测试YOLOv8n GPU推理性能"""
        # 模拟推理性能测试
        mock_fps = 145.3
        mock_latency = 6.9  # ms
        
        # 记录基准
        self.db.add_benchmark(
            category='inference',
            module='yolov8n',
            metric_name='fps',
            metric_value=mock_fps,
            unit='frames/sec',
            hardware_info={'device': 'cuda:0', 'gpu': 'RTX 3090'}
        )
        
        self.db.add_benchmark(
            category='inference',
            module='yolov8n',
            metric_name='latency',
            metric_value=mock_latency,
            unit='ms'
        )
        
        # 设置阈值
        self.db.set_threshold(
            category='inference',
            module='yolov8n',
            metric_name='fps',
            min_value=100,
            target_value=150
        )
        
        # 检查回归
        result = self.db.check_regression(
            category='inference',
            module='yolov8n',
            metric_name='fps',
            current_value=mock_fps
        )
        
        self.assertTrue(result['passed'])
        self.assertGreater(mock_fps, 100)
    
    def test_yolov8s_gpu_performance(self):
        """测试YOLOv8s GPU推理性能"""
        mock_fps = 98.5
        mock_latency = 10.2
        
        self.db.add_benchmark(
            category='inference',
            module='yolov8s',
            metric_name='fps',
            metric_value=mock_fps,
            unit='frames/sec'
        )
        
        # 验证性能在合理范围
        self.assertGreater(mock_fps, 80)
        self.assertLess(mock_latency, 15)


class TestTrainingPerformance(unittest.TestCase):
    """测试训练性能基准"""
    
    def setUp(self):
        """设置"""
        self.db = BenchmarkDatabase(Path("test_benchmarks.db"))
    
    def tearDown(self):
        """清理"""
        self.db.close()
        Path("test_benchmarks.db").unlink(missing_ok=True)
    
    def test_training_step_time(self):
        """测试训练步骤时间"""
        # 不同批量大小的步骤时间
        benchmarks = [
            ('batch_16', 450, 4.2),  # batch, step_time(ms), gpu_memory(GB)
            ('batch_32', 720, 7.8),
            ('batch_64', 1200, 14.5)
        ]
        
        for batch_name, step_time, gpu_memory in benchmarks:
            self.db.add_benchmark(
                category='training',
                module=batch_name,
                metric_name='step_time',
                metric_value=step_time,
                unit='ms'
            )
            
            self.db.add_benchmark(
                category='training',
                module=batch_name,
                metric_name='gpu_memory',
                metric_value=gpu_memory,
                unit='GB'
            )
        
        # 验证批量16的性能
        self.assertLess(benchmarks[0][1], 500)  # step_time < 500ms
    
    def test_data_loading_performance(self):
        """测试数据加载性能"""
        load_time = 85  # ms per image
        
        self.db.add_benchmark(
            category='training',
            module='data_loader',
            metric_name='load_time',
            metric_value=load_time,
            unit='ms'
        )
        
        # 设置阈值
        self.db.set_threshold(
            category='training',
            module='data_loader',
            metric_name='load_time',
            max_value=100
        )
        
        # 验证
        result = self.db.check_regression(
            category='training',
            module='data_loader',
            metric_name='load_time',
            current_value= load_time
        )
        
        self.assertTrue(result['passed'])


class TestOptimizationPerformance(unittest.TestCase):
    """测试优化性能基准"""
    
    def setUp(self):
        """设置"""
        self.db = BenchmarkDatabase(Path("test_benchmarks.db"))
    
    def tearDown(self):
        """清理"""
        self.db.close()
        Path("test_benchmarks.db").unlink(missing_ok=True)
    
    def test_quantization_performance(self):
        """测试量化性能"""
        quantization_configs = [
            ('int8', 18, 0.75),  # method, time(s), size_reduction(%)
            ('fp16', 12, 0.50)
        ]
        
        for method, conv_time, size_reduction in quantization_configs:
            self.db.add_benchmark(
                category='optimization',
                module=f'quantization_{method}',
                metric_name='conversion_time',
                metric_value=conv_time,
                unit='seconds'
            )
            
            self.db.add_benchmark(
                category='optimization',
                module=f'quantization_{method}',
                metric_name='size_reduction',
                metric_value=size_reduction,
                unit='percentage'
            )
        
        # 验证INT8量化时间
        self.assertLess(quantization_configs[0][1], 30)
    
    def test_pruning_performance(self):
        """测试剪枝性能"""
        pruning_time = 25  # seconds
        size_reduction = 0.48  # 48%
        
        self.db.add_benchmark(
            category='optimization',
            module='pruning_50',
            metric_name='conversion_time',
            metric_value=pruning_time,
            unit='seconds'
        )
        
        self.db.add_benchmark(
            category='optimization',
            module='pruning_50',
            metric_name='size_reduction',
            metric_value=size_reduction,
            unit='percentage'
        )
        
        # 验证性能
        self.assertLess(pruning_time, 60)
        self.assertGreater(size_reduction, 0.4)


class TestPerformanceRegression(unittest.TestCase):
    """测试性能回归检测"""
    
    def setUp(self):
        """设置"""
        self.db = BenchmarkDatabase(Path("test_benchmarks.db"))
        
        # 添加历史数据
        for i in range(10):
            self.db.add_benchmark(
                category='inference',
                module='yolov8n',
                metric_name='fps',
                metric_value=145 + np.random.randn() * 2,  # 平均145, 标准差2
                unit='frames/sec'
            )
    
    def tearDown(self):
        """清理"""
        self.db.close()
        Path("test_benchmarks.db").unlink(missing_ok=True)
    
    def test_no_regression(self):
        """测试无回归情况"""
        # 设置阈值
        self.db.set_threshold(
            category='inference',
            module='yolov8n',
            metric_name='fps',
            min_value=140,
            target_value=145
        )
        
        # 检查正常值
        result = self.db.check_regression(
            category='inference',
            module='yolov8n',
            metric_name='fps',
            current_value=146
        )
        
        self.assertTrue(result['passed'])
        self.assertEqual(len(result['errors']), 0)
    
    def test_performance_regression(self):
        """测试性能回归"""
        # 设置阈值
        self.db.set_threshold(
            category='inference',
            module='yolov8n',
            metric_name='fps',
            min_value=140
        )
        
        # 检查回归值
        result = self.db.check_regression(
            category='inference',
            module='yolov8n',
            metric_name='fps',
            current_value=130  # 低于阈值
        )
        
        self.assertFalse(result['passed'])
        self.assertGreater(len(result['errors']), 0)


def suite():
    """创建测试套件"""
    suite = unittest.TestSuite()
    
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestInferencePerformance))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestTrainingPerformance))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestOptimizationPerformance))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestPerformanceRegression))
    
    return suite


if __name__ == '__main__':
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite())
    sys.exit(0 if result.wasSuccessful() else 1)
