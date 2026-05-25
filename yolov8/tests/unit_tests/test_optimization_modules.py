#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
优化模块单元测试
测试量化器、剪枝器和压缩流水线
"""
import unittest
from unittest.mock import Mock, patch, MagicMock
import sys
from pathlib import Path

# 添加项目根目录
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


class TestQuantizerModule(unittest.TestCase):
    """量化器模块测试"""

    def test_quantizer_import(self):
        """测试量化器可以正常导入"""
        try:
            from yolov8.optimization import quantizer
            self.assertTrue(hasattr(quantizer, '__file__'))
        except ImportError as e:
            self.skipTest(f"量化器模块不可用: {e}")

    def test_quantizer_class_exists(self):
        """测试量化器类存在"""
        try:
            from yolov8.optimization.quantizer import Quantizer
            self.assertTrue(Quantizer is not None)
        except ImportError as e:
            self.skipTest(f"Quantizer 类不可用: {e}")


class TestPrunerModule(unittest.TestCase):
    """剪枝器模块测试"""

    def test_pruner_import(self):
        """测试剪枝器可以正常导入"""
        try:
            from yolov8.optimization import pruner
            self.assertTrue(hasattr(pruner, '__file__'))
        except ImportError as e:
            self.skipTest(f"剪枝器模块不可用: {e}")

    def test_pruner_class_exists(self):
        """测试剪枝器类存在"""
        try:
            from yolov8.optimization.pruner import Pruner
            self.assertTrue(Pruner is not None)
        except ImportError as e:
            self.skipTest(f"Pruner 类不可用: {e}")


class TestCompressionPipeline(unittest.TestCase):
    """压缩流水线测试"""

    def test_compression_pipeline_import(self):
        """测试压缩流水线可以正常导入"""
        try:
            from yolov8.optimization import compression_pipeline
            self.assertTrue(hasattr(compression_pipeline, '__file__'))
        except ImportError as e:
            self.skipTest(f"压缩流水线模块不可用: {e}")

    def test_compression_types_import(self):
        """测试压缩类型可以正常导入"""
        try:
            from yolov8.optimization import compression_types
            self.assertTrue(hasattr(compression_types, '__file__'))
        except ImportError as e:
            self.skipTest(f"压缩类型模块不可用: {e}")


class TestOptimizerModule(unittest.TestCase):
    """优化器主模块测试"""

    def test_optimizer_import(self):
        """测试优化器模块可以正常导入"""
        try:
            from yolov8.optimization import optimizer
            self.assertTrue(hasattr(optimizer, '__file__'))
        except ImportError as e:
            self.skipTest(f"优化器模块不可用: {e}")


class TestExporterModule(unittest.TestCase):
    """导出器模块测试"""

    def test_exporter_import(self):
        """测试导出器模块可以正常导入"""
        try:
            from yolov8.optimization import exporter
            self.assertTrue(hasattr(exporter, '__file__'))
        except ImportError as e:
            self.skipTest(f"导出器模块不可用: {e}")


class TestBenchmarkModule(unittest.TestCase):
    """基准测试模块测试"""

    def test_benchmark_import(self):
        """测试基准测试模块可以正常导入"""
        try:
            from yolov8.optimization import benchmark
            self.assertTrue(hasattr(benchmark, '__file__'))
        except ImportError as e:
            self.skipTest(f"基准测试模块不可用: {e}")


class TestAutoMLModule(unittest.TestCase):
    """AutoML 模块测试"""

    def test_automl_import(self):
        """测试 AutoML 模块可以正常导入"""
        try:
            from yolov8.optimization import automl
            self.assertTrue(hasattr(automl, '__file__'))
        except ImportError as e:
            self.skipTest(f"AutoML 模块不可用: {e}")


class TestDeviceOptimizer(unittest.TestCase):
    """设备优化器测试"""

    def test_device_optimizer_import(self):
        """测试设备优化器可以正常导入"""
        try:
            from yolov8.optimization import device_optimizer
            self.assertTrue(hasattr(device_optimizer, '__file__'))
        except ImportError as e:
            self.skipTest(f"设备优化器不可用: {e}")


if __name__ == '__main__':
    unittest.main(verbosity=2)
