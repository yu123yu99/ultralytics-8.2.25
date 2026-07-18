#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型优化器集成测试（使用模拟对象）
测试模型优化功能，不依赖实际模型文件
"""
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    from yolov8.optimization.optimizer import ModelOptimizer
    from yolov8.utils.config import ConfigManager

    MODEL_OPTIMIZER_AVAILABLE = True
except ImportError:
    MODEL_OPTIMIZER_AVAILABLE = False


@unittest.skipIf(not MODEL_OPTIMIZER_AVAILABLE, "模型优化器模块不可用")
class TestModelOptimizerMock(unittest.TestCase):
    """模型优化器测试类（使用模拟对象）"""

    def setUp(self):
        """测试前准备"""
        self.logger = logging.getLogger("test")
        self.logger.setLevel(logging.INFO)
        self.config = ConfigManager()

        # 模拟模型路径
        self.mock_model_path = "mock_model.pt"

    @patch("yolov8.optimization.optimizer.YOLO")
    def test_optimizer_initialization_mock(self, mock_yolo):
        """测试优化器初始化（模拟）"""
        # 模拟YOLO模型
        mock_model = MagicMock()
        mock_yolo.return_value = mock_model

        optimizer = ModelOptimizer(self.mock_model_path, logger=self.logger, config_manager=self.config)

        self.assertIsNotNone(optimizer)
        self.assertEqual(optimizer.model_path, self.mock_model_path)
        mock_yolo.assert_called_once_with(self.mock_model_path)

    @patch("yolov8.optimization.optimizer.YOLO")
    def test_get_model_size_mock(self, mock_yolo):
        """测试获取模型大小（模拟）"""
        mock_model = MagicMock()
        mock_yolo.return_value = mock_model

        optimizer = ModelOptimizer(self.mock_model_path, logger=self.logger, config_manager=self.config)

        # 同时模拟文件存在和文件大小
        with patch("os.path.exists", return_value=True), patch("os.path.getsize", return_value=1024 * 1024):  # 1MB
            size = optimizer.get_model_size()
            self.assertGreater(size, 0)
            self.assertIsInstance(size, float)

    @patch("yolov8.optimization.optimizer.YOLO")
    def test_export_onnx_mock(self, mock_yolo):
        """测试导出ONNX格式（模拟）"""
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "model.pt"
            onnx_path = Path(temp_dir) / "model.onnx"
            onnx_path.write_bytes(b"onnx")
            mock_model = MagicMock()
            mock_model.export.return_value = onnx_path
            mock_yolo.return_value = mock_model
            optimizer = ModelOptimizer(
                str(model_path),
                logger=self.logger,
                config_manager=self.config,
            )

            onnx_path = optimizer.export_onnx(imgsz=320)

            self.assertEqual(Path(onnx_path).suffix.lower(), ".onnx")
            self.assertTrue(Path(onnx_path).is_file())


if __name__ == "__main__":
    unittest.main()
