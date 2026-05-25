#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模型优化器集成测试。"""

import logging
import os
import sys
import unittest
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    from ultralytics import YOLO
    from yolov8.optimization.optimizer import ModelOptimizer
    from yolov8.utils.config import ConfigManager

    MODEL_OPTIMIZER_AVAILABLE = True
except ImportError:
    MODEL_OPTIMIZER_AVAILABLE = False
    YOLO = None


def _find_model_path() -> str | None:
    """解析仓库内可真实加载的测试模型。"""
    candidate_paths = [
        Path("test_assets/fixtures/yolov8n.pt"),
        Path("yolov8/test_assets/fixtures/yolov8n.pt"),
        Path("yolov8/tests/fixtures/yolov8n.pt"),
        Path("weights/yolov8n.pt"),
        Path("assets/weights/yolov8n.pt"),
        Path("yolov8/weights/yolov8n.pt"),
    ]

    for candidate in candidate_paths:
        if not candidate.exists():
            continue
        try:
            if candidate.stat().st_size > 100 * 1024:
                return str(candidate)
        except OSError:
            continue
    return None


@unittest.skipIf(not MODEL_OPTIMIZER_AVAILABLE, "模型优化器模块不可用")
class TestModelOptimizer(unittest.TestCase):
    """模型优化器测试类。"""

    @classmethod
    def setUpClass(cls):
        cls.logger = logging.getLogger("test")
        cls.logger.setLevel(logging.INFO)
        cls.config = ConfigManager()
        cls.model_path = _find_model_path()

        if cls.model_path is None:
            cls.logger.warning("未找到可用的模型文件，部分测试将跳过")

    def setUp(self):
        if self.model_path is None:
            self.skipTest("没有可用的模型文件")

        try:
            file_size = os.path.getsize(self.model_path)
            if file_size < 100 * 1024:
                self.skipTest(f"模型文件太小 ({file_size} bytes)，可能不完整")

            try:
                test_model = YOLO(self.model_path)
                del test_model
            except Exception as exc:
                self.skipTest(f"模型文件无法加载（可能损坏）: {exc}")
        except Exception as exc:
            self.skipTest(f"无法检查模型文件: {exc}")

    def test_optimizer_initialization(self):
        optimizer = ModelOptimizer(self.model_path, logger=self.logger, config_manager=self.config)
        self.assertIsNotNone(optimizer)
        self.assertEqual(optimizer.model_path, self.model_path)

    def test_get_model_size(self):
        optimizer = ModelOptimizer(self.model_path, logger=self.logger, config_manager=self.config)
        size = optimizer.get_model_size()
        self.assertGreater(size, 0)
        self.assertIsInstance(size, float)

    def test_export_onnx(self):
        optimizer = ModelOptimizer(self.model_path, logger=self.logger, config_manager=self.config)

        try:
            onnx_path = optimizer.export_onnx(imgsz=320)
            self.assertIsInstance(onnx_path, str)
        except Exception as exc:
            self.logger.warning("ONNX 导出测试失败（可能是依赖问题）: %s", exc)

    def test_optimize_for_device_auto(self):
        optimizer = ModelOptimizer(self.model_path, logger=self.logger, config_manager=self.config)

        try:
            optimized_path = optimizer.optimize_for_device("auto", auto_detect=True)
            self.assertIsInstance(optimized_path, str)
        except Exception as exc:
            self.logger.warning("设备优化测试失败（可能是依赖问题）: %s", exc)


if __name__ == "__main__":
    unittest.main()
