#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模型优化器集成测试。"""

import logging
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.real_export,
]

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
        source_model_path = _find_model_path()
        cls._model_temp_dir = None
        cls.model_path = None

        if source_model_path is not None:
            cls._model_temp_dir = tempfile.TemporaryDirectory()
            staged_model_path = Path(cls._model_temp_dir.name) / Path(source_model_path).name
            shutil.copy2(source_model_path, staged_model_path)
            cls.model_path = str(staged_model_path)

        if cls.model_path is None:
            cls.logger.warning("未找到可用的模型文件，部分测试将跳过")

    @classmethod
    def tearDownClass(cls):
        if cls._model_temp_dir is not None:
            cls._model_temp_dir.cleanup()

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

        onnx_path = optimizer.export_onnx(imgsz=320)

        self.assertEqual(Path(onnx_path).suffix.lower(), ".onnx")
        self.assertTrue(Path(onnx_path).is_file())

    def test_optimize_for_device_cpu(self):
        optimizer = ModelOptimizer(self.model_path, logger=self.logger, config_manager=self.config)

        optimized_path = optimizer.optimize_for_device("cpu", auto_detect=False)

        self.assertEqual(Path(optimized_path).suffix.lower(), ".onnx")
        self.assertTrue(Path(optimized_path).is_file())


if __name__ == "__main__":
    unittest.main()
