#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型优化器测试（带自动下载）
如果模型文件不存在，自动下载
"""
import logging
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    from yolov8.optimization.optimizer import ModelOptimizer
    from yolov8.utils.config import ConfigManager

    MODEL_OPTIMIZER_AVAILABLE = True
except ImportError:
    MODEL_OPTIMIZER_AVAILABLE = False


@unittest.skipIf(not MODEL_OPTIMIZER_AVAILABLE, "模型优化器模块不可用")
class TestModelOptimizerWithDownload(unittest.TestCase):
    """模型优化器测试类（带自动下载）"""

    @classmethod
    def setUpClass(cls):
        """类级别设置"""
        cls.logger = logging.getLogger("test")
        cls.logger.setLevel(logging.INFO)
        cls.config = ConfigManager()

        # 尝试获取或下载测试模型
        source_model_path = cls._get_or_download_model()
        cls._model_temp_dir = None
        cls.model_path = None
        if source_model_path is not None:
            cls._model_temp_dir = tempfile.TemporaryDirectory()
            staged_model_path = Path(cls._model_temp_dir.name) / Path(source_model_path).name
            shutil.copy2(source_model_path, staged_model_path)
            cls.model_path = str(staged_model_path)

    @classmethod
    def tearDownClass(cls):
        if cls._model_temp_dir is not None:
            cls._model_temp_dir.cleanup()

    @classmethod
    def _get_or_download_model(cls):
        """获取或下载测试模型"""
        # 首先查找现有模型
        # ✅ 优先使用测试目录中的独立模型（不会影响用户的训练模型）
        possible_model_paths = [
            "yolov8/test_assets/fixtures/yolov8n.pt",
            "test_assets/fixtures/yolov8n.pt",  # 测试专用模型（优先）
            "yolov8n.pt",  # 项目根目录的预训练模型
            "ultralytics-8.2.25/yolov8n.pt",
            # ⚠️ 注意：不再使用用户的训练模型，避免影响用户的实际工作
            # 'runs/detect/train12/weights/best.pt',  # 已移除：避免使用用户训练模型
        ]

        for path in possible_model_paths:
            if os.path.exists(path):
                file_size = os.path.getsize(path)
                if file_size > 100 * 1024:  # 大于100KB
                    try:
                        from ultralytics import YOLO

                        test_model = YOLO(path)
                        del test_model
                        cls.logger.info(f"找到有效模型文件: {path}")
                        return path
                    except Exception as e:
                        # 模型加载失败，尝试下一个路径（预期行为）
                        cls.logger.debug(f"模型加载失败: {path}, 错误: {e}")
                        continue

        # 如果找不到，尝试下载
        cls.logger.info("未找到有效模型文件，尝试下载...")
        try:
            download_script = Path(__file__).parent.parent / "fixtures" / "download_test_model.py"
            if download_script.exists():
                import subprocess

                result = subprocess.run([sys.executable, str(download_script)], capture_output=True, text=True)
                if result.returncode == 0:
                    downloaded_path = Path(__file__).parent.parent.parent / "test_assets" / "fixtures" / "yolov8n.pt"
                    if downloaded_path.exists():
                        cls.logger.info(f"模型文件下载成功: {downloaded_path}")
                        return str(downloaded_path)
        except Exception as e:
            cls.logger.warning(f"下载模型文件失败: {e}")

        return None

    def setUp(self):
        """测试前准备"""
        if self.model_path is None:
            self.skipTest("无法获取有效的模型文件")

    def test_optimizer_initialization(self):
        """测试优化器初始化"""
        optimizer = ModelOptimizer(self.model_path, logger=self.logger, config_manager=self.config)
        self.assertIsNotNone(optimizer)
        self.assertEqual(optimizer.model_path, self.model_path)

    def test_get_model_size(self):
        """测试获取模型大小"""
        optimizer = ModelOptimizer(self.model_path, logger=self.logger, config_manager=self.config)
        size = optimizer.get_model_size()
        self.assertGreater(size, 0)
        self.assertIsInstance(size, float)

    def test_export_onnx(self):
        """测试导出ONNX格式"""
        optimizer = ModelOptimizer(self.model_path, logger=self.logger, config_manager=self.config)

        onnx_path = optimizer.export_onnx(imgsz=320)

        self.assertEqual(Path(onnx_path).suffix.lower(), ".onnx")
        self.assertTrue(Path(onnx_path).is_file())

    def test_optimize_for_device_cpu(self):
        """测试 CPU 设备优化"""
        optimizer = ModelOptimizer(self.model_path, logger=self.logger, config_manager=self.config)

        optimized_path = optimizer.optimize_for_device("cpu", auto_detect=False)

        self.assertEqual(Path(optimized_path).suffix.lower(), ".onnx")
        self.assertTrue(Path(optimized_path).is_file())


if __name__ == "__main__":
    unittest.main()
