#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
设备检测器单元测试
测试设备检测功能
"""

import unittest
import sys
from pathlib import Path
import logging

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

try:
    from yolov8.utils.device import (
        CPUDetector,
        DeviceDetector,
        GPUDetector,
        JetsonDetector,
        RaspberryDetector,
        get_optimized_config_for_device,
    )

    DEVICE_DETECTOR_AVAILABLE = True
except ImportError:
    DEVICE_DETECTOR_AVAILABLE = False


@unittest.skipIf(not DEVICE_DETECTOR_AVAILABLE, "设备检测模块不可用")
class TestDeviceDetector(unittest.TestCase):
    """设备检测器测试类"""

    def setUp(self):
        """测试前准备"""
        self.logger = logging.getLogger("test")
        self.logger.setLevel(logging.DEBUG)
        self.detector = DeviceDetector(self.logger)

    def test_detector_initialization(self):
        """测试检测器初始化"""
        self.assertIsNotNone(self.detector)
        self.assertIsNotNone(self.detector.logger)

    def test_specialized_detectors_are_exported(self):
        detectors = (CPUDetector, GPUDetector, JetsonDetector, RaspberryDetector)
        self.assertTrue(
            all(
                item.__module__.startswith("yolov8.utils.device.") for item in detectors
            )
        )

    def test_detect_device(self):
        """测试设备检测"""
        device_type = self.detector.detect()
        self.assertIn(device_type, ["jetson", "raspberry", "x86", "gpu", "cpu"])

    def test_get_device_info(self):
        """测试获取设备信息"""
        self.detector.detect()
        device_info = self.detector.get_device_info()

        self.assertIsInstance(device_info, dict)
        self.assertIn("type", device_info)
        self.assertIn("description", device_info)

    def test_get_recommended_config(self):
        """测试获取推荐配置"""
        self.detector.detect()
        config = self.detector.get_recommended_config()

        self.assertIsInstance(config, dict)
        self.assertIn("quantization", config)

    def test_get_optimized_config_for_device(self):
        """测试获取设备优化配置"""
        # 测试自动检测
        config = get_optimized_config_for_device(device_type=None, logger=self.logger)
        self.assertIsInstance(config, dict)
        self.assertIn("target_device", config)
        self.assertIn("export_formats", config)

        # 测试指定设备类型
        config = get_optimized_config_for_device(device_type="cpu", logger=self.logger)
        self.assertEqual(config["target_device"], "cpu")
        self.assertIn("onnx", config["export_formats"])


if __name__ == "__main__":
    unittest.main()
