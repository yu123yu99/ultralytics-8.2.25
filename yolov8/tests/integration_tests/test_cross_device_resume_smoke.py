#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CrossDeviceResume 轻量集成测试（smoke）
目标：验证跨设备恢复管理器可构造、检测设备、在缺少 checkpoint 时给出可控结果。
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch


class TestCrossDeviceResumeSmoke(unittest.TestCase):
    def test_detect_current_device_returns_device_info(self):
        from yolov8.utils.cross_device_resume import CrossDeviceResume, DeviceInfo

        mgr = CrossDeviceResume()
        info = mgr.detect_current_device()

        self.assertIsInstance(info, DeviceInfo)
        self.assertIn(info.device_type, {"cpu", "cuda", "mps"})

    def test_detect_current_device_falls_back_when_cuda_has_no_devices(self):
        from yolov8.utils.cross_device_resume import CrossDeviceResume

        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: 0,
            ),
            backends=SimpleNamespace(
                mps=SimpleNamespace(is_available=lambda: False),
            ),
        )
        with patch.dict("sys.modules", {"torch": fake_torch}):
            info = CrossDeviceResume().detect_current_device()

        self.assertEqual(info.device_type, "cpu")
        self.assertIsNone(info.device_id)


if __name__ == "__main__":
    unittest.main()
