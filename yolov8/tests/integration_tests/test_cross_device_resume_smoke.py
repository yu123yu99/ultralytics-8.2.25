#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CrossDeviceResume 轻量集成测试（smoke）
目标：验证跨设备恢复管理器可构造、检测设备、在缺少 checkpoint 时给出可控结果。
"""

import unittest
from unittest.mock import patch


class TestCrossDeviceResumeSmoke(unittest.TestCase):
    def test_detect_current_device_returns_device_info(self):
        from yolov8.utils.cross_device_resume import CrossDeviceResume, DeviceInfo

        mgr = CrossDeviceResume()
        with patch("yolov8.utils.cross_device_resume.os.environ", {}, create=True), \
             patch("yolov8.utils.cross_device_resume.shutil.which", return_value=None), \
             patch("yolov8.utils.cross_device_resume.open", side_effect=FileNotFoundError()):
            info = mgr.detect_current_device()

        self.assertIsInstance(info, DeviceInfo)
        self.assertIn(info.device_type, {"cpu", "cuda", "mps"})


if __name__ == "__main__":
    unittest.main()

