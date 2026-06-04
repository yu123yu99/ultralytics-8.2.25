#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for RadarAlarmController boundary violations and gesture mute control."""

import sys
import unittest
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from yolov8.core.radar_alarm_controller import RadarAlarmController


class TestRadarAlarmController(unittest.TestCase):
    def setUp(self):
        # 重新生成单例防止干扰
        RadarAlarmController._instance = None

    @patch("yolov8.plugins.tts.TTSPlugin.speak")
    @patch("yolov8.plugins.tts.TTSPlugin.start")
    def test_alarm_linkage_violation_and_mute(self, mock_tts_start, mock_tts_speak):
        # 1. 模拟配置参数
        mock_cfg = MagicMock()
        params = {
            "plugins.alarm_linkage.enabled": True,
            "plugins.alarm_linkage.warning_dist_m": 2.5,
            "plugins.alarm_linkage.warning_classes": ["person", "forklift"],
            "plugins.alarm_linkage.tts_cooldown_sec": 0.1,  # 缩小冷却时间以便快速测试
            "plugins.alarm_linkage.mute_gesture": "open_palm"
        }
        mock_cfg.get.side_effect = lambda key, default=None: params.get(key, default)

        # 2. 实例化控制器
        controller = RadarAlarmController.instance(mock_cfg)
        
        # 3. 传入非危险类别的越界目标 (不应报警)
        safe_det = [{"class_name": "car", "position_3d": {"x_m": 0.0, "y_m": 0.0, "z_m": 1.5}}]
        controller.update_detections_3d(safe_det)
        time.sleep(0.05)
        mock_tts_speak.assert_not_called()

        # 4. 传入安全距离内的危险目标 (不应报警)
        far_det = [{"class_name": "person", "position_3d": {"x_m": 0.0, "y_m": 0.0, "z_m": 4.0}}]
        controller.update_detections_3d(far_det)
        time.sleep(0.05)
        mock_tts_speak.assert_not_called()

        # 5. 传入危险越界目标 (应当触发报警)
        danger_det = [{"class_name": "person", "position_3d": {"x_m": 0.0, "y_m": 0.0, "z_m": 1.8}}]
        controller.update_detections_3d(danger_det)
        
        # 等待后台播报线程执行
        time.sleep(0.1)
        mock_tts_speak.assert_called_once()
        self.assertIn("警告！检测到 person 侵入危险警戒区", mock_tts_speak.call_args[0][0])
        mock_tts_speak.reset_mock()

        # 6. 传入静音手势 (触发紧急消音并播报消音提示)
        controller.handle_gesture("open_palm")
        time.sleep(0.1)
        mock_tts_speak.assert_called_once_with("已接收手势消音指令，警报静音")
        self.assertTrue(controller.muted)
        mock_tts_speak.reset_mock()

        # 7. 在静音期间再次传入越界危险目标 (应该被静音拦截，不触发播报)
        controller.update_detections_3d(danger_det)
        time.sleep(0.1)
        mock_tts_speak.assert_not_called()

        # 8. 传入空列表（表示危机解除），应该自动恢复静音保护
        controller.update_detections_3d([])
        self.assertFalse(controller.muted)


if __name__ == "__main__":
    unittest.main()
