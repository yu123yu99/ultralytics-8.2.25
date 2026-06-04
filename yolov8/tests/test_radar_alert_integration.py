#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Integration coverage for 3D radar safety alerts and TTS cooldown."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PySide6.QtWidgets import QApplication


class _FakeClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _ensure_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


def test_radar_alert_logic() -> None:
    _ensure_app()

    from yolov8.core.radar_alarm_controller import RadarAlarmController
    RadarAlarmController._reset()

    from yolov8.gui.widgets.radar_3d_page import Radar3DPage
    from unittest.mock import patch

    class MockTime:
        def __init__(self, start: float = 100.0) -> None:
            self.val = start
        def __call__(self) -> float:
            return self.val

    mock_t = MockTime()
    page = Radar3DPage()
    
    # 覆盖掉 page 的控制器中全局 time.time，控制冷却逻辑
    with patch("yolov8.core.radar_alarm_controller.time.time", mock_t):
        # 将播报重定向为同步 mock 方式，防止并发线程竞态导致测试失败
        page._alarm_controller._announce = MagicMock()

        dets_far = [
            {
                "class_name": "Person",
                "position_3d": {"x_m": 0.0, "y_m": 0.0, "z_m": 5.0},
                "conf": 0.9,
            }
        ]
        dets_near = [
            {
                "class_name": "Person",
                "position_3d": {"x_m": 0.0, "y_m": 0.0, "z_m": 2.5},
                "conf": 0.9,
            }
        ]
        # 更新为全新的联动控制告警文本
        alert_text = "警告！检测到 Person 侵入危险警戒区，距离 2.5 米！"

        try:
            assert page._alarm_controller.last_tts_time == 0.0

            page._on_dets_3d(dets_far)
            page._alarm_controller._announce.assert_not_called()

            page._on_dets_3d(dets_near)
            page._alarm_controller._announce.assert_called_once_with(alert_text)
            assert page._alarm_controller.last_tts_time == 100.0
            page._alarm_controller._announce.reset_mock()

            page._on_dets_3d(dets_near)
            page._alarm_controller._announce.assert_not_called()
            assert page._alarm_controller.last_tts_time == 100.0

            # 推进 6 秒（超过 5 秒 cooldown）
            mock_t.val += 6.0
            page._on_dets_3d(dets_near)
            page._alarm_controller._announce.assert_called_once_with(alert_text)
            assert page._alarm_controller.last_tts_time == 106.0

            page._alarm_controller._announce.reset_mock()
            mock_t.val += 6.0
            page._on_dets_3d(
                [
                    {
                        "class_name": "Person",
                        "position_3d": {"x_m": 0.0, "y_m": 0.0, "z_m": 2.5},
                        "conf": 0.5,
                        "is_interpolated": True,
                    }
                ]
            )
            page._alarm_controller._announce.assert_not_called()
        finally:
            page._stop_sources()
            page.close()


if __name__ == "__main__":
    test_radar_alert_logic()
    raise SystemExit(0)
