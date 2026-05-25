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

    from yolov8.gui.widgets.radar_3d_page import Radar3DPage

    page = Radar3DPage()
    clock = _FakeClock()
    page._clock = clock
    page._tts = MagicMock()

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
    alert_text = "警报，发现 Person 在正前方 2.5 米处接近！"

    try:
        assert page._last_alert_time == 0.0

        page._on_dets_3d(dets_far)
        page._tts.speak.assert_not_called()

        page._on_dets_3d(dets_near)
        page._tts.speak.assert_called_once_with(alert_text)
        assert page._last_alert_time == 100.0
        page._tts.speak.reset_mock()

        page._on_dets_3d(dets_near)
        page._tts.speak.assert_not_called()
        assert page._last_alert_time == 100.0

        clock.advance(6.0)
        page._on_dets_3d(dets_near)
        page._tts.speak.assert_called_once_with(alert_text)
        assert page._last_alert_time == 106.0

        page._tts.speak.reset_mock()
        clock.advance(6.0)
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
        page._tts.speak.assert_not_called()
    finally:
        page._stop_sources()
        page.close()


if __name__ == "__main__":
    test_radar_alert_logic()
    raise SystemExit(0)
