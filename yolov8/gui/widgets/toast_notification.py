#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Toast 轻量消息通知 (ToastNotification)

在屏幕右下角显示一个短暂淡入/淡出的消息气泡，
不阻塞用户操作，自动消失。
"""
from __future__ import annotations

import os
from typing import ClassVar

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, Qt, QTimer
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QWidget
from yolov8.gui.widgets.gui_defaults import get_gui_int_default


class ToastNotification(QWidget):
    """
    右下角淡入淡出消息通知气泡。

    用法::

        ToastNotification.show_message("模型加载完成", level="OK")
    """

    _LEVEL_ICON: ClassVar[dict[str, str]] = {
        "OK": "OK",
        "INFO": "提",
        "WARN": "警",
        "ERROR": "错",
    }

    def __init__(
        self,
        message: str,
        level: str = "INFO",
        duration_ms: int | None = None,
        parent=None,
        suppress_effects: bool = False,
    ) -> None:
        window_type = Qt.WindowType.Widget
        if not suppress_effects:
            window_type = Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint
        super().__init__(parent, window_type)
        self._suppress_effects = suppress_effects
        self._anim: QPropertyAnimation | None = None
        self._fade_out_anim: QPropertyAnimation | None = None
        self._close_timer: QTimer | None = None
        self._fade_timer: QTimer | None = None
        self._duration_ms = (
            get_gui_int_default("toast.duration_ms")
            if duration_ms is None
            else int(duration_ms)
        )
        self._fade_in_duration_ms = get_gui_int_default("toast.fade_in_duration_ms")
        self._fade_out_duration_ms = get_gui_int_default("toast.fade_out_duration_ms")
        self._fade_out_lead_ms = get_gui_int_default("toast.fade_out_lead_ms")
        self._screen_margin_px = get_gui_int_default("toast.screen_margin_px")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        if not suppress_effects:
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint)

        self.setProperty("level", level.upper())
        self.style().unpolish(self)
        self.style().polish(self)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        icon = QLabel(self._LEVEL_ICON.get(level.upper(), "提"))
        icon.setObjectName("ToastIcon")
        layout.addWidget(icon)

        label = QLabel(message)
        label.setObjectName("ToastMessage")
        layout.addWidget(label)

        self.adjustSize()

        if not suppress_effects:
            self._close_timer = QTimer(self)
            self._close_timer.setSingleShot(True)
            self._close_timer.timeout.connect(self.close)
            self._close_timer.start(self._duration_ms)

            self._anim = QPropertyAnimation(self, b"windowOpacity", self)
            self._anim.setDuration(self._fade_in_duration_ms)
            self._anim.setStartValue(0.0)
            self._anim.setEndValue(0.92)
            self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)

            self._fade_timer = QTimer(self)
            self._fade_timer.setSingleShot(True)
            self._fade_timer.timeout.connect(self._start_fade_out)
            self._fade_timer.start(max(0, self._duration_ms - self._fade_out_lead_ms))

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._suppress_effects or self._anim is None:
            return
        self._position()
        self._anim.start()

    def closeEvent(self, event) -> None:
        for timer in (self._close_timer, self._fade_timer):
            if timer is not None:
                timer.stop()
        for animation in (self._anim, self._fade_out_anim):
            if animation is not None:
                animation.stop()
        super().closeEvent(event)

    def _position(self) -> None:
        """将气泡定位到屏幕右下角。"""
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geometry = screen.availableGeometry()
        self.move(
            geometry.right() - self.width() - self._screen_margin_px,
            geometry.bottom() - self.height() - self._screen_margin_px,
        )

    def _start_fade_out(self) -> None:
        if self._suppress_effects:
            return
        self._fade_out_anim = QPropertyAnimation(self, b"windowOpacity", self)
        self._fade_out_anim.setDuration(self._fade_out_duration_ms)
        self._fade_out_anim.setStartValue(0.92)
        self._fade_out_anim.setEndValue(0.0)
        self._fade_out_anim.setEasingCurve(QEasingCurve.Type.InCubic)
        self._fade_out_anim.finished.connect(self.close)
        self._fade_out_anim.start()

    @classmethod
    def _should_suppress_effects(cls) -> bool:
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return True
        app = QApplication.instance()
        if app is None:
            return False
        return app.applicationName().lower() == "pytest-qt-qapp"

    @classmethod
    def show_message(
        cls,
        message: str,
        level: str = "INFO",
        duration_ms: int | None = None,
        parent=None,
    ) -> "ToastNotification":
        """
        便捷工厂方法：一行代码显示一条消息。

        Args:
            message: 通知正文。
            level: 通知级别，支持 OK / INFO / WARN / ERROR。
            duration_ms: 显示时长，单位毫秒。
            parent: 父窗口。

        Returns:
            ToastNotification 实例。
        """
        suppress_effects = cls._should_suppress_effects()
        owner = parent or QApplication.activeWindow()
        toast = cls(
            message,
            level=level,
            duration_ms=duration_ms,
            parent=owner if suppress_effects else parent,
            suppress_effects=suppress_effects,
        )
        if not toast._suppress_effects:
            toast.show()
        return toast
