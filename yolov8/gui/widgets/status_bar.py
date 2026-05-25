#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
底部状态栏 (StatusBarWidget)

显示当前运行状态（彩色指示点）、FPS（含小趋势折线图）、检测数量、
实时显存占用、当前时间。
"""
from __future__ import annotations

import datetime
from collections import deque

from PySide6.QtCore    import Qt, QTimer, QPropertyAnimation, QEasingCurve
from PySide6.QtGui     import QPainter, QPen, QColor
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QSpacerItem, QSizePolicy, QWidget,
    QGraphicsOpacityEffect
)
from yolov8.config.config_utils import GUIConfigManager


class _FpsTrend(QWidget):
    """FPS 历史趋势迷你折线图（最近 30 帧，纯 QPainter）。"""

    _MAX = 30

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedSize(72, 18)
        self._data: deque[float] = deque(maxlen=self._MAX)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._config = GUIConfigManager()

    def push(self, fps: float) -> None:
        self._data.append(max(fps, 0.0))
        self.update()

    def paintEvent(self, _event) -> None:
        if len(self._data) < 2:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        data  = list(self._data)
        n     = len(data)
        peak  = max(data) or 1.0

        # 背景
        bg_rgb = self._config.get("gui.chart.bg_color", [15, 20, 35])
        painter.fillRect(0, 0, w, h, QColor(*bg_rgb))

        # 折线
        line_hex = self._config.get("gui.chart.line_color", "#00E5FF")
        pen = QPen(QColor(line_hex))
        pen.setWidthF(1.2)
        painter.setPen(pen)

        pts = [
            (int(i / (n - 1) * (w - 1)),
             int((1 - v / peak) * (h - 2)) + 1)
            for i, v in enumerate(data)
        ]
        for i in range(len(pts) - 1):
            painter.drawLine(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])

        painter.end()


class StatusBarWidget(QFrame):
    """底部状态栏控件（含 FPS 趋势线和实时显存）。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("StatusBar")
        self._build_ui()
        self._start_clock()

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 0, 10, 0)
        layout.setSpacing(8)

        # 状态指示点
        self._dot = QLabel("●")
        self._dot.setObjectName("StatusDotIdle")
        layout.addWidget(self._dot)

        # 动画初始化（推理中后启动）
        self._dot_anim: QPropertyAnimation | None = None
        self._dot_effect: QGraphicsOpacityEffect | None = None

        # 状态文字
        self._status_label = QLabel("空闲 — 等待推理...")
        self._status_label.setObjectName("StatusText")
        layout.addWidget(self._status_label)

        # 帧率显示
        self._fps_label = self._make_pill("FPS: 0.0")
        layout.addWidget(self._fps_label)

        # FPS 趋势图
        self._fps_trend = _FpsTrend()
        layout.addWidget(self._fps_trend)

        # 检测数量
        self._count_label = self._make_pill("目标数: 0")
        layout.addWidget(self._count_label)

        # 实时显存
        self._vram_label = self._make_pill("显存: —")
        self._vram_label.setToolTip("GPU 显存占用百分比")
        layout.addWidget(self._vram_label)

        layout.addSpacerItem(
            QSpacerItem(0, 0, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        )

        # 版本标识
        ver = self._make_pill("YOLO 视觉中枢  v1.0.0")
        layout.addWidget(ver)

        # 实时时钟
        self._clock_label = self._make_pill("")
        layout.addWidget(self._clock_label)

    def _make_pill(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("StatusPill")
        label.setProperty("status", "normal")
        return label

    def _start_clock(self) -> None:
        self._tick()
        timer = QTimer(self)
        timer.timeout.connect(self._tick)
        timer.start(1000)

    def _tick(self) -> None:
        now = datetime.datetime.now().strftime("%H:%M:%S")
        self._clock_label.setText(now)

    # ------------------------------------------------------------------
    # 公有更新 API（由信号槽调用）
    # ------------------------------------------------------------------

    def update_stats(self, stats: dict) -> None:
        """更新 FPS、检测数量、趋势图、显存。"""
        fps   = stats.get("fps",   0.0)
        count = stats.get("count", 0)

        self._fps_label.setText(f"FPS: {fps:.1f}")
        self._fps_trend.push(fps)
        self._count_label.setText(f"目标数: {count}")

        # 显存（可选，VideoThread 不一定提供）
        vram = stats.get("vram_pct")
        if vram is not None:
            status = "danger" if vram >= 90 else ("warning" if vram >= 70 else "normal")
            self._vram_label.setProperty("status", status)
            self._vram_label.setText(f"显存: {vram}%")
        else:
            self._vram_label.setProperty("status", "normal")
            self._vram_label.setText("显存: —")
        self._vram_label.style().unpolish(self._vram_label)
        self._vram_label.style().polish(self._vram_label)

    def set_status(self, text: str) -> None:
        """设置状态文字和对应颜色的指示点，推理中时产生脉冲动画。"""
        if text == "Running":
            self._dot.setObjectName("StatusDot")
            self._status_label.setText("推理中 — 运行正常")
            self._start_dot_pulse()
        elif text == "Stopped":
            self._dot.setObjectName("StatusDotIdle")
            self._status_label.setText("已停止 — 待机")
            self._stop_dot_pulse()
        elif text == "Error":
            self._dot.setObjectName("StatusDotWarn")
            self._status_label.setText("出现异常 — 请查看日志")
            self._stop_dot_pulse()
        else:
            self._dot.setObjectName("StatusDotIdle")
            self._status_label.setText(f"空闲 — {text}")
            self._stop_dot_pulse()

        self._dot.style().unpolish(self._dot)
        self._dot.style().polish(self._dot)

    def _start_dot_pulse(self) -> None:
        """对状态点启动 1.2s 正弦脉冲动画。"""
        # [稳定性] 如果动画正在运行，则无需重复启动
        if self._dot_anim and self._dot_anim.state() == QPropertyAnimation.State.Running:
            return

        # 如果已有动画但未运行，则重新启动
        if self._dot_anim:
            self._dot_anim.start()
            return

        effect = QGraphicsOpacityEffect(self._dot)
        self._dot_effect = effect
        self._dot.setGraphicsEffect(effect)
        anim = QPropertyAnimation(effect, b"opacity")
        anim.setDuration(1200)
        anim.setStartValue(0.3)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.Type.SineCurve)
        anim.setLoopCount(-1)
        anim.start()
        self._dot_anim = anim

    def _stop_dot_pulse(self) -> None:
        """停止脉冲动画并恢复完全不透明。"""
        if self._dot_anim:
            self._dot_anim.stop()
            self._dot_anim = None
        if self._dot_effect:
            self._dot.setGraphicsEffect(None)
            self._dot_effect = None
