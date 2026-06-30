#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全屏视频弹窗 (FullscreenVideo)

双击 VideoCard 后弹出无边框全屏窗口显示推理画面，
按 Esc 或空格键可退出全屏。
"""
from __future__ import annotations

from PySide6.QtCore    import Qt, Signal
from PySide6.QtGui     import QImage, QPixmap, QKeyEvent
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel


class FullscreenVideo(QWidget):
    """
    全屏视频显示窗口。

    Signals:
        closed (): 用户退出全屏时发射。
    """

    closed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setStyleSheet("background-color: #000000;")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._label = QLabel()
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setStyleSheet("background-color: #000000;")
        layout.addWidget(self._label)

        hint = QLabel("按 Esc 或双击退出全屏")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setStyleSheet("color: rgba(255,255,255,0.3); font-size: 11px; margin: 4px;")
        layout.addWidget(hint)

    # ------------------------------------------------------------------
    # 公有 API
    # ------------------------------------------------------------------

    def update_frame(self, frame: QImage | QPixmap) -> None:
        """接收与 VideoCard.update_frame 相同格式的帧信号。"""
        pixmap = QPixmap.fromImage(frame) if isinstance(frame, QImage) else frame
        if pixmap is None or pixmap.isNull():
            return
        scaled = pixmap.scaled(
            self._label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._label.setPixmap(scaled)

    def open_fullscreen(self) -> None:
        """以全屏方式显示窗口。"""
        self.showFullScreen()

    # ------------------------------------------------------------------
    # 事件
    # ------------------------------------------------------------------

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Space, Qt.Key.Key_F):
            self._close_fullscreen()
        else:
            super().keyPressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        self._close_fullscreen()

    def _close_fullscreen(self) -> None:
        self.hide()
        self.closed.emit()
