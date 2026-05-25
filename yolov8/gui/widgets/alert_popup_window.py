#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/gui/widgets/alert_popup_window.py — 全屏告警弹窗

功能：
  - 接管触发摄像头最新帧，放大显示
  - 4px 宽红色脉冲边框（QPropertyAnimation）
  - 顶部显示：规则名 / 摄像头 ID / 触发时间（红色粗体）
  - 覆盖显示：ALERT 文字水印
  - 底部按钮：确认知悉 / 静音 5 分钟
  - 蜂鸣提示（Windows: winsound.Beep，其他平台跳过）
"""
from __future__ import annotations

import datetime
import logging
import threading
from typing import Optional

from PySide6.QtCore import (
    Qt, QTimer, QPropertyAnimation, QEasingCurve, Property, QPoint
)
from PySide6.QtGui  import (
    QColor, QPainter, QPen, QFont, QPixmap, QBrush, QLinearGradient
)
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFrame, QSizePolicy
)

logger = logging.getLogger(__name__)

# ── 设计令牌 ─────────────────────────────────────────────────────────────────
_RED     = "#EF4444"
_RED_DIM = "rgba(239,68,68,0.15)"
_BG      = "#0A0E1A"
_TEXT    = "#E2E8F0"
_MUTED   = "#6B7280"


class _PulseBorder(QFrame):
    """带搏动红色边框的容器帧。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._border_alpha = 220

    def get_alpha(self) -> int:
        return self._border_alpha

    def set_alpha(self, v: int) -> None:
        self._border_alpha = v
        self.update()

    border_alpha = Property(int, get_alpha, set_alpha)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        c = QColor(239, 68, 68, self._border_alpha)
        painter.setPen(QPen(c, 4))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(2, 2, self.width() - 4, self.height() - 4)
        painter.end()


class AlertPopupWindow(QDialog):
    """
    全屏告警弹窗。

    调用方式::

        popup = AlertPopupWindow(payload, parent=main_window)
        popup.exec()   # 模态；或 popup.show() 非模态

    payload 字段同 AlertPopupBridge.trigger() 说明。
    """

    def __init__(self, payload: dict, parent=None) -> None:
        super().__init__(parent)
        self._payload   = payload
        self._muted     = False
        self._setup_ui()
        self._start_pulse()
        self._beep()

    # ------------------------------------------------------------------
    # UI 构建
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        self.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setModal(True)
        self.setMinimumSize(660, 460)
        self.setStyleSheet(f"""
            QDialog {{
                background: {_BG};
                border: 4px solid {_RED};
            }}
            QLabel {{
                color: {_TEXT};
            }}
            QPushButton {{
                border-radius: 6px;
                font-size: 13px;
                padding: 8px 20px;
                font-weight: 600;
            }}
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # ── 顶部：警告标题行 ───────────────────────────────────
        hdr = QFrame()
        hdr.setStyleSheet(f"""
            QFrame {{
                background: rgba(239,68,68,0.12);
                border: 1px solid {_RED};
                border-radius: 8px;
            }}
        """)
        hdr_lay = QHBoxLayout(hdr)
        hdr_lay.setContentsMargins(14, 10, 14, 10)
        hdr_lay.setSpacing(12)

        icon = QLabel("⚠")
        icon.setStyleSheet(f"color: {_RED}; font-size: 28px;")
        hdr_lay.addWidget(icon)

        col = QVBoxLayout()
        col.setSpacing(2)

        rule_name = self._payload.get("rule_name", "未知规则")
        lbl_name = QLabel(f"⚡ 告警触发：{rule_name}")
        lbl_name.setStyleSheet(f"color: {_RED}; font-size: 16px; font-weight: 700;")
        col.addWidget(lbl_name)

        cam_id = self._payload.get("cam_id", "—")
        ts     = self._payload.get("timestamp", 0)
        ts_str = datetime.datetime.fromtimestamp(ts).strftime("%H:%M:%S") if ts else "—"
        classes = ", ".join(self._payload.get("matched_classes", []))

        sub = QLabel(f"摄像头 {cam_id}  |  {ts_str}  |  目标：{classes or '—'}")
        sub.setStyleSheet(f"color: {_MUTED}; font-size: 11px;")
        col.addWidget(sub)
        hdr_lay.addLayout(col, 1)

        self._lbl_counter = QLabel("00:00")
        self._lbl_counter.setStyleSheet(f"color: {_RED}; font-size: 20px; font-weight: 700;")
        hdr_lay.addWidget(self._lbl_counter)

        root.addWidget(hdr)

        # ── 中部：视频帧或占位 ─────────────────────────────────
        self._frame_lbl = QLabel()
        self._frame_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._frame_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._frame_lbl.setStyleSheet(
            f"background: #0D1117; border: 1px solid rgba(239,68,68,0.3); border-radius: 6px;"
        )

        frame_px: Optional[QPixmap] = self._payload.get("frame")
        if frame_px and isinstance(frame_px, QPixmap) and not frame_px.isNull():
            self._frame_lbl.setPixmap(frame_px.scaled(
                620, 300,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))
        else:
            self._frame_lbl.setText(
                f"<span style='color:{_RED};font-size:48px;'>⚠</span><br>"
                f"<span style='color:{_MUTED};font-size:12px;'>暂无摄像头画面</span>"
            )
        root.addWidget(self._frame_lbl, 1)

        # ── 底部：操作按钮 ─────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.addStretch()

        self._btn_mute = QPushButton("🔇 静音 5 分钟")
        self._btn_mute.setStyleSheet(f"""
            QPushButton {{
                background: rgba(107,114,128,0.15);
                border: 1px solid #6B7280;
                color: #9CA3AF;
            }}
            QPushButton:hover {{ border-color: #9CA3AF; color: #E2E8F0; }}
        """)
        self._btn_mute.clicked.connect(self._on_mute)
        btn_row.addWidget(self._btn_mute)

        btn_confirm = QPushButton("✅ 确认知悉")
        btn_confirm.setStyleSheet(f"""
            QPushButton {{
                background: rgba(239,68,68,0.18);
                border: 1px solid {_RED};
                color: {_RED};
            }}
            QPushButton:hover {{
                background: rgba(239,68,68,0.30);
            }}
        """)
        btn_confirm.clicked.connect(self.accept)
        btn_row.addWidget(btn_confirm)
        root.addLayout(btn_row)

        # ── 计时器：显示已持续时间 ─────────────────────────────
        self._elapsed = 0
        self._tick_timer = QTimer(self)
        self._tick_timer.timeout.connect(self._on_tick)
        self._tick_timer.start(1000)

    # ------------------------------------------------------------------
    # 脉冲动画
    # ------------------------------------------------------------------

    def _start_pulse(self) -> None:
        """用 QTimer 每 600ms 切换边框颜色来模拟脉冲。"""
        self._pulse_on = True
        self._pulse_timer = QTimer(self)
        self._pulse_timer.timeout.connect(self._do_pulse)
        self._pulse_timer.start(600)

    def _do_pulse(self) -> None:
        self._pulse_on = not self._pulse_on
        color = _RED if self._pulse_on else "rgba(239,68,68,0.3)"
        self.setStyleSheet(f"""
            QDialog {{
                background: {_BG};
                border: 4px solid {color};
            }}
            QLabel {{ color: {_TEXT}; }}
            QPushButton {{
                border-radius: 6px;
                font-size: 13px;
                padding: 8px 20px;
                font-weight: 600;
            }}
        """)

    # ------------------------------------------------------------------
    # 槽函数
    # ------------------------------------------------------------------

    def _on_tick(self) -> None:
        self._elapsed += 1
        m, s = divmod(self._elapsed, 60)
        self._lbl_counter.setText(f"{m:02d}:{s:02d}")

    def _on_mute(self) -> None:
        """静音 5 分钟：关闭弹窗并设置标记（由调用方读取）。"""
        self._muted = True
        self._btn_mute.setText("已静音 5min")
        self._btn_mute.setEnabled(False)
        QTimer.singleShot(300, self.accept)

    def is_muted(self) -> bool:
        """返回用户是否点了静音。"""
        return self._muted

    def closeEvent(self, event) -> None:
        self._tick_timer.stop()
        if hasattr(self, "_pulse_timer"):
            self._pulse_timer.stop()
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # 蜂鸣提示
    # ------------------------------------------------------------------

    def _beep(self) -> None:
        """在后台线程播放蜂鸣（避免阻塞主线程）。"""
        def _play():
            try:
                import winsound
                for _ in range(3):
                    winsound.Beep(880, 200)
            except Exception:
                pass   # 非 Windows 或无声卡时静默跳过
        threading.Thread(target=_play, daemon=True).start()


__all__ = ["AlertPopupWindow"]
