#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Full-screen alert popup window."""

from __future__ import annotations

import datetime
import logging
import threading
from typing import Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from yolov8.gui.widgets.gui_defaults import get_gui_int_default

logger = logging.getLogger(__name__)


def _refresh_style(widget) -> None:
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


class AlertPopupWindow(QDialog):
    """全屏告警弹窗。"""

    def __init__(self, payload: dict, parent=None) -> None:
        super().__init__(parent)
        self._payload = payload
        self._muted = False
        self._load_defaults()
        self._setup_ui()
        self._start_pulse()
        self._beep()

    def _load_defaults(self) -> None:
        self._min_width = get_gui_int_default("alert_popup.min_width")
        self._min_height = get_gui_int_default("alert_popup.min_height")
        self._content_margin_px = get_gui_int_default("alert_popup.content_margin_px")
        self._layout_spacing_px = get_gui_int_default("alert_popup.layout_spacing_px")
        self._header_margin_h_px = get_gui_int_default("alert_popup.header_margin_h_px")
        self._header_margin_v_px = get_gui_int_default("alert_popup.header_margin_v_px")
        self._header_spacing_px = get_gui_int_default("alert_popup.header_spacing_px")
        self._header_column_spacing_px = get_gui_int_default(
            "alert_popup.header_column_spacing_px"
        )
        self._frame_preview_size = (
            get_gui_int_default("alert_popup.frame_preview_width"),
            get_gui_int_default("alert_popup.frame_preview_height"),
        )
        self._tick_interval_ms = get_gui_int_default("alert_popup.tick_interval_ms")
        self._pulse_interval_ms = get_gui_int_default("alert_popup.pulse_interval_ms")
        self._mute_accept_delay_ms = get_gui_int_default("alert_popup.mute_accept_delay_ms")
        self._mute_minutes = get_gui_int_default("alert_popup.mute_minutes")
        self._beep_settings = {
            "repeat_count": get_gui_int_default("alert_popup.beep_repeat_count"),
            "frequency_hz": get_gui_int_default("alert_popup.beep_frequency_hz"),
            "duration_ms": get_gui_int_default("alert_popup.beep_duration_ms"),
        }

    def _setup_ui(self) -> None:
        self.setObjectName("AlertPopupWindow")
        self.setProperty("pulse", "on")
        self.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setModal(True)
        self.setMinimumSize(self._min_width, self._min_height)

        root = QVBoxLayout(self)
        root.setContentsMargins(
            self._content_margin_px,
            self._content_margin_px,
            self._content_margin_px,
            self._content_margin_px,
        )
        root.setSpacing(self._layout_spacing_px)

        self._build_header(root)
        self._build_frame_preview(root)
        self._build_actions(root)
        self._start_elapsed_timer()

    def _build_header(self, root: QVBoxLayout) -> None:
        self._header = QFrame()
        self._header.setObjectName("AlertPopupHeader")
        header_layout = QHBoxLayout(self._header)
        header_layout.setContentsMargins(
            self._header_margin_h_px,
            self._header_margin_v_px,
            self._header_margin_h_px,
            self._header_margin_v_px,
        )
        header_layout.setSpacing(self._header_spacing_px)

        self._icon_label = QLabel("!")
        self._icon_label.setObjectName("AlertPopupIcon")
        header_layout.addWidget(self._icon_label)

        title_column = QVBoxLayout()
        title_column.setSpacing(self._header_column_spacing_px)

        rule_name = str(self._payload.get("rule_name", "未知规则"))
        self._title_label = QLabel(f"告警触发: {rule_name}")
        self._title_label.setObjectName("AlertPopupTitle")
        title_column.addWidget(self._title_label)

        cam_id = self._payload.get("cam_id", "-")
        timestamp = self._payload.get("timestamp", 0)
        classes = ", ".join(str(item) for item in self._payload.get("matched_classes", []))
        self._subtitle_label = QLabel(
            f"摄像头 {cam_id}  |  {self._format_timestamp(timestamp)}  |  目标: {classes or '-'}"
        )
        self._subtitle_label.setObjectName("AlertPopupSubtitle")
        title_column.addWidget(self._subtitle_label)
        header_layout.addLayout(title_column, 1)

        self._lbl_counter = QLabel("00:00")
        self._lbl_counter.setObjectName("AlertPopupCounter")
        header_layout.addWidget(self._lbl_counter)
        root.addWidget(self._header)

    def _build_frame_preview(self, root: QVBoxLayout) -> None:
        self._frame_lbl = QLabel()
        self._frame_lbl.setObjectName("AlertPopupFrame")
        self._frame_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._frame_lbl.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        frame_px: Optional[QPixmap] = self._payload.get("frame")
        if frame_px and isinstance(frame_px, QPixmap) and not frame_px.isNull():
            width, height = self._frame_preview_size
            self._frame_lbl.setPixmap(
                frame_px.scaled(
                    width,
                    height,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        else:
            self._frame_lbl.setText("!\n暂无摄像头画面")
        root.addWidget(self._frame_lbl, 1)

    def _build_actions(self, root: QVBoxLayout) -> None:
        button_row = QHBoxLayout()
        button_row.addStretch()

        self._btn_mute = QPushButton(f"静音 {self._mute_minutes} 分钟")
        self._btn_mute.setObjectName("AlertPopupMute")
        self._btn_mute.clicked.connect(self._on_mute)
        button_row.addWidget(self._btn_mute)

        self._btn_confirm = QPushButton("确认知悉")
        self._btn_confirm.setObjectName("AlertPopupConfirm")
        self._btn_confirm.clicked.connect(self.accept)
        button_row.addWidget(self._btn_confirm)
        root.addLayout(button_row)

    def _start_elapsed_timer(self) -> None:
        self._elapsed = 0
        self._tick_timer = QTimer(self)
        self._tick_timer.timeout.connect(self._on_tick)
        self._tick_timer.start(self._tick_interval_ms)

    def _start_pulse(self) -> None:
        self._pulse_on = True
        self._pulse_timer = QTimer(self)
        self._pulse_timer.timeout.connect(self._do_pulse)
        self._pulse_timer.start(self._pulse_interval_ms)

    def _do_pulse(self) -> None:
        self._pulse_on = not self._pulse_on
        self.setProperty("pulse", "on" if self._pulse_on else "off")
        _refresh_style(self)

    def _on_tick(self) -> None:
        self._elapsed += 1
        minutes, seconds = divmod(self._elapsed, 60)
        self._lbl_counter.setText(f"{minutes:02d}:{seconds:02d}")

    def _on_mute(self) -> None:
        self._muted = True
        self._btn_mute.setText(f"已静音 {self._mute_minutes} 分钟")
        self._btn_mute.setEnabled(False)
        QTimer.singleShot(self._mute_accept_delay_ms, self.accept)

    def is_muted(self) -> bool:
        return self._muted

    def stop(self) -> None:
        for timer_name in ("_tick_timer", "_pulse_timer"):
            timer = getattr(self, timer_name, None)
            if timer is not None and timer.isActive():
                timer.stop()

    def closeEvent(self, event) -> None:
        self.stop()
        super().closeEvent(event)

    def _beep(self) -> None:
        repeat_count = max(0, int(self._beep_settings["repeat_count"]))
        if repeat_count == 0:
            return
        frequency_hz = int(self._beep_settings["frequency_hz"])
        duration_ms = int(self._beep_settings["duration_ms"])

        def _play() -> None:
            try:
                import winsound

                for _ in range(repeat_count):
                    winsound.Beep(frequency_hz, duration_ms)
            except Exception as exc:
                logger.debug("告警蜂鸣播放失败: %s", exc)

        threading.Thread(target=_play, daemon=True).start()

    @staticmethod
    def _format_timestamp(timestamp) -> str:
        if not timestamp:
            return "-"
        try:
            return datetime.datetime.fromtimestamp(float(timestamp)).strftime("%H:%M:%S")
        except (TypeError, ValueError, OSError):
            return "-"


__all__ = ["AlertPopupWindow"]
