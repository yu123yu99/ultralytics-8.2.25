#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TrackPage 的页面布局拆分。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
)

from yolov8.gui.widgets.control_metrics import apply_action_button_metrics
from yolov8.gui.widgets.yolo_support_panel import create_yolo_support_panel


def _mk_stat_title(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet("color: #00E5FF; font-size: 11px; font-weight: bold;")
    return label


def _mk_stat_row(key: str, value: str) -> QLabel:
    label = QLabel(f"{key}: {value}")
    label.setStyleSheet("color: #D1D5DB; font-size: 11px;")
    label.setWordWrap(True)
    return label


def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(12, 12, 12, 12)
    root.setSpacing(10)

    title = QLabel("目标跟踪")
    title.setObjectName("CardTitleAccent")
    root.addWidget(title)

    param_row = QHBoxLayout()
    param_row.setSpacing(8)

    param_row.addWidget(QLabel("跟踪器:"))
    self._tracker_combo = QComboBox()
    self._tracker_combo.addItems(["bytetrack", "botsort"])
    self._tracker_combo.setFixedWidth(110)
    param_row.addWidget(self._tracker_combo)

    param_row.addWidget(QLabel("置信度:"))
    self._conf_lbl = QLabel("25%")
    self._conf_lbl.setFixedWidth(36)
    self._conf_slider = QSlider(Qt.Orientation.Horizontal)
    self._conf_slider.setRange(5, 95)
    self._conf_slider.setValue(25)
    self._conf_slider.setFixedWidth(90)
    self._conf_slider.valueChanged.connect(
        lambda value: self._conf_lbl.setText(f"{value}%")
    )
    param_row.addWidget(self._conf_slider)
    param_row.addWidget(self._conf_lbl)

    self._src_label = QLabel("摄像头 0")
    self._src_label.setStyleSheet("color: #6B7280; font-size: 11px;")
    param_row.addWidget(self._src_label)

    btn_file = QPushButton("选择文件")
    btn_file.setObjectName("BtnSecondary")
    apply_action_button_metrics(btn_file, fixed_width=90)
    btn_file.clicked.connect(self._on_choose_file)
    param_row.addWidget(btn_file)

    btn_cam = QPushButton("摄像头 0")
    btn_cam.setObjectName("BtnSecondary")
    apply_action_button_metrics(btn_cam, fixed_width=86)
    btn_cam.clicked.connect(self._on_use_cam)
    param_row.addWidget(btn_cam)

    param_row.addStretch()

    self._btn_run = QPushButton("开始跟踪")
    self._btn_run.setObjectName("BtnPrimary")
    apply_action_button_metrics(self._btn_run, fixed_width=120)
    self._btn_run.clicked.connect(self._on_toggle)
    param_row.addWidget(self._btn_run)

    root.addLayout(param_row)

    body = QHBoxLayout()
    body.setSpacing(8)

    self._video_lbl = QLabel("等待视频源...")
    self._video_lbl.setObjectName("VideoDisplay")
    self._video_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    self._video_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Expanding,
    )
    body.addWidget(self._video_lbl, 3)

    stats_panel = QFrame()
    stats_panel.setObjectName("Card")
    stats_panel.setFixedWidth(180)
    panel_layout = QVBoxLayout(stats_panel)
    panel_layout.setContentsMargins(10, 10, 10, 10)
    panel_layout.setSpacing(8)

    panel_layout.addWidget(self._mk_stat_title("跟踪统计"))
    self._stat_fps = self._mk_stat_row("FPS", "0")
    self._stat_count = self._mk_stat_row("检测数", "0")
    self._stat_ids = self._mk_stat_row("活跃 ID", "[]")
    self._stat_type = self._mk_stat_row("跟踪器", "-")
    for label in (
        self._stat_fps,
        self._stat_count,
        self._stat_ids,
        self._stat_type,
    ):
        panel_layout.addWidget(label)

    panel_layout.addStretch()
    body.addWidget(stats_panel)
    root.addLayout(body, 1)

    self._status_lbl = QLabel("空闲")
    self._status_lbl.setStyleSheet("color: #6B7280; font-size: 11px;")
    root.addWidget(self._status_lbl)

    root.addWidget(
        create_yolo_support_panel(
            self,
            self._refresh_support_panel,
            title="YOLO 支持矩阵",
            button_text="刷新支持矩阵",
            summary_text="正在读取跟踪页当前模型的家族与任务能力...",
        )
    )

    self._source = 0


def install_track_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui
    page_cls._mk_stat_title = staticmethod(_mk_stat_title)
    page_cls._mk_stat_row = staticmethod(_mk_stat_row)


__all__ = [
    "_build_ui",
    "_mk_stat_row",
    "_mk_stat_title",
    "install_track_page_sections",
]
