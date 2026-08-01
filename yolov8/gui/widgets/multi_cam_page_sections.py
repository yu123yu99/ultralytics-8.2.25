#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MultiCamPage 的页面布局。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
)

from yolov8.gui.widgets.control_metrics import apply_action_button_metrics
from yolov8.gui.widgets.responsive_layout import ResponsiveFlowLayout


def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(12, 12, 12, 12)
    root.setSpacing(10)

    root.addLayout(_build_header(self))

    splitter = QSplitter(Qt.Orientation.Horizontal)

    self._grid_widget = QFrame()
    self._grid_widget.setObjectName("Card")
    self._grid_layout = QGridLayout(self._grid_widget)
    self._grid_layout.setSpacing(6)
    self._grid_layout.setContentsMargins(8, 8, 8, 8)
    self._rebuild_grid(self._cam_spin.value())
    splitter.addWidget(self._grid_widget)

    splitter.addWidget(_build_reid_panel(self))
    splitter.setStretchFactor(0, 4)
    splitter.setStretchFactor(1, 1)
    root.addWidget(splitter, 1)

    root.addLayout(_build_stats_bar(self))

    self._cam_spin.valueChanged.connect(self._on_cam_count_changed)


def _build_header(self) -> ResponsiveFlowLayout:
    header = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)

    title = QLabel("多摄像头检测")
    title.setObjectName("CardTitleAccent")
    header.addWidget(title)

    header.addWidget(QLabel("视频源"))
    self._source_edit = QLineEdit()
    configured_sources = self._configured_sources()
    self._source_edit.setText("; ".join(configured_sources))
    self._source_edit.setPlaceholderText("0; 1; rtsp://host/stream")
    self._source_edit.setClearButtonEnabled(True)
    self._source_edit.setMinimumWidth(220)
    self._source_edit.editingFinished.connect(self._on_sources_edited)
    header.addWidget(self._source_edit, 1)

    header.addWidget(QLabel("摄像头数量"))
    self._cam_spin = QSpinBox()
    self._cam_spin.setRange(1, int(self._config.get("multi_camera.max_sources")))
    self._cam_spin.setValue(len(configured_sources))
    self._cam_spin.setFixedWidth(60)
    header.addWidget(self._cam_spin)

    default_conf = max(
        5,
        min(95, int(float(self._config.get_prediction_params()["conf"]) * 100)),
    )
    header.addWidget(QLabel("置信度"))
    self._conf_lbl = QLabel(f"{default_conf}%")
    self._conf_slider = QSlider(Qt.Orientation.Horizontal)
    self._conf_slider.setRange(5, 95)
    self._conf_slider.setValue(default_conf)
    self._conf_slider.setFixedWidth(80)
    self._conf_slider.valueChanged.connect(
        lambda value: self._conf_lbl.setText(f"{value}%")
    )
    header.addWidget(self._conf_slider)
    header.addWidget(self._conf_lbl)

    self._reid_chk = QCheckBox("跨摄像头 Re-ID")
    self._reid_chk.setChecked(True)
    self._reid_chk.setStyleSheet(
        "color:#10B981; font-size:11px; font-weight:bold;"
    )
    self._reid_chk.setToolTip(
        "在不同摄像头画面中匹配同一个目标。"
    )
    header.addWidget(self._reid_chk)

    self._nvr_chk = QCheckBox("NVR 取证剪辑")
    self._nvr_chk.setChecked(True)
    self._nvr_chk.setStyleSheet(
        "color:#F59E0B; font-size:11px; font-weight:bold;"
    )
    self._nvr_chk.setToolTip(
        "告警触发时自动生成短取证片段。"
    )
    header.addWidget(self._nvr_chk)

    self._btn_run = QPushButton("开始")
    self._btn_run.setObjectName("BtnPrimary")
    apply_action_button_metrics(self._btn_run, fixed_width=100)
    self._btn_run.clicked.connect(self._on_toggle)
    header.addWidget(self._btn_run)

    return header


def _build_reid_panel(self) -> QFrame:
    panel = QFrame()
    panel.setObjectName("Card")
    panel.setFixedWidth(280)

    layout = QVBoxLayout(panel)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(6)

    title = QLabel("跨摄像头 Re-ID 事件")
    title.setStyleSheet("color:#10B981; font-size:12px; font-weight:bold;")
    layout.addWidget(title)

    self._reid_log = QTextEdit()
    self._reid_log.setReadOnly(True)
    self._reid_log.setStyleSheet(
        "background:#080B14; color:#9CA3AF; font-size:10px; "
            "font-family:'Cascadia Code','Consolas','Courier New'; border:none;"
    )
    layout.addWidget(self._reid_log, 1)

    stat_row = QHBoxLayout()
    self._cross_lbl = QLabel("跨摄像头分组: 0")
    self._cross_lbl.setStyleSheet(
        "color:#00E5FF; font-size:18px; font-weight:700; padding:4px;"
    )
    stat_row.addWidget(self._cross_lbl)
    stat_row.addStretch()

    btn_clear = QPushButton("清空")
    btn_clear.setObjectName("BtnSecondary")
    apply_action_button_metrics(btn_clear, fixed_width=56)
    btn_clear.clicked.connect(self._reid_log.clear)
    stat_row.addWidget(btn_clear)
    layout.addLayout(stat_row)

    return panel


def _build_stats_bar(self) -> QHBoxLayout:
    stats_row = QHBoxLayout()

    self._fps_lbl = QLabel("FPS: 0")
    self._det_lbl = QLabel("每秒检测数: 0")
    self._stat_lbl = QLabel("就绪")
    self._backend_lbl = QLabel("推理后端: 待机")
    self._nvr_lbl = QLabel("NVR: 待机")
    self._backend_lbl.setStyleSheet("color:#6B7280; font-size:11px;")
    self._nvr_lbl.setStyleSheet("color:#F59E0B; font-size:11px;")

    for label in (self._fps_lbl, self._det_lbl, self._stat_lbl):
        label.setStyleSheet("color:#6B7280; font-size:11px;")
        stats_row.addWidget(label)
    stats_row.addWidget(self._backend_lbl)
    stats_row.addWidget(self._nvr_lbl)
    stats_row.addStretch()

    self._nvr_dir_btn = QPushButton("剪辑目录")
    self._nvr_dir_btn.setObjectName("BtnSecondary")
    apply_action_button_metrics(self._nvr_dir_btn, fixed_width=88)
    self._nvr_dir_btn.setToolTip("打开 NVR 取证剪辑目录")
    self._nvr_dir_btn.clicked.connect(self._on_open_nvr_dir)
    stats_row.addWidget(self._nvr_dir_btn)

    return stats_row


def install_multi_cam_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui


__all__ = ["_build_ui", "install_multi_cam_page_sections"]
