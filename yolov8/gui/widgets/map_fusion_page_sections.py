#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MapFusionPage 的页面布局拆分。"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from yolov8.gui.widgets.map_fusion_page_helpers import (
    _BG_CARD,
    _BORDER,
    _CYAN,
    _TEXT_MUTED,
)


def _build_ui(self) -> None:
    root = QHBoxLayout(self)
    root.setContentsMargins(10, 10, 10, 10)
    root.setSpacing(8)

    self._canvas = self._MapCanvas()
    self._canvas.camera_placed.connect(self._on_camera_placed)
    root.addWidget(self._canvas, 3)

    panel = QFrame()
    panel.setObjectName("Card")
    panel.setFixedWidth(260)
    panel.setStyleSheet(
        f"QFrame#Card{{background:{_BG_CARD}; border:1px solid {_BORDER}; border-radius:10px;}}"
    )
    panel_layout = QVBoxLayout(panel)
    panel_layout.setContentsMargins(10, 10, 10, 10)
    panel_layout.setSpacing(10)

    title = QLabel("CAD 地图融合")
    title.setStyleSheet(f"color:{_CYAN}; font-size:13px; font-weight:700;")
    panel_layout.addWidget(title)

    import_btn = QPushButton("导入地图背景")
    import_btn.setObjectName("BtnPrimary")
    import_btn.clicked.connect(self._on_import_map)
    panel_layout.addWidget(import_btn)

    cam_group = QGroupBox("摄像头标定")
    cam_group.setStyleSheet(
        f"QGroupBox {{ color:{_TEXT_MUTED}; font-size:10px; "
        f"border:1px solid {_BORDER}; border-radius:6px; padding-top:14px; }}"
    )
    cam_form = QFormLayout(cam_group)
    cam_form.setSpacing(6)

    self._cam_id_spin = QSpinBox()
    self._cam_id_spin.setRange(0, 7)
    self._cam_id_spin.setValue(0)
    cam_form.addRow("摄像头 ID:", self._cam_id_spin)

    self._fov_spin = QDoubleSpinBox()
    self._fov_spin.setRange(10, 180)
    self._fov_spin.setValue(90)
    self._fov_spin.setSuffix(" 度")
    cam_form.addRow("水平 FOV:", self._fov_spin)

    self._heading_spin = QDoubleSpinBox()
    self._heading_spin.setRange(0, 360)
    self._heading_spin.setValue(0)
    self._heading_spin.setSuffix(" 度")
    cam_form.addRow("朝向 (N=0):", self._heading_spin)

    self._radius_spin = QDoubleSpinBox()
    self._radius_spin.setRange(0.01, 0.5)
    self._radius_spin.setValue(0.15)
    self._radius_spin.setSingleStep(0.01)
    cam_form.addRow("覆盖半径:", self._radius_spin)

    self._place_btn = QPushButton("在地图上放置摄像头")
    self._place_btn.setObjectName("BtnSecondary")
    self._place_btn.setCheckable(True)
    self._place_btn.toggled.connect(self._canvas.set_place_mode)
    cam_form.addRow(self._place_btn)
    panel_layout.addWidget(cam_group)

    self._cam_list_lbl = QLabel("尚未配置摄像头")
    self._cam_list_lbl.setWordWrap(True)
    self._cam_list_lbl.setStyleSheet(f"color:{_TEXT_MUTED}; font-size:9px;")
    panel_layout.addWidget(self._cam_list_lbl)

    clear_btn = QPushButton("清空所有摄像头")
    clear_btn.setObjectName("BtnDanger")
    clear_btn.clicked.connect(self._on_clear_cameras)
    panel_layout.addWidget(clear_btn)

    panel_layout.addStretch()

    self._status_lbl = QLabel("空闲 | 等待检测结果...")
    self._status_lbl.setStyleSheet(f"color:{_TEXT_MUTED}; font-size:9px;")
    self._status_lbl.setWordWrap(True)
    panel_layout.addWidget(self._status_lbl)

    root.addWidget(panel)


def install_map_fusion_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui


__all__ = ["_build_ui", "install_map_fusion_page_sections"]
