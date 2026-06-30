#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UI sections extracted from Radar3DPage."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.control_metrics import apply_action_button_metrics
from yolov8.gui.widgets.radar_3d_page_helpers import _ImageCanvas

_BG_PRIMARY = "#0A0E1A"
_BG_SURFACE = "#131B2E"
_BORDER = "#1A2035"
_CYAN = "#00E5FF"
_TEXT_PRIMARY = "#E2E8F0"
_TEXT_MUTED = "#6B7280"
_TEXT_DIM = "#374151"
_SUCCESS = "#10B981"
_WARN = "#F59E0B"
_VIOLET = "#8B5CF6"
_NEON = "#39FF14"


def _setup_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(16, 16, 16, 16)
    root.setSpacing(12)

    root.addWidget(self._make_header())
    root.addWidget(self._make_param_panel())

    content = QHBoxLayout()
    content.setSpacing(12)
    
    from PySide6.QtWidgets import QStackedWidget
    self._radar_stack = QStackedWidget()
    
    self._depth_canvas = _ImageCanvas("单目深度图", _CYAN)
    self._radar_canvas = _ImageCanvas("全息俯视雷达", _NEON)
    
    from yolov8.vision.rendering.opengl_radar import OpenGLRadarWidget
    self._opengl_widget = OpenGLRadarWidget(self._cfg_proxy)
    
    self._radar_stack.addWidget(self._radar_canvas)
    self._radar_stack.addWidget(self._opengl_widget)
    
    content.addWidget(self._depth_canvas, 1)
    content.addWidget(self._radar_stack, 1)
    root.addLayout(content, 1)

    self._det_lbl = QLabel("3D 检测信息：等待数据…")
    self._det_lbl.setStyleSheet(
        f"color: {_TEXT_MUTED}; font-size: 11px; "
        f"background: {_BG_SURFACE}; border: 1px solid {_BORDER}; "
        f"border-radius: 6px; padding: 6px 10px;"
    )
    self._det_lbl.setWordWrap(True)
    root.addWidget(self._det_lbl)


def _make_header(self) -> QWidget:
    widget = QWidget()
    widget.setStyleSheet(
        f"""
            QWidget {{
                background: {_BG_SURFACE};
                border: 1px solid {_BORDER};
                border-radius: 10px;
            }}
        """
    )
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(16, 12, 16, 12)
    layout.setSpacing(12)

    icon = QLabel("🌐")
    icon.setFixedSize(36, 36)
    icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
    icon.setStyleSheet(
        f"background: rgba(139,92,246,0.2); border-radius: 8px; font-size: 18px;"
    )
    layout.addWidget(icon)

    col = QVBoxLayout()
    col.setSpacing(2)
    title = QLabel("三维数字孪生 · 全息雷达看板")
    title.setStyleSheet(f"color: {_TEXT_PRIMARY}; font-size: 15px; font-weight: 700;")
    col.addWidget(title)
    sub = QLabel("MiDaS 单目深度估计 → 2D 像素反投影至 3D 空间坐标 → 俯视雷达实时渲染")
    sub.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 11px;")
    col.addWidget(sub)
    layout.addLayout(col, 1)

    self._mode_lbl = QLabel("● 仿真演示模式")
    self._mode_lbl.setStyleSheet(f"color: {_WARN}; font-size: 11px; font-weight: 600;")
    layout.addWidget(self._mode_lbl)

    self._toggle_sim_btn = self._btn("切换: 仿真 / 实景", _VIOLET)
    self._toggle_sim_btn.clicked.connect(self._on_toggle_mode)
    layout.addWidget(self._toggle_sim_btn)

    self._load_video_btn = self._btn("📂 加载视频", _WARN)
    self._load_video_btn.clicked.connect(self._on_load_video)
    layout.addWidget(self._load_video_btn)
    return widget


def _make_param_panel(self) -> QWidget:
    box = QGroupBox("相机参数 & 全息雷达配置")
    box.setStyleSheet(
        f"""
            QGroupBox {{
                color: {_TEXT_MUTED};
                border: 1px solid {_BORDER};
                border-radius: 8px;
                margin-top: 6px;
                padding: 10px 12px 8px 12px;
                font-size: 10px; font-weight: bold;
            }}
            QGroupBox::title {{ subcontrol-origin: margin; left: 8px; }}
            QLabel {{ color: {_TEXT_MUTED}; font-size: 11px; }}
            QDoubleSpinBox, QSpinBox, QComboBox {{
                background: {_BG_PRIMARY};
                border: 1px solid {_BORDER};
                border-radius: 4px;
                color: {_TEXT_PRIMARY};
                font-size: 11px;
                padding: 2px 4px;
            }}
        """
    )
    layout = QHBoxLayout(box)
    layout.setSpacing(20)

    # 1. 动态加载相机内参（焦距和主点）配置（从全局配置读取，杜绝硬编码）
    cam_form = QFormLayout()
    cam_form.setSpacing(4)
    fx_val = self._cfg_proxy.get("vision.camera.fx", 640.0)
    fy_val = self._cfg_proxy.get("vision.camera.fy", 640.0)
    cx_val = self._cfg_proxy.get("vision.camera.cx", 320.0)
    cy_val = self._cfg_proxy.get("vision.camera.cy", 240.0)
    self._fx = self._dspin(400, 2000, fx_val)
    self._fy = self._dspin(400, 2000, fy_val)
    self._cx = self._dspin(0, 3000, cx_val)
    self._cy = self._dspin(0, 3000, cy_val)
    cam_form.addRow("焦距 fx:", self._fx)
    cam_form.addRow("焦距 fy:", self._fy)
    cam_form.addRow("主点 cx:", self._cx)
    cam_form.addRow("主点 cy:", self._cy)
    layout.addLayout(cam_form)

    # 2. 动态加载相机外参（挂高、俯仰角、偏航角）配置（从全局配置读取，杜绝硬编码）
    ext_form = QFormLayout()
    ext_form.setSpacing(4)
    h_val = self._cfg_proxy.get("vision.camera.height_m", 1.5)
    p_val = self._cfg_proxy.get("vision.camera.pitch_degrees", 15.0)
    y_val = self._cfg_proxy.get("vision.camera.yaw_degrees", 0.0)
    self._height = self._dspin(0.1, 20.0, h_val)
    self._pitch = self._dspin(-90.0, 90.0, p_val)
    self._yaw = self._dspin(-180.0, 180.0, y_val)
    ext_form.addRow("相机挂高(m):", self._height)
    ext_form.addRow("俯仰角(°):", self._pitch)
    ext_form.addRow("偏航角(°):", self._yaw)
    layout.addLayout(ext_form)

    # 3. 动态加载雷达配置（从全局配置读取，杜绝硬编码）
    radar_form = QFormLayout()
    radar_form.setSpacing(4)
    max_dist_val = self._cfg_proxy.get("vision.radar.max_distance_m", 50.0)
    fov_val = self._cfg_proxy.get("vision.radar.fov_degrees", 120.0)
    grid_sz_val = self._cfg_proxy.get("vision.radar.grid_size", 10.0)
    self._max_dist = self._dspin(5, 500, max_dist_val)
    self._fov = self._dspin(30, 180, fov_val)
    self._grid_sz = self._dspin(1, 50, grid_sz_val)
    
    self._depth_mdl = QComboBox()
    self._depth_mdl.addItems(
        ["midas (MiDaS_small)", "dpt (DPT_Large)", "sim (仿真模式)"]
    )
    cfg_mdl = self._cfg_proxy.get("vision.depth.model", "midas")
    if cfg_mdl == "dpt":
        self._depth_mdl.setCurrentIndex(1)
    elif cfg_mdl == "sim":
        self._depth_mdl.setCurrentIndex(2)
    else:
        self._depth_mdl.setCurrentIndex(0)

    radar_form.addRow("最大探测距离(m):", self._max_dist)
    radar_form.addRow("视场角(°):", self._fov)
    radar_form.addRow("网格间距(m):", self._grid_sz)
    radar_form.addRow("深度模型:", self._depth_mdl)
    
    self._view_mode_combo = QComboBox()
    self._view_mode_combo.addItems(["2D 全息雷达", "3D 粒子雷达"])
    self._view_mode_combo.currentIndexChanged.connect(self._on_view_mode_changed)
    radar_form.addRow("雷达视图模式:", self._view_mode_combo)
    
    layout.addLayout(radar_form)

    apply_btn = self._btn("✔ 应用参数", _SUCCESS)
    apply_btn.clicked.connect(self._apply_params)
    layout.addWidget(apply_btn)
    layout.addStretch()
    return box


def _btn(self, text: str, color: str) -> QPushButton:
    btn = QPushButton(text)
    apply_action_button_metrics(btn)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setStyleSheet(
        f"""
            QPushButton {{
                background: {color}22;
                border: 1px solid {color}55;
                border-radius: 6px;
                color: {color};
                font-size: 11px; font-weight: 600;
                padding: 3px 10px;
            }}
            QPushButton:hover {{ background: {color}33; border: 1px solid {color}; }}
        """
    )
    return btn


def _dspin(self, lo: float, hi: float, val: float) -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setRange(lo, hi)
    spin.setValue(val)
    spin.setFixedWidth(80)
    return spin


def install_radar_3d_page_sections(page_cls) -> None:
    page_cls._setup_ui = _setup_ui
    page_cls._make_header = _make_header
    page_cls._make_param_panel = _make_param_panel
    page_cls._btn = _btn
    page_cls._dspin = _dspin


__all__ = [
    "_btn",
    "_dspin",
    "_make_header",
    "_make_param_panel",
    "_setup_ui",
    "install_radar_3d_page_sections",
]
