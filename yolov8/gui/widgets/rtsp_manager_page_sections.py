#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RTSPManagerPage 的页面布局拆分。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.rtsp_manager_page_helpers import (
    _StreamView,
    _button_style,
)
from yolov8.gui.widgets.control_metrics import apply_action_button_metrics
from yolov8.gui.widgets.gui_defaults import get_gui_bool_default, get_gui_float_default

_BG_PRIMARY = "#0A0E1A"
_BG_SURFACE = "#131B2E"
_BORDER = "#1A2035"
_CYAN = "#00E5FF"
_TEXT_PRIMARY = "#E2E8F0"
_TEXT_MUTED = "#6B7280"
_TEXT_DIM = "#374151"
_SUCCESS = "#10B981"
_WARN = "#F59E0B"
_ERROR = "#EF4444"
_INDIGO = "#6366F1"


def _setup_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(16, 16, 16, 16)
    root.setSpacing(12)

    root.addWidget(self._make_header())

    splitter = QSplitter(Qt.Orientation.Vertical)
    splitter.setHandleWidth(4)
    splitter.setStyleSheet(f"QSplitter::handle {{ background: {_BORDER}; }}")
    splitter.addWidget(self._make_preview_area())
    splitter.addWidget(self._make_control_area())
    splitter.setSizes([500, 280])
    root.addWidget(splitter, 1)

    self._status = QLabel("就绪 - RTSP 管理器尚未启动")
    self._status.setStyleSheet(f"color: {_TEXT_DIM}; font-size: 10px; padding: 4px 8px;")
    root.addWidget(self._status)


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

    icon = QLabel("RT")
    icon.setFixedSize(36, 36)
    icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
    icon.setStyleSheet(
        f"""
        background: rgba(99,102,241,0.2); border-radius: 8px;
        color: {_INDIGO}; font-size: 18px;
    """
    )
    layout.addWidget(icon)

    col = QVBoxLayout()
    col.setSpacing(2)
    title = QLabel("工业 RTSP 流中心")
    title.setStyleSheet(f"color: {_TEXT_PRIMARY}; font-size: 15px; font-weight: 700;")
    col.addWidget(title)
    sub = QLabel(
        "管理 RTSP、摄像头和文件源，支持实时预览、状态跟踪和自动重连。"
    )
    sub.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 11px;")
    col.addWidget(sub)
    layout.addLayout(col, 1)

    self._all_start_btn = self._btn("全部启动", _SUCCESS)
    self._all_start_btn.clicked.connect(self._on_start_all)
    self._all_stop_btn = self._btn("全部停止", _ERROR)
    self._all_stop_btn.clicked.connect(self._on_stop_all)
    layout.addWidget(self._all_start_btn)
    layout.addWidget(self._all_stop_btn)
    return widget


def _make_preview_area(self) -> QWidget:
    widget = QFrame()
    widget.setObjectName("PreviewArea")
    widget.setStyleSheet(
        f"""
        QFrame#PreviewArea {{
            background: {_BG_PRIMARY};
            border: 1px solid {_BORDER};
            border-radius: 10px;
        }}
    """
    )
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(8, 8, 8, 8)
    layout.setSpacing(6)

    title_row = QHBoxLayout()
    title = QLabel("预览网格（最多 4 路）")
    title.setStyleSheet(f"color: {_TEXT_PRIMARY}; font-size: 12px; font-weight: 600;")
    title_row.addWidget(title)
    title_row.addStretch()
    layout.addLayout(title_row)

    self._grid = QGridLayout()
    self._grid.setSpacing(6)
    for i in range(4):
        placeholder = _StreamView(f"ch{i + 1}", f"通道 {i + 1}")
        self._grid.addWidget(placeholder, i // 2, i % 2)
    layout.addLayout(self._grid, 1)
    return widget


def _make_control_area(self) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)

    hdr = QHBoxLayout()
    title = QLabel("通道管理")
    title.setStyleSheet(f"color: {_TEXT_PRIMARY}; font-size: 13px; font-weight: 600;")
    hdr.addWidget(title)
    hdr.addStretch()

    for text, color, slot in [
        ("添加通道", _CYAN, self._on_add_channel),
        ("移除通道", _ERROR, self._on_remove_channel),
        ("启动所选", _SUCCESS, self._on_start_selected),
        ("停止所选", _WARN, self._on_stop_selected),
    ]:
        btn = self._btn(text, color)
        btn.clicked.connect(slot)
        hdr.addWidget(btn)
    layout.addLayout(hdr)

    self._status_table = QTableWidget()
    self._status_table.setColumnCount(8)
    self._status_table.setHorizontalHeaderLabels(
        ["ID", "名称", "来源", "状态", "FPS", "丢帧", "重连次数", "重试倒计时"]
    )
    self._status_table.horizontalHeader().setSectionResizeMode(
        2, QHeaderView.ResizeMode.Stretch
    )
    for col in (0, 1, 3, 4, 5, 6, 7):
        self._status_table.horizontalHeader().setSectionResizeMode(
            col, QHeaderView.ResizeMode.ResizeToContents
        )
    self._status_table.setAlternatingRowColors(True)
    self._status_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    self._status_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    self._status_table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
    self._status_table.itemSelectionChanged.connect(self._on_channel_selection_changed)
    self._status_table.setStyleSheet(
        f"""
        QTableWidget {{
            background: {_BG_PRIMARY};
            color: {_TEXT_PRIMARY};
            border: 1px solid {_BORDER};
            border-radius: 8px;
            font-size: 12px;
        }}
        QHeaderView::section {{
            background: {_BG_SURFACE};
            color: {_TEXT_MUTED};
            border: none;
            padding: 5px;
            font-size: 10px;
        }}
        QTableWidget::item:alternate {{ background: #0D1120; }}
        QTableWidget::item:selected  {{ background: #1A2035; }}
    """
    )
    layout.addWidget(self._status_table, 1)

    policy_card = QFrame()
    policy_card.setStyleSheet(
        f"""
        QFrame {{
            background: {_BG_SURFACE};
            border: 1px solid {_BORDER};
            border-radius: 8px;
        }}
        """
    )
    policy_layout = QVBoxLayout(policy_card)
    policy_layout.setContentsMargins(10, 10, 10, 10)
    policy_layout.setSpacing(8)

    policy_title = QLabel("摄像头级推理策略")
    policy_title.setStyleSheet(f"color: {_TEXT_PRIMARY}; font-size: 12px; font-weight: 600;")
    policy_layout.addWidget(policy_title)

    row_model = QHBoxLayout()
    row_model.addWidget(QLabel("模型:"))
    self._policy_model_edit = QLineEdit()
    self._policy_model_edit.setPlaceholderText("例如：yolov8/weights/helmet_best.pt")
    row_model.addWidget(self._policy_model_edit, 1)
    policy_layout.addLayout(row_model)

    row_conf = QHBoxLayout()
    row_conf.addWidget(QLabel("置信度:"))
    self._policy_conf_spin = QDoubleSpinBox()
    self._policy_conf_spin.setRange(0.01, 1.0)
    self._policy_conf_spin.setDecimals(2)
    self._policy_conf_spin.setSingleStep(get_gui_float_default("rtsp_manager.policy_conf_step"))
    self._policy_conf_spin.setValue(get_gui_float_default("rtsp_manager.policy_conf"))
    row_conf.addWidget(self._policy_conf_spin)
    row_conf.addWidget(QLabel("ROI:"))
    self._policy_roi_edit = QLineEdit()
    self._policy_roi_edit.setPlaceholderText("例如：0,0,1920,1080")
    row_conf.addWidget(self._policy_roi_edit, 1)
    policy_layout.addLayout(row_conf)

    row_rule = QHBoxLayout()
    row_rule.addWidget(QLabel("告警规则:"))
    self._policy_alert_rule_edit = QLineEdit()
    self._policy_alert_rule_edit.setPlaceholderText("例如：安全帽缺失/越界告警")
    row_rule.addWidget(self._policy_alert_rule_edit, 1)
    self._policy_enabled_chk = QCheckBox("启用该策略")
    self._policy_enabled_chk.setChecked(get_gui_bool_default("rtsp_manager.policy_enabled"))
    row_rule.addWidget(self._policy_enabled_chk)
    policy_layout.addLayout(row_rule)

    row_action = QHBoxLayout()
    self._policy_save_btn = self._btn("保存当前策略", _CYAN)
    self._policy_save_btn.clicked.connect(self._on_save_camera_policy)
    row_action.addWidget(self._policy_save_btn)
    self._policy_batch_enable_btn = self._btn("批量启用策略", _SUCCESS)
    self._policy_batch_enable_btn.clicked.connect(self._on_batch_enable_camera_policies)
    row_action.addWidget(self._policy_batch_enable_btn)
    self._policy_batch_disable_btn = self._btn("批量停用策略", _WARN)
    self._policy_batch_disable_btn.clicked.connect(self._on_batch_disable_camera_policies)
    row_action.addWidget(self._policy_batch_disable_btn)
    row_action.addStretch()
    policy_layout.addLayout(row_action)

    self._policy_summary_lbl = QLabel("请选择一个摄像头通道后再编辑专属推理策略。")
    self._policy_summary_lbl.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 11px;")
    self._policy_summary_lbl.setWordWrap(True)
    policy_layout.addWidget(self._policy_summary_lbl)

    layout.addWidget(policy_card)
    return widget


def _btn(self, text: str, color: str) -> QPushButton:
    btn = QPushButton(text)
    apply_action_button_metrics(btn)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setStyleSheet(_button_style(color))
    return btn


def install_rtsp_manager_page_sections(page_cls) -> None:
    page_cls._setup_ui = _setup_ui
    page_cls._make_header = _make_header
    page_cls._make_preview_area = _make_preview_area
    page_cls._make_control_area = _make_control_area
    page_cls._btn = _btn


__all__ = [
    "_btn",
    "_make_control_area",
    "_make_header",
    "_make_preview_area",
    "_setup_ui",
    "install_rtsp_manager_page_sections",
]
