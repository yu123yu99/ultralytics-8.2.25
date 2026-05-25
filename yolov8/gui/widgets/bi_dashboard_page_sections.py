#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BIDashboardPage 的页面布局拆分。"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from yolov8.gui.widgets.bi_dashboard_page_helpers import (
    _BarChartWidget,
    _HeatmapWidget,
    _LineChartWidget,
)

_CYAN = "#00E5FF"
_TEXT_MUTED = "#6B7280"


def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(12, 12, 12, 12)
    root.setSpacing(10)

    ctrl = QHBoxLayout()
    title = QLabel("实时 BI 看板")
    title.setStyleSheet(
        f"color:{_CYAN}; font-size:15px; font-weight:700; letter-spacing:1px;"
    )
    ctrl.addWidget(title)
    ctrl.addStretch()

    ctrl.addWidget(QLabel("时间窗口:"))
    self._window_combo = QComboBox()
    self._window_combo.addItems(["最近 30 分钟", "最近 1 小时", "最近 4 小时", "最近 24 小时"])
    self._window_combo.setCurrentIndex(1)
    self._window_combo.currentIndexChanged.connect(self._on_window_changed)
    self._window_combo.setFixedWidth(120)
    ctrl.addWidget(self._window_combo)

    self._export_btn = QPushButton("导出 CSV")
    self._export_btn.setObjectName("BtnSecondary")
    self._export_btn.setFixedWidth(90)
    self._export_btn.clicked.connect(self._on_export)
    ctrl.addWidget(self._export_btn)

    self._refresh_btn = QPushButton("刷新")
    self._refresh_btn.setObjectName("BtnPrimary")
    self._refresh_btn.setFixedWidth(70)
    self._refresh_btn.clicked.connect(self._refresh)
    ctrl.addWidget(self._refresh_btn)

    root.addLayout(ctrl)

    charts_grid = QGridLayout()
    charts_grid.setSpacing(8)

    self._line_chart = _LineChartWidget("检测趋势")
    self._line_chart.setObjectName("Card")
    charts_grid.addWidget(self._line_chart, 0, 0, 1, 2)

    self._bar_chart = _BarChartWidget("类别排行（前 10）")
    self._bar_chart.setObjectName("Card")
    charts_grid.addWidget(self._bar_chart, 1, 0)

    self._heatmap = _HeatmapWidget()
    self._heatmap.setObjectName("Card")
    charts_grid.addWidget(self._heatmap, 1, 1)

    charts_grid.setRowStretch(0, 2)
    charts_grid.setRowStretch(1, 3)
    charts_grid.setColumnStretch(0, 1)
    charts_grid.setColumnStretch(1, 2)
    root.addLayout(charts_grid, 1)

    self._status_lbl = QLabel("等待数据...")
    self._status_lbl.setStyleSheet(f"color:{_TEXT_MUTED}; font-size:10px;")
    root.addWidget(self._status_lbl)


def install_bi_dashboard_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui


__all__ = ["_build_ui", "install_bi_dashboard_page_sections"]
