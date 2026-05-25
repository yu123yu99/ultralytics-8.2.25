#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SecurityHubPage 的页面布局拆分。"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QFrame,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QTableWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.security_hub_page_helpers import (
    _LOG_STYLE,
    _MUTED_STYLE,
    _TABLE_STYLE,
)


def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(14, 14, 14, 14)
    root.setSpacing(10)

    title = QLabel("安全中心")
    title.setObjectName("PageTitle")
    root.addWidget(title)

    tabs = QTabWidget()
    tabs.setObjectName("PageTab")
    tabs.addTab(self._build_audit_tab(), "审计日志")
    tabs.addTab(self._build_scan_tab(), "逻辑扫描")
    tabs.addTab(self._build_report_tab(), "安全报告")
    self._tabs = tabs
    root.addWidget(tabs, 1)


def _build_audit_tab(self) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(8)

    controls = QHBoxLayout()
    btn_refresh = QPushButton("刷新")
    btn_refresh.setObjectName("BtnPrimary")
    btn_refresh.setFixedWidth(100)
    btn_refresh.clicked.connect(self._on_refresh_audit)

    btn_export = QPushButton("导出 CSV")
    btn_export.setObjectName("BtnSecondary")
    btn_export.setFixedWidth(100)
    btn_export.clicked.connect(self._on_export_audit_csv)

    self._audit_count_lbl = QLabel("总计: 0 条")
    self._audit_count_lbl.setStyleSheet(_MUTED_STYLE)
    controls.addWidget(btn_refresh)
    controls.addWidget(btn_export)
    controls.addWidget(self._audit_count_lbl)
    controls.addStretch()
    layout.addLayout(controls)

    self._audit_table = QTableWidget()
    self._audit_table.setColumnCount(6)
    self._audit_table.setHorizontalHeaderLabels(
        ["时间", "主题", "用户", "动作", "结果", "消息"]
    )
    self._audit_table.horizontalHeader().setSectionResizeMode(
        5, QHeaderView.ResizeMode.Stretch
    )
    for col in range(5):
        self._audit_table.horizontalHeader().setSectionResizeMode(
            col, QHeaderView.ResizeMode.ResizeToContents
        )
    self._audit_table.setAlternatingRowColors(True)
    self._audit_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    self._audit_table.setStyleSheet(_TABLE_STYLE)
    layout.addWidget(self._audit_table, 1)
    return widget


def _build_scan_tab(self) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(8)

    desc = QLabel(
        "对 AI 逻辑链执行压力测试和形式化检查，用于发现循环依赖、矛盾条件和高风险推理路径。"
    )
    desc.setStyleSheet(_MUTED_STYLE)
    desc.setWordWrap(True)
    layout.addWidget(desc)

    controls = QHBoxLayout()
    self._btn_scan = QPushButton("开始扫描")
    self._btn_scan.setObjectName("BtnPrimary")
    self._btn_scan.setFixedWidth(130)
    self._btn_scan.clicked.connect(self._on_scan)

    self._scan_score_lbl = QLabel("健康分数: --")
    self._scan_score_lbl.setStyleSheet(
        "color:#00E5FF; font-size:14px; font-weight:bold;"
    )
    controls.addWidget(self._btn_scan)
    controls.addWidget(self._scan_score_lbl)
    controls.addStretch()
    layout.addLayout(controls)

    self._score_bar = QProgressBar()
    self._score_bar.setRange(0, 100)
    self._score_bar.setValue(0)
    self._score_bar.setFixedHeight(8)
    self._score_bar.setStyleSheet(
        "QProgressBar{background:#111827;border-radius:4px;}"
        "QProgressBar::chunk{background:#10B981;border-radius:4px;}"
    )
    layout.addWidget(self._score_bar)

    self._scan_log = QTextEdit()
    self._scan_log.setReadOnly(True)
    self._scan_log.setObjectName("CodeDisplay")
    self._scan_log.setStyleSheet(_LOG_STYLE)
    layout.addWidget(self._scan_log, 1)

    vuln_label = QLabel("检测到的漏洞")
    vuln_label.setObjectName("SectionTitle")
    layout.addWidget(vuln_label)

    self._vuln_table = QTableWidget()
    self._vuln_table.setColumnCount(4)
    self._vuln_table.setHorizontalHeaderLabels(
        ["ID", "类型", "节点", "严重级别"]
    )
    self._vuln_table.horizontalHeader().setSectionResizeMode(
        1, QHeaderView.ResizeMode.Stretch
    )
    self._vuln_table.setAlternatingRowColors(True)
    self._vuln_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    self._vuln_table.setStyleSheet(_TABLE_STYLE)
    self._vuln_table.setMaximumHeight(140)
    layout.addWidget(self._vuln_table)
    return widget


def _build_report_tab(self) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(8)

    controls = QHBoxLayout()
    btn_generate = QPushButton("生成报告")
    btn_generate.setObjectName("BtnPrimary")
    btn_generate.setFixedWidth(150)
    btn_generate.clicked.connect(self._on_gen_report)
    controls.addWidget(btn_generate)
    controls.addStretch()
    layout.addLayout(controls)

    self._report_display = QTextEdit()
    self._report_display.setReadOnly(True)
    self._report_display.setStyleSheet(
        "background:#0D1117;color:#D1D5DB;"
            "font-family:'Cascadia Code','Consolas','Courier New';font-size:11px;border:none;"
    )
    layout.addWidget(self._report_display, 1)
    return widget


def install_security_hub_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui
    page_cls._build_audit_tab = _build_audit_tab
    page_cls._build_scan_tab = _build_scan_tab
    page_cls._build_report_tab = _build_report_tab


__all__ = [
    "_build_audit_tab",
    "_build_report_tab",
    "_build_scan_tab",
    "_build_ui",
    "install_security_hub_page_sections",
]
