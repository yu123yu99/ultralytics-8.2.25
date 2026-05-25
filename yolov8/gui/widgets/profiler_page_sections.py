#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ProfilerPage 的页面布局拆分。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QVBoxLayout,
)

from yolov8.gui.widgets.gui_defaults import get_gui_default, get_gui_int_default


def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(14, 14, 14, 14)
    root.setSpacing(10)

    title = QLabel("逐层性能分析")
    title.setObjectName("PageTitle")
    root.addWidget(title)

    root.addWidget(self._build_config_card())

    self._progress = QProgressBar()
    self._progress.setRange(0, 0)
    self._progress.setVisible(False)
    self._progress.setStyleSheet(
        "QProgressBar{background:#111827;border-radius:4px;height:14px;}"
        "QProgressBar::chunk{background:#00E5FF;border-radius:4px;}"
    )
    root.addWidget(self._progress)

    self._status_lbl = QLabel("就绪 - 请选择模型并开始分析")
    self._status_lbl.setStyleSheet("color:#6B7280; font-size:11px;")
    root.addWidget(self._status_lbl)

    root.addWidget(self._build_results_table(), 1)
    root.addLayout(self._build_summary_row())


def _build_config_card(self):
    cfg = QFrame()
    cfg.setObjectName("Card")
    layout = QHBoxLayout(cfg)
    layout.setSpacing(14)

    layout.addWidget(self._lbl("模型:"))
    self._model_lbl = QLabel("将使用 config.yaml 中的默认模型")
    self._model_lbl.setStyleSheet("color:#6B7280; font-size:11px;")
    self._model_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
    )
    layout.addWidget(self._model_lbl, 1)

    btn_model = QPushButton("浏览")
    btn_model.setObjectName("BtnSecondary")
    btn_model.setFixedWidth(60)
    btn_model.clicked.connect(self._on_choose)
    layout.addWidget(btn_model)

    layout.addWidget(self._lbl("设备:"))
    self._dev_combo = QComboBox()
    self._dev_combo.addItem("CPU", "cpu")
    self._dev_combo.addItem("CUDA", "cuda")
    device_index = self._dev_combo.findData(
        str(get_gui_default("profiler.default_device"))
    )
    if device_index >= 0:
        self._dev_combo.setCurrentIndex(device_index)
    self._dev_combo.setFixedWidth(80)
    layout.addWidget(self._dev_combo)

    layout.addWidget(self._lbl("图像尺寸:"))
    self._imgsz_combo = QComboBox()
    self._imgsz_combo.addItems(["320", "416", "640", "1280"])
    self._imgsz_combo.setCurrentText(str(get_gui_default("profiler.default_imgsz")))
    self._imgsz_combo.setFixedWidth(80)
    layout.addWidget(self._imgsz_combo)

    layout.addWidget(self._lbl("重复次数:"))
    self._repeat_spin = QSpinBox()
    self._repeat_spin.setRange(1, 100)
    self._repeat_spin.setValue(get_gui_int_default("profiler.repeat_count"))
    self._repeat_spin.setFixedWidth(60)
    layout.addWidget(self._repeat_spin)

    self._btn = QPushButton("开始分析")
    self._btn.setObjectName("BtnPrimary")
    self._btn.setFixedWidth(110)
    self._btn.clicked.connect(self._on_run)
    layout.addWidget(self._btn)
    return cfg


def _build_results_table(self):
    self._table = QTableWidget()
    self._table.setColumnCount(5)
    self._table.setHorizontalHeaderLabels(
        ["层名称", "类型", "参数量", "延迟 (ms)", "输出形状"]
    )
    self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    self._table.horizontalHeader().setSectionResizeMode(
        1, QHeaderView.ResizeMode.ResizeToContents
    )
    self._table.horizontalHeader().setSectionResizeMode(
        2, QHeaderView.ResizeMode.ResizeToContents
    )
    self._table.horizontalHeader().setSectionResizeMode(
        3, QHeaderView.ResizeMode.ResizeToContents
    )
    self._table.horizontalHeader().setSectionResizeMode(
        4, QHeaderView.ResizeMode.ResizeToContents
    )
    self._table.setAlternatingRowColors(True)
    self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    self._table.setSortingEnabled(True)
    self._table.setStyleSheet(
        "QTableWidget{background:#0D1117;color:#D1D5DB;border:none;font-size:11px;}"
        "QHeaderView::section{background:#161B22;color:#9CA3AF;border:none;padding:4px;}"
        "QTableWidget::item:alternate{background:#111827;}"
        "QTableWidget::item:selected{background:#1D4ED8;}"
    )
    return self._table


def _build_summary_row(self):
    row = QHBoxLayout()

    self._total_lbl = QLabel("总层数: —")
    self._total_ms = QLabel("总延迟: — ms")
    self._top_layer = QLabel("最慢层: —")
    for label in (self._total_lbl, self._total_ms, self._top_layer):
        label.setStyleSheet("color:#6B7280; font-size:11px;")
        row.addWidget(label)
    row.addStretch()

    btn_export = QPushButton("导出 CSV")
    btn_export.setObjectName("BtnSecondary")
    btn_export.setFixedWidth(100)
    btn_export.clicked.connect(self._on_export_csv)
    row.addWidget(btn_export)

    btn_hw = QPushButton("硬件压力")
    btn_hw.setObjectName("BtnPrimary")
    btn_hw.setStyleSheet(
        "background:#EF4444; color:#FFF; font-weight:bold; border-radius:4px;"
    )
    btn_hw.clicked.connect(self._open_hw)
    row.addWidget(btn_hw)

    btn_align = QPushButton("精度对齐")
    btn_align.setObjectName("BtnPrimary")
    btn_align.setStyleSheet(
        "background:#8B5CF6; color:#FFF; font-weight:bold; border-radius:4px;"
    )
    btn_align.clicked.connect(self._open_align)
    row.addWidget(btn_align)
    return row


def _lbl(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet("color:#9CA3AF; font-size:11px;")
    return label


def install_profiler_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui
    page_cls._build_config_card = _build_config_card
    page_cls._build_results_table = _build_results_table
    page_cls._build_summary_row = _build_summary_row
    page_cls._lbl = staticmethod(_lbl)


__all__ = [
    "_build_config_card",
    "_build_results_table",
    "_build_summary_row",
    "_build_ui",
    "_lbl",
    "install_profiler_page_sections",
]
