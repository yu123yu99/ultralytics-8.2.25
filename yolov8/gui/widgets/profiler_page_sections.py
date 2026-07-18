#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ProfilerPage 的页面布局拆分。"""
from __future__ import annotations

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
    self.setObjectName("CentralWidget")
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
    self._progress.setObjectName("ProgressCyan")
    root.addWidget(self._progress)

    self._status_lbl = QLabel("就绪 - 请选择模型并开始分析")
    self._status_lbl.setObjectName("MutedText")
    root.addWidget(self._status_lbl)

    root.addWidget(self._build_results_table(), 1)
    root.addLayout(self._build_summary_row())


def _build_config_card(self):
    cfg = QFrame()
    cfg.setObjectName("Card")
    layout = QVBoxLayout(cfg)
    layout.setSpacing(8)

    model_row = QHBoxLayout()
    model_row.addWidget(self._lbl("模型:"))
    self._model_lbl = QLabel("将使用 config.yaml 中的默认模型")
    self._model_lbl.setObjectName("MutedText")
    self._model_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
    )
    model_row.addWidget(self._model_lbl, 1)
    self._model_btn = QPushButton("浏览")
    self._model_btn.setObjectName("BtnSecondary")
    self._model_btn.setFixedWidth(60)
    self._model_btn.clicked.connect(self._on_choose)
    model_row.addWidget(self._model_btn)
    layout.addLayout(model_row)

    settings_row = QHBoxLayout()
    settings_row.setSpacing(12)
    settings_row.addWidget(self._lbl("设备:"))
    self._dev_combo = QComboBox()
    self._dev_combo.addItem("CPU", "cpu")
    self._dev_combo.addItem("CUDA", "cuda")
    self._dev_combo.addItem("自动", "auto")
    device_index = self._dev_combo.findData(
        str(get_gui_default("profiler.default_device"))
    )
    if device_index >= 0:
        self._dev_combo.setCurrentIndex(device_index)
    self._dev_combo.setFixedWidth(80)
    settings_row.addWidget(self._dev_combo)

    settings_row.addWidget(self._lbl("图像尺寸:"))
    self._imgsz_combo = QComboBox()
    self._imgsz_combo.addItems(
        [str(value) for value in get_gui_default("profiler.image_sizes")]
    )
    self._imgsz_combo.setCurrentText(str(get_gui_default("profiler.default_imgsz")))
    self._imgsz_combo.setFixedWidth(80)
    settings_row.addWidget(self._imgsz_combo)

    settings_row.addWidget(self._lbl("重复次数:"))
    self._repeat_spin = QSpinBox()
    self._repeat_spin.setRange(
        get_gui_int_default("profiler.repeat_min"),
        get_gui_int_default("profiler.repeat_max"),
    )
    self._repeat_spin.setValue(get_gui_int_default("profiler.repeat_count"))
    self._repeat_spin.setFixedWidth(60)
    settings_row.addWidget(self._repeat_spin)
    settings_row.addStretch()

    self._btn = QPushButton("开始分析")
    self._btn.setObjectName("BtnPrimary")
    self._btn.setFixedWidth(110)
    self._btn.clicked.connect(self._on_run)
    settings_row.addWidget(self._btn)
    self._stop_btn = QPushButton("停止")
    self._stop_btn.setObjectName("BtnDanger")
    self._stop_btn.setFixedWidth(70)
    self._stop_btn.setEnabled(False)
    self._stop_btn.clicked.connect(self._on_stop)
    settings_row.addWidget(self._stop_btn)
    layout.addLayout(settings_row)
    return cfg


def _build_results_table(self):
    self._table = QTableWidget()
    self._table.setObjectName("DataTable")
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
    return self._table


def _build_summary_row(self):
    row = QHBoxLayout()

    self._total_lbl = QLabel("总层数: —")
    self._total_ms = QLabel("总延迟: — ms")
    self._top_layer = QLabel("最慢层: —")
    for label in (self._total_lbl, self._total_ms, self._top_layer):
        label.setObjectName("MutedText")
        row.addWidget(label)
    row.addStretch()

    self._export_btn = QPushButton("导出 CSV")
    self._export_btn.setObjectName("BtnSecondary")
    self._export_btn.setFixedWidth(100)
    self._export_btn.setEnabled(False)
    self._export_btn.clicked.connect(self._on_export_csv)
    row.addWidget(self._export_btn)

    self._hw_btn = QPushButton("硬件压力")
    self._hw_btn.setObjectName("BtnDanger")
    self._hw_btn.clicked.connect(self._open_hw)
    row.addWidget(self._hw_btn)

    self._align_btn = QPushButton("精度对齐")
    self._align_btn.setObjectName("BtnEnsemble")
    self._align_btn.clicked.connect(self._open_align)
    row.addWidget(self._align_btn)
    return row


def _lbl(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("MutedText")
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
