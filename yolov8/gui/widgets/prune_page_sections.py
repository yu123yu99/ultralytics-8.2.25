#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PrunePage 的页面布局拆分。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from yolov8.gui.widgets.gui_defaults import get_gui_default, get_gui_float_default


def _lbl(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("MutedText")
    return label


def _build_controls_panel(self) -> QFrame:
    panel = QFrame()
    panel.setObjectName("Card")
    layout = QVBoxLayout(panel)
    layout.setSpacing(8)

    model_row = QHBoxLayout()
    model_row.addWidget(self._lbl("源模型 (.pt):"))
    self._model_lbl = QLabel("将使用 config.yaml 中的默认模型。")
    self._model_lbl.setObjectName("MutedText")
    self._model_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Preferred,
    )
    model_row.addWidget(self._model_lbl, 1)
    btn_model = QPushButton("浏览...")
    btn_model.setObjectName("BtnSecondary")
    btn_model.setFixedWidth(70)
    btn_model.clicked.connect(self._on_choose_model)
    model_row.addWidget(btn_model)
    layout.addLayout(model_row)

    data_row = QHBoxLayout()
    data_row.addWidget(self._lbl("验收数据集:"))
    self._data_lbl = QLabel("请选择包含验证集的数据集 YAML。")
    self._data_lbl.setObjectName("MutedText")
    self._data_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Preferred,
    )
    data_row.addWidget(self._data_lbl, 1)
    btn_data = QPushButton("浏览...")
    btn_data.setObjectName("BtnSecondary")
    btn_data.setFixedWidth(70)
    btn_data.clicked.connect(self._on_choose_data)
    data_row.addWidget(btn_data)
    layout.addLayout(data_row)

    prune_row = QHBoxLayout()
    prune_row.addWidget(self._lbl("剪枝类型:"))
    self._type_combo = QComboBox()
    self._type_combo.addItem("结构化通道剪枝", "structured")
    type_index = self._type_combo.findData(str(get_gui_default("prune.type")))
    if type_index >= 0:
        self._type_combo.setCurrentIndex(type_index)
    self._type_combo.setFixedWidth(140)
    prune_row.addWidget(self._type_combo)

    prune_row.addWidget(self._lbl("  剪枝比例:"))
    self._ratio_spin = QDoubleSpinBox()
    self._ratio_spin.setRange(self._minimum_ratio, self._maximum_ratio)
    self._ratio_spin.setValue(get_gui_float_default("prune.ratio"))
    self._ratio_spin.setSingleStep(get_gui_float_default("prune.ratio_step"))
    self._ratio_spin.setFixedWidth(80)
    prune_row.addWidget(self._ratio_spin)
    prune_row.addStretch()
    layout.addLayout(prune_row)

    return panel


def _build_results_panel(self) -> QFrame:
    panel = QFrame()
    panel.setObjectName("Card")
    layout = QGridLayout(panel)
    layout.setHorizontalSpacing(24)
    layout.setVerticalSpacing(8)
    layout.setContentsMargins(20, 16, 20, 16)

    self._metrics = {}
    metric_specs = [
        ("original_size_mb", "原始大小 (MB)"),
        ("pruned_size_mb", "产物大小 (MB)"),
        ("compression_ratio", "文件减少 (%)"),
        ("parameter_reduction_ratio", "参数减少 (%)"),
        ("macs_reduction_ratio", "MAC 减少 (%)"),
        ("baseline_map50", "基线 mAP50"),
        ("pruned_map50", "剪枝 mAP50"),
        ("map50_retention", "mAP50 保留 (%)"),
    ]
    for index, (name, label_text) in enumerate(metric_specs):
        column = QVBoxLayout()
        value_label = QLabel("-")
        value_label.setObjectName("MetricValue")
        value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        title_label = QLabel(label_text)
        title_label.setObjectName("MetricLabel")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        column.addWidget(value_label)
        column.addWidget(title_label)
        layout.addLayout(column, index // 4, index % 4)
        self._metrics[name] = value_label

    self._btn_open = QPushButton("打开输出目录")
    self._btn_open.setObjectName("BtnSecondary")
    self._btn_open.setEnabled(False)
    self._btn_open.setFixedWidth(150)
    self._btn_open.clicked.connect(self._on_open_dir)
    layout.addWidget(
        self._btn_open,
        2,
        0,
        1,
        4,
        alignment=Qt.AlignmentFlag.AlignRight,
    )

    return panel


def _build_ui(self) -> None:
    self.setObjectName("CentralWidget")
    root = QVBoxLayout(self)
    root.setContentsMargins(16, 16, 16, 16)
    root.setSpacing(12)

    title = QLabel("模型剪枝")
    title.setObjectName("PageTitle")
    root.addWidget(title)

    root.addWidget(self._build_controls_panel())

    self._progress = self._make_progress_bar()
    root.addWidget(self._progress)

    self._status_lbl = QLabel("准备执行真实结构化通道剪枝。")
    self._status_lbl.setObjectName("MutedText")
    root.addWidget(self._status_lbl)

    self._btn_run = QPushButton("开始剪枝")
    self._btn_run.setObjectName("BtnPrimary")
    self._btn_run.setFixedWidth(130)
    self._btn_run.clicked.connect(self._on_run)
    root.addWidget(self._btn_run, alignment=Qt.AlignmentFlag.AlignLeft)

    root.addWidget(self._build_results_panel())
    root.addStretch()


def _make_progress_bar():
    from PySide6.QtWidgets import QProgressBar

    progress = QProgressBar()
    progress.setRange(0, 100)
    progress.setValue(0)
    progress.setObjectName("ProgressCyan")
    return progress


def install_prune_page_sections(page_cls) -> None:
    page_cls._lbl = staticmethod(_lbl)
    page_cls._make_progress_bar = staticmethod(_make_progress_bar)
    page_cls._build_controls_panel = _build_controls_panel
    page_cls._build_results_panel = _build_results_panel
    page_cls._build_ui = _build_ui


__all__ = [
    "_build_controls_panel",
    "_build_results_panel",
    "_build_ui",
    "install_prune_page_sections",
]
