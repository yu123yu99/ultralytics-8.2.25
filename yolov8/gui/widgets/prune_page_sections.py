#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PrunePage 的页面布局拆分。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from yolov8.gui.widgets.prune_page_helpers import (
    ACCENT_VALUE_STYLE,
    MUTED_LABEL_STYLE,
    PROGRESS_BAR_STYLE,
    SECONDARY_LABEL_STYLE,
)
from yolov8.gui.widgets.gui_defaults import get_gui_default, get_gui_float_default


def _lbl(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(MUTED_LABEL_STYLE)
    return label


def _build_controls_panel(self) -> QFrame:
    panel = QFrame()
    panel.setObjectName("Card")
    layout = QVBoxLayout(panel)
    layout.setSpacing(8)

    model_row = QHBoxLayout()
    model_row.addWidget(self._lbl("源模型 (.pt):"))
    self._model_lbl = QLabel("将使用 config.yaml 中的默认模型。")
    self._model_lbl.setStyleSheet(SECONDARY_LABEL_STYLE)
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

    prune_row = QHBoxLayout()
    prune_row.addWidget(self._lbl("剪枝类型:"))
    self._type_combo = QComboBox()
    self._type_combo.addItem("非结构化", "unstructured")
    self._type_combo.addItem("结构化", "structured")
    type_index = self._type_combo.findData(str(get_gui_default("prune.type")))
    if type_index >= 0:
        self._type_combo.setCurrentIndex(type_index)
    self._type_combo.setFixedWidth(140)
    prune_row.addWidget(self._type_combo)

    prune_row.addWidget(self._lbl("  剪枝比例:"))
    self._ratio_spin = QDoubleSpinBox()
    self._ratio_spin.setRange(0.05, 0.90)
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
    layout = QHBoxLayout(panel)
    layout.setSpacing(30)
    layout.setContentsMargins(20, 16, 20, 16)

    self._metrics = {}
    metric_specs = [
        ("original_size_mb", "原始大小 (MB)"),
        ("pruned_size_mb", "剪枝后大小 (MB)"),
        ("compression_ratio", "压缩率 (%)"),
    ]
    for name, label_text in metric_specs:
        column = QVBoxLayout()
        value_label = QLabel("-")
        value_label.setStyleSheet(ACCENT_VALUE_STYLE)
        value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        title_label = QLabel(label_text)
        title_label.setStyleSheet(SECONDARY_LABEL_STYLE)
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        column.addWidget(value_label)
        column.addWidget(title_label)
        layout.addLayout(column)
        self._metrics[name] = value_label

    self._btn_open = QPushButton("打开输出目录")
    self._btn_open.setObjectName("BtnSecondary")
    self._btn_open.setEnabled(False)
    self._btn_open.setFixedWidth(150)
    self._btn_open.clicked.connect(self._on_open_dir)
    layout.addWidget(self._btn_open, alignment=Qt.AlignmentFlag.AlignRight)

    return panel


def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(16, 16, 16, 16)
    root.setSpacing(12)

    title = QLabel("模型剪枝")
    title.setObjectName("PageTitle")
    root.addWidget(title)

    root.addWidget(self._build_controls_panel())

    self._progress = self._make_progress_bar()
    root.addWidget(self._progress)

    self._status_lbl = QLabel("准备开始剪枝。")
    self._status_lbl.setStyleSheet(SECONDARY_LABEL_STYLE)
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
    progress.setStyleSheet(PROGRESS_BAR_STYLE)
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
