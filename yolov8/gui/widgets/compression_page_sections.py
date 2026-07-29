#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CompressionPage 的页面布局。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.gui_defaults import (
    get_gui_default,
    get_gui_bool_default,
    get_gui_float_default,
)


def _build_ui(self) -> None:
    self.setObjectName("CentralWidget")
    root = QVBoxLayout(self)
    root.setContentsMargins(14, 14, 14, 14)
    root.setSpacing(10)

    title = QLabel("联合压缩流程")
    title.setObjectName("PageTitle")
    root.addWidget(title)

    splitter = QSplitter(Qt.Orientation.Horizontal)
    splitter.addWidget(self._build_controls_panel())
    splitter.addWidget(self._build_results_panel())
    splitter.setStretchFactor(0, 0)
    splitter.setStretchFactor(1, 1)
    root.addWidget(splitter, 1)


def _build_controls_panel(self) -> QWidget:
    left = QFrame()
    left.setObjectName("Card")
    left.setMaximumWidth(300)
    layout = QVBoxLayout(left)
    layout.setSpacing(8)

    layout.addWidget(self._mklbl("模型权重 (.pt):"))
    model_row = QHBoxLayout()
    self._model_lbl = QLabel("未选择模型")
    self._model_lbl.setObjectName("MutedText")
    self._model_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
    )
    model_row.addWidget(self._model_lbl, 1)
    btn_model = QPushButton("浏览")
    btn_model.setObjectName("BtnSecondary")
    btn_model.setFixedWidth(60)
    btn_model.clicked.connect(self._choose_model)
    model_row.addWidget(btn_model)
    layout.addLayout(model_row)

    layout.addWidget(self._mklbl("验收/校准数据集:"))
    data_row = QHBoxLayout()
    self._data_lbl = QLabel("未选择数据集 YAML")
    self._data_lbl.setObjectName("MutedText")
    self._data_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
    )
    data_row.addWidget(self._data_lbl, 1)
    btn_data = QPushButton("浏览")
    btn_data.setObjectName("BtnSecondary")
    btn_data.setFixedWidth(60)
    btn_data.clicked.connect(self._choose_data)
    data_row.addWidget(btn_data)
    layout.addLayout(data_row)

    layout.addWidget(self._mklbl("输出目录:"))
    out_row = QHBoxLayout()
    self._out_lbl = QLabel("默认: runs/compression")
    self._out_lbl.setObjectName("MutedText")
    self._out_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
    )
    out_row.addWidget(self._out_lbl, 1)
    btn_output = QPushButton("浏览")
    btn_output.setObjectName("BtnSecondary")
    btn_output.setFixedWidth(60)
    btn_output.clicked.connect(self._choose_output)
    out_row.addWidget(btn_output)
    layout.addLayout(out_row)

    layout.addWidget(self._mklbl("压缩阶段:"))
    self._chk_quant = QCheckBox("量化")
    self._chk_quant.setChecked(
        get_gui_bool_default("compression.quantization_enabled")
    )
    layout.addWidget(self._chk_quant)

    self._chk_prune = QCheckBox("剪枝")
    self._chk_prune.setChecked(get_gui_bool_default("compression.pruning_enabled"))
    layout.addWidget(self._chk_prune)

    layout.addWidget(self._mklbl("量化类型:"))
    self._quant_combo = QComboBox()
    self._quant_combo.addItem("INT8", "int8")
    self._quant_combo.addItem("FP16", "fp16")
    quant_index = self._quant_combo.findData(
        str(get_gui_default("compression.quant_type"))
    )
    if quant_index >= 0:
        self._quant_combo.setCurrentIndex(quant_index)
    self._quant_combo.setFixedWidth(80)
    self._quant_combo.setEnabled(self._chk_quant.isChecked())
    self._chk_quant.toggled.connect(self._quant_combo.setEnabled)
    layout.addWidget(self._quant_combo)

    layout.addWidget(
        self._mklbl(
            "剪枝比例 "
            f"({self._pruning_policy.minimum_ratio:.2f}"
            f"~{self._pruning_policy.maximum_ratio:.2f}):"
        )
    )
    self._prune_spin = QDoubleSpinBox()
    self._prune_spin.setRange(
        self._pruning_policy.minimum_ratio,
        self._pruning_policy.maximum_ratio,
    )
    self._prune_spin.setSingleStep(get_gui_float_default("compression.prune_step"))
    self._prune_spin.setValue(self._pipeline_config.pruning_config["ratio"])
    self._prune_spin.setFixedWidth(80)
    self._prune_spin.setEnabled(self._chk_prune.isChecked())
    self._chk_prune.toggled.connect(self._prune_spin.setEnabled)
    layout.addWidget(self._prune_spin)

    layout.addWidget(self._mklbl("最低精度要求 (mAP50):"))
    self._min_acc_spin = QDoubleSpinBox()
    self._min_acc_spin.setRange(0.0, 1.0)
    self._min_acc_spin.setSingleStep(
        get_gui_float_default("compression.min_accuracy_step")
    )
    self._min_acc_spin.setValue(
        float(
            self._config.get(
                "optimization.min_accuracy",
                get_gui_float_default("compression.min_accuracy"),
            )
        )
    )
    self._min_acc_spin.setFixedWidth(80)
    layout.addWidget(self._min_acc_spin)

    layout.addStretch()

    self._btn_run = QPushButton("开始压缩")
    self._btn_run.setObjectName("BtnPrimary")
    self._btn_run.clicked.connect(self._on_run)
    layout.addWidget(self._btn_run)
    return left


def _build_results_panel(self) -> QWidget:
    right = QWidget()
    layout = QVBoxLayout(right)
    layout.setContentsMargins(8, 0, 0, 0)
    layout.setSpacing(8)

    self._progress = QProgressBar()
    self._progress.setRange(0, 0)
    self._progress.setVisible(False)
    self._progress.setFixedHeight(6)
    self._progress.setObjectName("ProgressCyan")
    layout.addWidget(self._progress)

    log_lbl = QLabel("压缩日志")
    log_lbl.setObjectName("SectionTitle")
    layout.addWidget(log_lbl)

    self._log_edit = QTextEdit()
    self._log_edit.setReadOnly(True)
    self._log_edit.setObjectName("CodeDisplay")
    layout.addWidget(self._log_edit, 2)

    result_lbl = QLabel("阶段结果")
    result_lbl.setObjectName("SectionTitle")
    layout.addWidget(result_lbl)

    self._table = QTableWidget()
    self._table.setObjectName("DataTable")
    self._table.setColumnCount(4)
    self._table.setHorizontalHeaderLabels(
        ["阶段", "方法", "压缩率", "精度下降 (mAP50)"]
    )
    header = self._table.horizontalHeader()
    self._table.verticalHeader().setVisible(False)
    header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
    header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
    self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    self._table.setAlternatingRowColors(True)
    layout.addWidget(self._table, 1)
    return right


def _mklbl(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("MutedText")
    return label


def install_compression_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui
    page_cls._build_controls_panel = _build_controls_panel
    page_cls._build_results_panel = _build_results_panel
    page_cls._mklbl = staticmethod(_mklbl)


__all__ = [
    "_build_controls_panel",
    "_build_results_panel",
    "_build_ui",
    "_mklbl",
    "install_compression_page_sections",
]
