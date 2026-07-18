#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CompareEvalPage 的页面布局拆分。"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTextEdit,
    QVBoxLayout,
)

from yolov8.gui.widgets.gui_defaults import (
    get_gui_bool_default,
    get_gui_default,
    get_gui_float_default,
    get_gui_int_default,
)
from yolov8.gui.widgets.yolo_support_panel import create_yolo_support_panel


def _lbl(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("MutedText")
    return label


def _build_control_panel(self) -> QFrame:
    panel = QFrame()
    panel.setObjectName("Card")
    layout = QVBoxLayout(panel)
    layout.setSpacing(8)

    row_d = QHBoxLayout()
    row_d.addWidget(self._lbl("数据集 (.yaml):"))
    self._data_lbl = QLabel("未选择")
    self._data_lbl.setObjectName("SecondaryText")
    self._data_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Preferred,
    )
    row_d.addWidget(self._data_lbl, 1)
    self._data_btn = QPushButton("浏览")
    self._data_btn.setObjectName("BtnSecondary")
    self._data_btn.setFixedWidth(64)
    self._data_btn.clicked.connect(self._pick_data)
    row_d.addWidget(self._data_btn)
    layout.addLayout(row_d)

    row_p = QHBoxLayout()
    row_p.addWidget(self._lbl("设备:"))
    self._dev_combo = QComboBox()
    self._dev_combo.addItem("CPU", "cpu")
    self._dev_combo.addItem("CUDA", "cuda")
    self._dev_combo.addItem("自动", "auto")
    device_index = self._dev_combo.findData(
        str(get_gui_default("compare_eval_page.default_device"))
    )
    if device_index >= 0:
        self._dev_combo.setCurrentIndex(device_index)
    self._dev_combo.setFixedWidth(80)
    row_p.addWidget(self._dev_combo)
    row_p.addWidget(self._lbl("  输入尺寸:"))
    self._imgsz_combo = QComboBox()
    self._imgsz_combo.addItems(
        [str(value) for value in get_gui_default("compare_eval_page.image_sizes")]
    )
    self._imgsz_combo.setCurrentText(
        str(get_gui_default("compare_eval_page.default_imgsz"))
    )
    self._imgsz_combo.setFixedWidth(80)
    row_p.addWidget(self._imgsz_combo)
    row_p.addWidget(self._lbl("  批大小:"))
    self._batch_spin = QSpinBox()
    self._batch_spin.setRange(
        get_gui_int_default("compare_eval_page.batch_min"),
        get_gui_int_default("compare_eval_page.batch_max"),
    )
    self._batch_spin.setValue(
        get_gui_int_default("compare_eval_page.batch_size")
    )
    self._batch_spin.setFixedWidth(70)
    row_p.addWidget(self._batch_spin)
    row_p.addWidget(self._lbl("  数据线程:"))
    self._workers_spin = QSpinBox()
    self._workers_spin.setRange(
        get_gui_int_default("compare_eval_page.workers_min"),
        get_gui_int_default("compare_eval_page.workers_max"),
    )
    self._workers_spin.setValue(
        get_gui_int_default("compare_eval_page.workers")
    )
    self._workers_spin.setFixedWidth(60)
    row_p.addWidget(self._workers_spin)
    row_p.addStretch()
    layout.addLayout(row_p)

    row_t = QHBoxLayout()
    row_t.addWidget(self._lbl("置信度:"))
    self._conf_spin = QDoubleSpinBox()
    self._conf_spin.setRange(0.0, 1.0)
    self._conf_spin.setDecimals(3)
    self._conf_spin.setSingleStep(
        get_gui_float_default("compare_eval_page.threshold_step")
    )
    self._conf_spin.setValue(
        get_gui_float_default("compare_eval_page.conf_threshold")
    )
    self._conf_spin.setFixedWidth(80)
    row_t.addWidget(self._conf_spin)
    row_t.addWidget(self._lbl("IoU:"))
    self._iou_spin = QDoubleSpinBox()
    self._iou_spin.setRange(0.0, 1.0)
    self._iou_spin.setDecimals(2)
    self._iou_spin.setSingleStep(
        get_gui_float_default("compare_eval_page.threshold_step")
    )
    self._iou_spin.setValue(
        get_gui_float_default("compare_eval_page.iou_threshold")
    )
    self._iou_spin.setFixedWidth(80)
    row_t.addWidget(self._iou_spin)
    self._plots_check = QCheckBox("生成评估与对比图表")
    self._plots_check.setChecked(
        get_gui_bool_default("compare_eval_page.generate_plots")
    )
    row_t.addWidget(self._plots_check)
    row_t.addStretch()
    layout.addLayout(row_t)

    row_m = QHBoxLayout()
    row_m.addWidget(self._lbl(f"模型列表（最多 {self._max_models} 个）:"))
    self._add_model_btn = QPushButton("+ 添加模型")
    self._add_model_btn.setObjectName("BtnSecondary")
    self._add_model_btn.setFixedWidth(110)
    self._add_model_btn.clicked.connect(self._add_model)
    row_m.addWidget(self._add_model_btn)
    self._clear_models_btn = QPushButton("清空")
    self._clear_models_btn.setObjectName("BtnSecondary")
    self._clear_models_btn.setFixedWidth(60)
    self._clear_models_btn.clicked.connect(self._clear_models)
    row_m.addWidget(self._clear_models_btn)
    layout.addLayout(row_m)

    self._model_list_lbl = QLabel("（空）")
    self._model_list_lbl.setObjectName("MutedText")
    self._model_list_lbl.setWordWrap(True)
    layout.addWidget(self._model_list_lbl)

    self._btn = QPushButton("开始对比")
    self._btn.setObjectName("BtnPrimary")
    self._btn.setFixedWidth(150)
    self._btn.clicked.connect(self._on_run)
    self._stop_btn = QPushButton("停止")
    self._stop_btn.setObjectName("BtnDanger")
    self._stop_btn.setFixedWidth(80)
    self._stop_btn.setEnabled(False)
    self._stop_btn.clicked.connect(self._on_stop)
    self._export_btn = QPushButton("导出 CSV")
    self._export_btn.setObjectName("BtnSecondary")
    self._export_btn.setFixedWidth(100)
    self._export_btn.setEnabled(False)
    self._export_btn.clicked.connect(self._on_export_csv)
    action_row = QHBoxLayout()
    action_row.addWidget(self._btn)
    action_row.addWidget(self._stop_btn)
    action_row.addWidget(self._export_btn)
    action_row.addStretch()
    layout.addLayout(action_row)

    return panel


def _build_results_table(self) -> QTableWidget:
    self._table = QTableWidget()
    self._table.setObjectName("DataTable")
    self._table.setColumnCount(6)
    self._table.setHorizontalHeaderLabels(
        ["模型", "mAP50", "mAP50-95", "精确率", "召回率", "推理耗时(ms)"]
    )
    self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    for column in range(1, 6):
        self._table.horizontalHeader().setSectionResizeMode(
            column,
            QHeaderView.ResizeMode.ResizeToContents,
        )
    self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    self._table.setAlternatingRowColors(True)
    self._table.setMinimumHeight(
        get_gui_int_default("compare_eval_page.results_table_min_height")
    )
    return self._table


def _build_log_panel(self) -> QTextEdit:
    self._log = QTextEdit()
    self._log.setObjectName("LogTextEdit")
    self._log.setReadOnly(True)
    self._log.setMaximumHeight(80)
    return self._log


def _build_ui(self):
    self.setObjectName("CentralWidget")
    root = QVBoxLayout(self)
    root.setContentsMargins(14, 14, 14, 14)
    root.setSpacing(10)

    title = QLabel("多模型对比评估")
    title.setObjectName("PageTitle")
    root.addWidget(title)

    root.addWidget(self._build_control_panel())
    root.addWidget(self._build_results_table(), 1)
    support_panel = create_yolo_support_panel(
        self,
        self._refresh_support_panel,
        title="YOLO 支持矩阵",
        button_text="刷新支持矩阵",
        summary_text="正在读取对比页当前模型的家族与任务能力...",
    )
    support_panel.setMaximumHeight(
        get_gui_int_default("compare_eval_page.support_panel_max_height")
    )
    root.addWidget(support_panel)
    root.addWidget(self._build_log_panel())


def install_compare_eval_page_sections(page_cls) -> None:
    page_cls._lbl = staticmethod(_lbl)
    page_cls._build_control_panel = _build_control_panel
    page_cls._build_results_table = _build_results_table
    page_cls._build_log_panel = _build_log_panel
    page_cls._build_ui = _build_ui


__all__ = [
    "_build_control_panel",
    "_build_log_panel",
    "_build_results_table",
    "_build_ui",
    "install_compare_eval_page_sections",
]
