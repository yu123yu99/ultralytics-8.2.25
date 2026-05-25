#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CompareEvalPage 的页面布局拆分。"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTextEdit,
    QVBoxLayout,
)

from yolov8.gui.widgets.yolo_support_panel import create_yolo_support_panel
from yolov8.gui.widgets.compare_eval_page_helpers import (
    LOG_STYLE,
    MUTED_LABEL_STYLE,
    SECONDARY_LABEL_STYLE,
    TABLE_STYLE,
)


def _lbl(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(MUTED_LABEL_STYLE)
    return label


def _build_control_panel(self) -> QFrame:
    panel = QFrame()
    panel.setObjectName("Card")
    layout = QVBoxLayout(panel)
    layout.setSpacing(8)

    row_d = QHBoxLayout()
    row_d.addWidget(self._lbl("数据集 (.yaml):"))
    self._data_lbl = QLabel("未选择")
    self._data_lbl.setStyleSheet(SECONDARY_LABEL_STYLE)
    self._data_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Preferred,
    )
    row_d.addWidget(self._data_lbl, 1)
    btn_d = QPushButton("浏览")
    btn_d.setObjectName("BtnSecondary")
    btn_d.setFixedWidth(64)
    btn_d.clicked.connect(self._pick_data)
    row_d.addWidget(btn_d)
    layout.addLayout(row_d)

    row_p = QHBoxLayout()
    row_p.addWidget(self._lbl("设备:"))
    self._dev_combo = QComboBox()
    self._dev_combo.addItem("CPU", "cpu")
    self._dev_combo.addItem("CUDA", "cuda")
    self._dev_combo.addItem("自动", "auto")
    self._dev_combo.setFixedWidth(80)
    row_p.addWidget(self._dev_combo)
    row_p.addWidget(self._lbl("  输入尺寸:"))
    self._imgsz_combo = QComboBox()
    self._imgsz_combo.addItems(["320", "416", "640", "1280"])
    self._imgsz_combo.setCurrentText("640")
    self._imgsz_combo.setFixedWidth(80)
    row_p.addWidget(self._imgsz_combo)
    row_p.addStretch()
    layout.addLayout(row_p)

    row_m = QHBoxLayout()
    row_m.addWidget(self._lbl(f"模型列表（最多 {self.MAX_MODELS} 个）:"))
    btn_add = QPushButton("+ 添加模型")
    btn_add.setObjectName("BtnSecondary")
    btn_add.setFixedWidth(110)
    btn_add.clicked.connect(self._add_model)
    row_m.addWidget(btn_add)
    btn_clr = QPushButton("清空")
    btn_clr.setObjectName("BtnSecondary")
    btn_clr.setFixedWidth(60)
    btn_clr.clicked.connect(self._clear_models)
    row_m.addWidget(btn_clr)
    layout.addLayout(row_m)

    self._model_list_lbl = QLabel("（空）")
    self._model_list_lbl.setStyleSheet("color:#6B7280; font-size:10px; padding:4px 0;")
    self._model_list_lbl.setWordWrap(True)
    layout.addWidget(self._model_list_lbl)

    self._btn = QPushButton("开始对比")
    self._btn.setObjectName("BtnPrimary")
    self._btn.setFixedWidth(150)
    self._btn.clicked.connect(self._on_run)
    layout.addWidget(self._btn)

    return panel


def _build_results_table(self) -> QTableWidget:
    self._table = QTableWidget()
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
    self._table.setStyleSheet(TABLE_STYLE)
    return self._table


def _build_log_panel(self) -> QTextEdit:
    self._log = QTextEdit()
    self._log.setReadOnly(True)
    self._log.setMaximumHeight(80)
    self._log.setStyleSheet(LOG_STYLE)
    return self._log


def _build_ui(self):
    root = QVBoxLayout(self)
    root.setContentsMargins(14, 14, 14, 14)
    root.setSpacing(10)

    title = QLabel("多模型对比评估")
    title.setObjectName("PageTitle")
    root.addWidget(title)

    root.addWidget(self._build_control_panel())
    root.addWidget(self._build_results_table(), 1)
    root.addWidget(
        create_yolo_support_panel(
            self,
            self._refresh_support_panel,
            title="YOLO 支持矩阵",
            button_text="刷新支持矩阵",
            summary_text="正在读取对比页当前模型的家族与任务能力...",
        )
    )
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
