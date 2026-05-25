#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IncrementalTrainPage 的页面布局拆分。"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
)

from yolov8.gui.widgets.incremental_train_page_helpers import (
    _GROUP_BOX_STYLE,
    _HINT_TEXT_STYLE,
    _LOG_STYLE,
    _MUTED_TEXT_STYLE,
)
from yolov8.gui.widgets.yolo_support_panel import create_yolo_support_panel


def _mklbl(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(_MUTED_TEXT_STYLE)
    return label


def _placeholder_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(_HINT_TEXT_STYLE)
    label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
    return label


def _make_group_box(title: str) -> QGroupBox:
    box = QGroupBox(title)
    box.setStyleSheet(_GROUP_BOX_STYLE)
    return box


def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(14, 14, 14, 14)
    root.setSpacing(10)

    title = QLabel("增量学习")
    title.setObjectName("PageTitle")
    root.addWidget(title)

    desc = QLabel(
        "在基础模型上使用新数据继续微调，并通过知识蒸馏和层冻结降低灾难性遗忘。"
        "训练完成后，可以在旧验证集上对比更新后模型与基础模型的表现。"
    )
    desc.setStyleSheet(_HINT_TEXT_STYLE)
    desc.setWordWrap(True)
    root.addWidget(desc)

    cfg_box = _make_group_box(
        "训练配置（阶段二：针对难例定向微调）"
    )
    cfg_layout = QFormLayout(cfg_box)
    cfg_layout.setSpacing(8)

    model_row = QHBoxLayout()
    self._base_lbl = _placeholder_label("未选择文件")
    model_row.addWidget(self._base_lbl, 1)
    btn_model = QPushButton("浏览")
    btn_model.setObjectName("BtnSecondary")
    btn_model.setFixedWidth(70)
    btn_model.clicked.connect(self._choose_model)
    model_row.addWidget(btn_model)
    cfg_layout.addRow(self._mklbl("基础模型 (.pt):"), model_row)

    data_row = QHBoxLayout()
    self._data_lbl = _placeholder_label("未选择文件")
    data_row.addWidget(self._data_lbl, 1)
    btn_data = QPushButton("浏览")
    btn_data.setObjectName("BtnSecondary")
    btn_data.setFixedWidth(70)
    btn_data.clicked.connect(self._choose_data)
    data_row.addWidget(btn_data)
    cfg_layout.addRow(self._mklbl("新数据集 YAML:"), data_row)

    params_row = QHBoxLayout()
    self._ep_spin = QSpinBox()
    self._ep_spin.setRange(1, 500)
    self._ep_spin.setValue(30)
    self._ep_spin.setFixedWidth(70)
    params_row.addWidget(self._mklbl("训练轮次:"))
    params_row.addWidget(self._ep_spin)

    self._bs_spin = QSpinBox()
    self._bs_spin.setRange(1, 128)
    self._bs_spin.setValue(8)
    self._bs_spin.setFixedWidth(70)
    params_row.addWidget(self._mklbl("批大小:"))
    params_row.addWidget(self._bs_spin)

    self._lr_spin = QDoubleSpinBox()
    self._lr_spin.setRange(1e-7, 0.01)
    self._lr_spin.setValue(0.0001)
    self._lr_spin.setDecimals(7)
    self._lr_spin.setFixedWidth(100)
    params_row.addWidget(self._mklbl("学习率:"))
    params_row.addWidget(self._lr_spin)
    params_row.addStretch()
    cfg_layout.addRow(self._mklbl("训练参数:"), params_row)

    freeze_row = QHBoxLayout()
    self._freeze_spin = QSpinBox()
    self._freeze_spin.setRange(0, 24)
    self._freeze_spin.setValue(10)
    self._freeze_spin.setFixedWidth(60)
    self._freeze_spin.setToolTip(
        "冻结前 N 层以保护早期特征提取器。\n"
        "建议值:\n"
        "  YOLOv8n -> 10\n"
        "  YOLOv8s/m -> 15\n"
        "  YOLOv8l/x -> 20\n"
        "  0 = 所有层均参与训练"
    )
    freeze_row.addWidget(self._freeze_spin)
    freeze_hint = self._mklbl(
        "冻结早期特征层，仅让检测头优先适配新数据。"
    )
    freeze_row.addWidget(freeze_hint)
    freeze_row.addStretch()
    cfg_layout.addRow(self._mklbl("冻结层数:"), freeze_row)

    self._distill_chk = QCheckBox(
        "启用基础模型知识蒸馏"
    )
    self._distill_chk.setChecked(True)
    self._distill_chk.setStyleSheet(_MUTED_TEXT_STYLE)
    cfg_layout.addRow("", self._distill_chk)
    root.addWidget(cfg_box)

    btn_row = QHBoxLayout()
    self._btn_train = QPushButton("开始增量训练")
    self._btn_train.setObjectName("BtnPrimary")
    self._btn_train.setFixedWidth(190)
    self._btn_train.clicked.connect(self._on_train)
    btn_row.addWidget(self._btn_train)
    btn_row.addStretch()
    root.addLayout(btn_row)

    log_lbl = QLabel("训练日志")
    log_lbl.setObjectName("SectionTitle")
    root.addWidget(log_lbl)

    self._log_edit = QTextEdit()
    self._log_edit.setReadOnly(True)
    self._log_edit.setObjectName("CodeDisplay")
    self._log_edit.setStyleSheet(_LOG_STYLE)
    root.addWidget(self._log_edit, 2)

    root.addWidget(
        create_yolo_support_panel(
            self,
            self._refresh_support_panel,
            title="YOLO 支持矩阵",
            button_text="刷新支持矩阵",
            summary_text="正在读取增量训练当前模型的家族与任务能力...",
        )
    )

    eval_box = _make_group_box("遗忘评估（可选）")
    eval_layout = QVBoxLayout(eval_box)

    test_data_row = QHBoxLayout()
    test_data_row.addWidget(self._mklbl("旧数据集 YAML:"))
    self._test_data_lbl = _placeholder_label("未选择文件")
    test_data_row.addWidget(self._test_data_lbl, 1)
    btn_test_data = QPushButton("浏览")
    btn_test_data.setObjectName("BtnSecondary")
    btn_test_data.setFixedWidth(70)
    btn_test_data.clicked.connect(self._choose_test_data)
    test_data_row.addWidget(btn_test_data)
    eval_layout.addLayout(test_data_row)

    model_out_row = QHBoxLayout()
    model_out_row.addWidget(self._mklbl("更新后模型权重:"))
    self._new_model_lbl = _placeholder_label("训练完成后自动填入")
    model_out_row.addWidget(self._new_model_lbl, 1)
    btn_new_model = QPushButton("浏览")
    btn_new_model.setObjectName("BtnSecondary")
    btn_new_model.setFixedWidth(70)
    btn_new_model.clicked.connect(self._choose_new_model)
    model_out_row.addWidget(btn_new_model)
    eval_layout.addLayout(model_out_row)

    self._btn_eval = QPushButton("评估遗忘率")
    self._btn_eval.setObjectName("BtnSecondary")
    self._btn_eval.setFixedWidth(160)
    self._btn_eval.clicked.connect(self._on_eval)
    eval_layout.addWidget(self._btn_eval)

    self._eval_result_lbl = QLabel("")
    self._eval_result_lbl.setStyleSheet("color:#D1D5DB; font-size:11px;")
    self._eval_result_lbl.setWordWrap(True)
    eval_layout.addWidget(self._eval_result_lbl)
    root.addWidget(eval_box)


def install_incremental_train_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui
    page_cls._mklbl = staticmethod(_mklbl)


__all__ = [
    "_build_ui",
    "_mklbl",
    "install_incremental_train_page_sections",
]
