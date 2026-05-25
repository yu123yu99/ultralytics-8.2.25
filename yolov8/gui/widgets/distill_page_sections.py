#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DistillPage 的页面布局拆分。"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
)

from yolov8.gui.widgets.distill_page_helpers import (
    ACCENT_LABEL_STYLE,
    LOG_STYLE,
    MUTED_LABEL_STYLE,
    SECONDARY_LABEL_STYLE,
)


def _lbl(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(MUTED_LABEL_STYLE)
    return label


def _build_paths_panel(self) -> QFrame:
    card = QFrame()
    card.setObjectName("Card")
    layout = QVBoxLayout(card)
    layout.setSpacing(8)

    for attr, display in [
        ("_teacher", "教师模型 (.pt):"),
        ("_student", "学生模型 (.pt):"),
        ("_data", "数据集配置 (.yaml):"),
    ]:
        row = QHBoxLayout()
        row.addWidget(self._lbl(display))
        label = QLabel("未选择")
        label.setStyleSheet(SECONDARY_LABEL_STYLE)
        label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Preferred,
        )
        row.addWidget(label, 1)
        setattr(self, f"{attr}_lbl", label)

        button = QPushButton("浏览")
        button.setObjectName("BtnSecondary")
        button.setFixedWidth(62)
        button.clicked.connect(lambda _, a=attr: self._pick_file(a))
        row.addWidget(button)
        layout.addLayout(row)

    return card


def _build_params_panel(self) -> QFrame:
    card = QFrame()
    card.setObjectName("Card")
    layout = QVBoxLayout(card)
    layout.setSpacing(8)

    param_row = QHBoxLayout()
    param_row.addWidget(self._lbl("训练轮次:"))
    self._ep = QSpinBox()
    self._ep.setRange(1, 500)
    self._ep.setValue(50)
    self._ep.setFixedWidth(70)
    param_row.addWidget(self._ep)

    param_row.addWidget(self._lbl("批次大小:"))
    self._bs = QSpinBox()
    self._bs.setRange(1, 128)
    self._bs.setValue(8)
    self._bs.setFixedWidth(70)
    param_row.addWidget(self._bs)

    param_row.addWidget(self._lbl("学习率:"))
    self._lr = QDoubleSpinBox()
    self._lr.setRange(1e-6, 0.1)
    self._lr.setValue(0.0001)
    self._lr.setDecimals(6)
    self._lr.setFixedWidth(90)
    param_row.addWidget(self._lr)

    param_row.addWidget(self._lbl("温度系数:"))
    self._temp = QDoubleSpinBox()
    self._temp.setRange(1.0, 20.0)
    self._temp.setValue(4.0)
    self._temp.setFixedWidth(80)
    param_row.addWidget(self._temp)

    param_row.addWidget(self._lbl("Alpha 系数:"))
    self._alpha = QDoubleSpinBox()
    self._alpha.setRange(0.0, 1.0)
    self._alpha.setValue(0.5)
    self._alpha.setSingleStep(0.1)
    self._alpha.setFixedWidth(70)
    param_row.addWidget(self._alpha)
    param_row.addStretch()
    layout.addLayout(param_row)

    mode_row = QHBoxLayout()
    mode_row.addWidget(self._lbl("蒸馏模式:"))
    self._intermediate_chk = QCheckBox(
        "启用中间特征蒸馏（精度更高，建议使用 GPU）"
    )
    self._intermediate_chk.setStyleSheet("color:#D1D5DB; font-size:11px;")
    self._intermediate_chk.setToolTip(
        "在中间特征上增加 MSE/注意力对齐约束。"
    )
    mode_row.addWidget(self._intermediate_chk)
    mode_row.addStretch()
    layout.addLayout(mode_row)

    self._btn = QPushButton("开始蒸馏")
    self._btn.setObjectName("BtnPrimary")
    self._btn.setFixedWidth(150)
    self._btn.clicked.connect(self._on_run)
    layout.addWidget(self._btn)

    return card


def _build_log_panel(self) -> QTextEdit:
    self._log = QTextEdit()
    self._log.setReadOnly(True)
    self._log.setStyleSheet(LOG_STYLE)
    return self._log


def _build_ui(self):
    root = QVBoxLayout(self)
    root.setContentsMargins(14, 14, 14, 14)
    root.setSpacing(10)

    title = QLabel("知识蒸馏")
    title.setObjectName("PageTitle")
    root.addWidget(title)

    root.addWidget(self._build_paths_panel())
    root.addWidget(self._build_params_panel())

    log_label = QLabel("训练日志")
    log_label.setStyleSheet(ACCENT_LABEL_STYLE)
    root.addWidget(log_label)
    root.addWidget(self._build_log_panel(), 1)


def install_distill_page_sections(page_cls) -> None:
    page_cls._lbl = staticmethod(_lbl)
    page_cls._build_paths_panel = _build_paths_panel
    page_cls._build_params_panel = _build_params_panel
    page_cls._build_log_panel = _build_log_panel
    page_cls._build_ui = _build_ui


__all__ = [
    "_build_log_panel",
    "_build_params_panel",
    "_build_paths_panel",
    "_build_ui",
    "install_distill_page_sections",
]
