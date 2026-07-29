#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AutoMLPage 的页面布局。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStyle,
    QTextEdit,
    QVBoxLayout,
)

from yolov8.gui.widgets.automl_page_helpers import _STRATEGIES
from yolov8.gui.widgets.gui_defaults import get_gui_int_default


def _build_ui(self) -> None:
    self.setObjectName("AutoMLPage")
    root = QVBoxLayout(self)
    root.setContentsMargins(14, 14, 14, 14)
    root.setSpacing(10)

    title = QLabel("AutoML 超参数搜索")
    title.setObjectName("CardTitleAccent")
    root.addWidget(title)

    splitter = QSplitter(Qt.Orientation.Horizontal)
    splitter.setObjectName("AutoMLSplitter")
    splitter.addWidget(_build_left_panel(self))
    splitter.addWidget(_build_right_panel(self))
    splitter.setStretchFactor(0, 1)
    splitter.setStretchFactor(1, 2)
    root.addWidget(splitter, 1)


def _build_left_panel(self) -> QFrame:
    left = QFrame()
    left.setObjectName("Card")
    left.setMaximumWidth(320)

    layout = QVBoxLayout(left)
    layout.setSpacing(10)

    self._model_lbl = QLabel("将使用默认训练模型")
    self._model_lbl.setObjectName("SecondaryText")
    self._model_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
    )
    self._btn_model_browse = _browse_button(
        self,
        "选择模型权重文件",
        self._choose_model,
    )
    layout.addLayout(
        _row("模型权重:", self._model_lbl, self._btn_model_browse)
    )

    self._data_lbl = QLabel("未选择")
    self._data_lbl.setObjectName("SecondaryText")
    self._data_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
    )
    self._btn_data_browse = _browse_button(
        self,
        "选择数据集配置文件",
        self._choose_data,
    )
    layout.addLayout(
        _row("数据集 YAML:", self._data_lbl, self._btn_data_browse)
    )

    self._strategy_combo = QComboBox()
    for label, value in _STRATEGIES:
        self._strategy_combo.addItem(label, value)
    self._strategy_combo.currentIndexChanged.connect(
        lambda _: self._on_strategy_changed(self._strategy_combo.currentData())
    )
    layout.addLayout(_simple_row("搜索策略:", self._strategy_combo))

    self._strategy_hint = QLabel("")
    self._strategy_hint.setObjectName("MutedText")
    self._strategy_hint.setWordWrap(True)
    layout.addWidget(self._strategy_hint)

    self._trials_spin = QSpinBox()
    self._trials_spin.setRange(2, 200)
    self._trials_spin.setValue(get_gui_int_default("automl.max_trials"))
    layout.addLayout(_simple_row("最大试验数:", self._trials_spin))

    self._epochs_spin = QSpinBox()
    self._epochs_spin.setRange(5, 500)
    self._epochs_spin.setValue(get_gui_int_default("automl.epochs_per_trial"))
    layout.addLayout(_simple_row("每轮训练次数:", self._epochs_spin))

    self._btn_run = QPushButton("开始搜索")
    self._btn_run.setObjectName("BtnPrimary")
    self._btn_run.clicked.connect(self._on_start)
    layout.addWidget(self._btn_run)

    sep = QFrame()
    sep.setFrameShape(QFrame.Shape.HLine)
    sep.setObjectName("SeparatorLine")
    layout.addWidget(sep)

    lbl_best = QLabel("最优参数")
    lbl_best.setObjectName("SectionTitle")
    layout.addWidget(lbl_best)

    self._best_text = QTextEdit()
    self._best_text.setReadOnly(True)
    self._best_text.setPlaceholderText("最优参数会显示在这里。")
    self._best_text.setMaximumHeight(130)
    self._best_text.setObjectName("CodeDisplay")
    layout.addWidget(self._best_text)

    self._btn_apply = QPushButton("写回 config.yaml")
    self._btn_apply.setObjectName("BtnSecondary")
    self._btn_apply.setEnabled(False)
    self._btn_apply.clicked.connect(self._on_apply)
    layout.addWidget(self._btn_apply)

    layout.addStretch()
    return left


def _build_right_panel(self) -> QFrame:
    right = QFrame()
    right.setObjectName("Card")
    layout = QVBoxLayout(right)

    lbl_log = QLabel("搜索日志")
    lbl_log.setObjectName("SectionTitle")
    layout.addWidget(lbl_log)

    self._log_edit = QTextEdit()
    self._log_edit.setReadOnly(True)
    self._log_edit.setObjectName("LogTextEdit")
    layout.addWidget(self._log_edit, 1)

    btn_clear = QPushButton("清空日志")
    btn_clear.setObjectName("BtnSecondary")
    btn_clear.setFixedWidth(80)
    btn_clear.clicked.connect(self._log_edit.clear)
    layout.addWidget(btn_clear, alignment=Qt.AlignmentFlag.AlignRight)

    return right


def _simple_row(label_text: str, widget) -> QHBoxLayout:
    row = QHBoxLayout()
    label = QLabel(label_text)
    label.setFixedWidth(100)
    label.setObjectName("MutedText")
    row.addWidget(label)
    row.addWidget(widget, 1)
    return row


def _row(label_text: str, content, button) -> QHBoxLayout:
    row = QHBoxLayout()
    label = QLabel(label_text)
    label.setFixedWidth(100)
    label.setObjectName("MutedText")
    row.addWidget(label)

    inner = QHBoxLayout()
    inner.addWidget(content, 1)
    inner.addWidget(button)
    row.addLayout(inner, 1)
    return row


def _browse_button(owner, accessible_name: str, callback) -> QPushButton:
    button = QPushButton()
    button.setObjectName("BtnSecondary")
    button.setFixedWidth(
        get_gui_int_default("automl_page.browse_button_width_px")
    )
    button.setIcon(
        owner.style().standardIcon(
            QStyle.StandardPixmap.SP_DialogOpenButton
        )
    )
    button.setToolTip(accessible_name)
    button.setAccessibleName(accessible_name)
    button.clicked.connect(callback)
    return button


def install_automl_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui


__all__ = ["_build_ui", "install_automl_page_sections"]
