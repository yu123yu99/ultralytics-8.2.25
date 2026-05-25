#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AttentionPage 的页面布局拆分。"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.attention_page_helpers import (
    ATTENTION_MODULES,
    CHECKBOX_STYLE,
    INPUT_STYLE,
    MUTED_LABEL_STYLE,
    SECONDARY_LABEL_STYLE,
)


def _mklbl(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet("color:#9CA3AF; font-size:11px; margin-top:6px;")
    return label


def _build_modules_panel(self) -> QFrame:
    left_card = QFrame()
    left_card.setObjectName("Card")
    left_card.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Preferred,
    )
    layout = QVBoxLayout(left_card)

    title = QLabel("可用模块")
    title.setObjectName("SectionTitle")
    layout.addWidget(title)

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setStyleSheet("QScrollArea{background:transparent; border:none;}")

    inner = QWidget()
    inner_layout = QVBoxLayout(inner)
    inner_layout.setSpacing(4)

    self._checkboxes = {}
    for key, name, tip in ATTENTION_MODULES:
        checkbox = QCheckBox(f"{name} ({key})")
        checkbox.setToolTip(tip)
        checkbox.setStyleSheet(CHECKBOX_STYLE)
        inner_layout.addWidget(checkbox)
        self._checkboxes[key] = checkbox

    inner_layout.addStretch()
    scroll.setWidget(inner)
    layout.addWidget(scroll, 1)

    return left_card


def _build_combination_panel(self) -> QFrame:
    right_card = QFrame()
    right_card.setObjectName("Card")
    right_card.setFixedWidth(280)
    layout = QVBoxLayout(right_card)

    title = QLabel("组合模式")
    title.setObjectName("SectionTitle")
    layout.addWidget(title)

    hint = QLabel(
        "关闭时，所选模块将独立挂载；"
        "开启后，所选模块将按设定方式进行融合。"
    )
    hint.setStyleSheet("color:#6B7280; font-size:10px;")
    hint.setWordWrap(True)
    layout.addWidget(hint)

    self._combo_mode_chk = QCheckBox("启用组合模式")
    self._combo_mode_chk.setStyleSheet(CHECKBOX_STYLE)
    self._combo_mode_chk.toggled.connect(self._update_combo_state)
    layout.addWidget(self._combo_mode_chk)

    layout.addWidget(self._mklbl("组合类型:"))
    self._combo_type = QComboBox()
    self._combo_type.addItem("串行", "serial")
    self._combo_type.addItem("并行", "parallel")
    self._combo_type.addItem("嵌套", "nested")
    self._combo_type.setEnabled(False)
    self._combo_type.setFixedWidth(120)
    layout.addWidget(self._combo_type)

    layout.addWidget(self._mklbl("融合方式:"))
    self._fusion_combo = QComboBox()
    self._fusion_combo.addItem("相加", "add")
    self._fusion_combo.addItem("相乘", "mul")
    self._fusion_combo.addItem("拼接", "cat")
    self._fusion_combo.setEnabled(False)
    self._fusion_combo.setFixedWidth(90)
    layout.addWidget(self._fusion_combo)

    layout.addWidget(self._mklbl("作用层索引（逗号或区间）:"))
    self._layer_edit = QLineEdit("4,6,8")
    self._layer_edit.setEnabled(False)
    self._layer_edit.setStyleSheet(INPUT_STYLE)
    self._layer_edit.setPlaceholderText("例如: 4,6,8 或 4-10")
    layout.addWidget(self._layer_edit)

    layout.addStretch()

    self._validate_lbl = QLabel("")
    self._validate_lbl.setWordWrap(True)
    self._validate_lbl.setStyleSheet("font-size:10px;")
    layout.addWidget(self._validate_lbl)

    btn_validate = QPushButton("校验配置")
    btn_validate.setObjectName("BtnSecondary")
    btn_validate.clicked.connect(self._on_validate)
    layout.addWidget(btn_validate)

    btn_write = QPushButton("保存配置")
    btn_write.setObjectName("BtnPrimary")
    btn_write.clicked.connect(self._on_write)
    layout.addWidget(btn_write)

    btn_visualize = QPushButton("打开可视化")
    btn_visualize.setObjectName("BtnSecondary")
    btn_visualize.clicked.connect(self._on_visualize)
    layout.addWidget(btn_visualize)

    btn_clear = QPushButton("清空配置")
    btn_clear.setObjectName("BtnSecondary")
    btn_clear.clicked.connect(self._on_clear)
    layout.addWidget(btn_clear)

    return right_card


def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(14, 14, 14, 14)
    root.setSpacing(10)

    title = QLabel("注意力模块管理")
    title.setObjectName("PageTitle")
    root.addWidget(title)

    desc = QLabel(
        "选择一个或多个注意力模块，可选配置组合策略，"
        "并将结果写入 config.yaml 的 model.attention。"
    )
    desc.setStyleSheet(SECONDARY_LABEL_STYLE)
    desc.setWordWrap(True)
    root.addWidget(desc)

    content = QHBoxLayout()
    content.setSpacing(12)
    content.addWidget(self._build_modules_panel(), 3)
    content.addWidget(self._build_combination_panel())
    root.addLayout(content, 1)


def install_attention_page_sections(page_cls) -> None:
    page_cls._mklbl = staticmethod(_mklbl)
    page_cls._build_modules_panel = _build_modules_panel
    page_cls._build_combination_panel = _build_combination_panel
    page_cls._build_ui = _build_ui


__all__ = [
    "ATTENTION_MODULES",
    "_build_combination_panel",
    "_build_modules_panel",
    "_build_ui",
    "install_attention_page_sections",
]
