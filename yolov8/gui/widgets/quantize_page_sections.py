#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QuantizePage 的页面布局拆分。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from yolov8.gui.widgets.quantize_page_helpers import (
    ACCENT_LABEL_STYLE,
    MUTED_LABEL_STYLE,
    PROGRESS_BAR_STYLE,
    SECONDARY_LABEL_STYLE,
)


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
    btn_model.clicked.connect(self._on_choose)
    model_row.addWidget(btn_model)
    layout.addLayout(model_row)

    quant_row = QHBoxLayout()
    quant_row.addWidget(self._lbl("量化类型:"))
    self._type_combo = QComboBox()
    self._type_combo.addItem("动态量化", "dynamic")
    self._type_combo.addItem("INT8", "int8")
    self._type_combo.addItem("FP16", "fp16")
    self._type_combo.addItem("混合精度", "hybrid")
    self._type_combo.setFixedWidth(130)
    self._type_combo.setToolTip(
        "混合精度会在敏感层保留 FP16，其余层使用 INT8。"
    )
    self._type_combo.currentIndexChanged.connect(
        lambda _: self._on_type_changed(self._type_combo.currentData())
    )
    quant_row.addWidget(self._type_combo)

    quant_row.addWidget(self._lbl("  输入尺寸:"))
    self._imgsz_combo = QComboBox()
    self._imgsz_combo.addItems(["320", "416", "512", "640", "1280"])
    self._imgsz_combo.setCurrentText("640")
    self._imgsz_combo.setFixedWidth(80)
    quant_row.addWidget(self._imgsz_combo)
    quant_row.addStretch()
    layout.addLayout(quant_row)

    cal_row = QHBoxLayout()
    cal_row.addWidget(self._lbl("INT8 校准数据集（可选 YAML）:"))
    self._cal_lbl = QLabel("未选择，静态 INT8 校准将被跳过。")
    self._cal_lbl.setStyleSheet(SECONDARY_LABEL_STYLE)
    self._cal_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Preferred,
    )
    cal_row.addWidget(self._cal_lbl, 1)
    btn_cal = QPushButton("浏览")
    btn_cal.setObjectName("BtnSecondary")
    btn_cal.setFixedWidth(60)
    btn_cal.clicked.connect(self._on_choose_cal)
    cal_row.addWidget(btn_cal)
    layout.addLayout(cal_row)

    return panel


def _build_result_panel(self) -> QFrame:
    panel = QFrame()
    panel.setObjectName("Card")
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(6)

    title = QLabel("量化结果")
    title.setStyleSheet(ACCENT_LABEL_STYLE)
    layout.addWidget(title)

    self._out_path_lbl = QLabel("-")
    self._out_path_lbl.setStyleSheet("color:#D1D5DB; font-size:11px;")
    self._out_path_lbl.setWordWrap(True)
    layout.addWidget(self._out_path_lbl)

    self._size_lbl = QLabel("文件大小: -")
    self._size_lbl.setStyleSheet(MUTED_LABEL_STYLE)
    layout.addWidget(self._size_lbl)

    self._btn_open = QPushButton("打开目录")
    self._btn_open.setObjectName("BtnSecondary")
    self._btn_open.setFixedWidth(110)
    self._btn_open.setEnabled(False)
    self._btn_open.clicked.connect(self._on_open_dir)
    layout.addWidget(self._btn_open)

    return panel


def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(16, 16, 16, 16)
    root.setSpacing(12)

    title = QLabel("模型量化")
    title.setObjectName("PageTitle")
    root.addWidget(title)

    root.addWidget(self._build_controls_panel())

    self._progress = QProgressBar()
    self._progress.setRange(0, 100)
    self._progress.setStyleSheet(PROGRESS_BAR_STYLE)
    root.addWidget(self._progress)

    self._status_lbl = QLabel("准备开始量化。")
    self._status_lbl.setStyleSheet(SECONDARY_LABEL_STYLE)
    root.addWidget(self._status_lbl)

    self._btn = QPushButton("开始量化")
    self._btn.setObjectName("BtnPrimary")
    self._btn.setFixedWidth(140)
    self._btn.clicked.connect(self._on_run)
    root.addWidget(self._btn, alignment=Qt.AlignmentFlag.AlignLeft)

    root.addWidget(self._build_result_panel())
    root.addStretch()


def install_quantize_page_sections(page_cls) -> None:
    page_cls._lbl = staticmethod(_lbl)
    page_cls._build_controls_panel = _build_controls_panel
    page_cls._build_result_panel = _build_result_panel
    page_cls._build_ui = _build_ui


__all__ = [
    "_build_controls_panel",
    "_build_result_panel",
    "_build_ui",
    "install_quantize_page_sections",
]
