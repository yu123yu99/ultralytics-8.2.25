#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ExportPage 的页面布局。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from yolov8.gui.widgets.control_metrics import apply_action_button_metrics
from yolov8.gui.widgets.yolo_support_panel import create_yolo_support_panel

_EXPORT_FORMATS = ["onnx", "torchscript", "native_bundle", "openvino", "coreml", "tflite"]


def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(16, 16, 16, 16)
    root.setSpacing(12)

    title = QLabel("模型导出 / 部署")
    title.setObjectName("PageTitle")
    root.addWidget(title)

    select_frame = QFrame()
    select_frame.setObjectName("Card")
    select_layout = QVBoxLayout(select_frame)
    select_layout.setSpacing(8)

    model_row = QHBoxLayout()
    model_row.addWidget(QLabel("源模型 (.pt):"))
    self._model_lbl = QLabel("将使用 config.yaml 中的默认模型")
    self._model_lbl.setObjectName("MutedText")
    self._model_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
    )
    model_row.addWidget(self._model_lbl, 1)
    btn_browse = QPushButton("浏览")
    btn_browse.setObjectName("BtnSecondary")
    apply_action_button_metrics(btn_browse, fixed_width=78)
    btn_browse.clicked.connect(self._on_choose_model)
    model_row.addWidget(btn_browse)
    select_layout.addLayout(model_row)

    fmt_row = QHBoxLayout()
    fmt_row.addWidget(QLabel("导出格式:"))
    self._fmt_combo = QComboBox()
    self._fmt_combo.addItems(_EXPORT_FORMATS)
    self._fmt_combo.setFixedWidth(140)
    fmt_row.addWidget(self._fmt_combo)

    fmt_row.addWidget(QLabel("输入尺寸:"))
    self._imgsz_combo = QComboBox()
    self._imgsz_combo.addItems(["320", "416", "512", "640", "768", "1024", "1280"])
    self._imgsz_combo.setCurrentText("640")
    self._imgsz_combo.setFixedWidth(80)
    fmt_row.addWidget(self._imgsz_combo)

    self._half_cb = QCheckBox("FP16")
    self._half_cb.setObjectName("TabCheckBox")
    fmt_row.addWidget(self._half_cb)
    fmt_row.addStretch()
    select_layout.addLayout(fmt_row)
    root.addWidget(select_frame)

    self._progress = QProgressBar()
    self._progress.setRange(0, 100)
    self._progress.setValue(0)
    self._progress.setObjectName("ExportProgress")
    root.addWidget(self._progress)

    self._status_lbl = QLabel("就绪")
    self._status_lbl.setObjectName("MutedText")
    root.addWidget(self._status_lbl)

    self._btn_export = QPushButton("开始导出")
    self._btn_export.setObjectName("BtnPrimary")
    apply_action_button_metrics(self._btn_export, fixed_width=130)
    self._btn_export.clicked.connect(self._on_export)
    root.addWidget(self._btn_export, alignment=Qt.AlignmentFlag.AlignLeft)

    result_frame = QFrame()
    result_frame.setObjectName("Card")
    result_layout = QVBoxLayout(result_frame)
    result_layout.setSpacing(6)
    result_layout.setContentsMargins(16, 14, 16, 14)

    header = QLabel("导出结果")
    header.setObjectName("SubHeader")
    result_layout.addWidget(header)

    self._result_status_lbl = QLabel("Ready")
    self._result_status_lbl.setObjectName("MutedText")
    self._result_status_lbl.setWordWrap(True)
    result_layout.addWidget(self._result_status_lbl)

    self._result_path_lbl = QLabel("—")
    self._result_path_lbl.setObjectName("NormalText")
    self._result_path_lbl.setWordWrap(True)
    result_layout.addWidget(self._result_path_lbl)

    self._result_size_lbl = QLabel("文件大小: —")
    self._result_size_lbl.setObjectName("MutedText")
    result_layout.addWidget(self._result_size_lbl)

    self._btn_open = QPushButton("打开目录")
    self._btn_open.setObjectName("BtnSecondary")
    self._btn_open.setEnabled(False)
    apply_action_button_metrics(self._btn_open, fixed_width=140)
    self._btn_open.clicked.connect(self._on_open_dir)
    result_layout.addWidget(self._btn_open)

    root.addWidget(result_frame)
    root.addWidget(
        create_yolo_support_panel(
            self,
            self._refresh_support_panel,
            title="YOLO 支持矩阵",
            button_text="刷新支持矩阵",
            summary_text="正在读取导出页当前模型的家族与任务能力...",
        )
    )
    root.addStretch()

    self._exported_path = ""


def install_export_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui


__all__ = ["_build_ui", "install_export_page_sections"]
