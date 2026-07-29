#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenVocabPage 的页面布局拆分。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QProgressBar,
    QSizePolicy,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.gui_defaults import get_gui_float_default
from yolov8.gui.widgets.ui_components import action_button


def _build_ui(self) -> None:
    self.setObjectName("AIWorkspacePage")
    root = QVBoxLayout(self)
    root.setContentsMargins(16, 16, 16, 16)
    root.setSpacing(12)

    root.addWidget(self._make_header())

    splitter = QSplitter(Qt.Orientation.Horizontal)
    splitter.setObjectName("AISplitter")
    splitter.setHandleWidth(4)
    splitter.addWidget(self._make_control_panel())
    splitter.addWidget(self._make_canvas_area())
    splitter.setSizes([320, 860])
    root.addWidget(splitter, 1)

    self._status = QLabel("正在初始化检测器...")
    self._status.setObjectName("AIStatusLabel")
    root.addWidget(self._status)


def _make_header(self) -> QWidget:
    widget = QWidget()
    widget.setObjectName("AIPageHeader")

    layout = QHBoxLayout(widget)
    layout.setContentsMargins(16, 12, 16, 12)
    layout.setSpacing(12)

    icon = QLabel("OV")
    icon.setObjectName("AIHeaderIcon")
    icon.setFixedSize(36, 36)
    icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
    layout.addWidget(icon)

    title_col = QVBoxLayout()
    title_col.setSpacing(2)

    title = QLabel("开放词汇检测")
    title.setObjectName("AIPageTitle")
    title_col.addWidget(title)

    subtitle = QLabel(
        "输入自由文本提示词，自动选择可用运行模式执行零样本检测。"
    )
    subtitle.setObjectName("AIPageSubtitle")
    title_col.addWidget(subtitle)
    layout.addLayout(title_col, 1)

    self._mode_badge = QLabel("模式: 加载中")
    self._mode_badge.setObjectName("StatusWarningLabel")
    layout.addWidget(self._mode_badge)
    return widget


def _make_control_panel(self) -> QFrame:
    panel = QFrame()
    panel.setObjectName("AIControlPanel")

    layout = QVBoxLayout(panel)
    layout.setContentsMargins(14, 14, 14, 14)
    layout.setSpacing(12)

    layout.addWidget(self._section("目标提示词（逗号分隔）"))

    self._vocab_edit = QTextEdit()
    self._vocab_edit.setPlaceholderText(
        "灭火器, 叉车, 戴安全帽的工人, 未戴口罩的人"
    )
    self._vocab_edit.setMaximumHeight(120)
    self._vocab_edit.setObjectName("AITextEdit")
    layout.addWidget(self._vocab_edit)

    layout.addWidget(self._section("置信度阈值"))
    self._conf_spin = QDoubleSpinBox()
    self._conf_spin.setRange(0.01, 0.99)
    self._conf_spin.setSingleStep(get_gui_float_default("open_vocab.conf_step"))
    self._conf_spin.setValue(get_gui_float_default("open_vocab.conf"))
    layout.addWidget(self._conf_spin)

    layout.addWidget(self._sep())

    layout.addWidget(self._section("图片输入"))
    self._img_lbl = QLabel("未选择图片")
    self._img_lbl.setObjectName("AISecondaryText")
    self._img_lbl.setWordWrap(True)
    layout.addWidget(self._img_lbl)

    pick_btn = self._btn("选择图片", "secondary")
    pick_btn.clicked.connect(self._on_pick_image)
    layout.addWidget(pick_btn)

    self._detect_btn = self._btn("开始检测", "primary")
    self._detect_btn.setEnabled(False)
    self._detect_btn.clicked.connect(self._on_detect)
    layout.addWidget(self._detect_btn)

    self._progress = QProgressBar()
    self._progress.setObjectName("AIProgress")
    self._progress.setProperty("tone", "primary")
    self._progress.setRange(0, 0)
    self._progress.setVisible(False)
    self._progress.setFixedHeight(4)
    layout.addWidget(self._progress)

    layout.addWidget(self._sep())

    layout.addWidget(self._section("检测结果"))
    self._result_log = QTextEdit()
    self._result_log.setReadOnly(True)
    self._result_log.setObjectName("AITextEdit")
    layout.addWidget(self._result_log, 1)

    layout.addStretch()
    return panel


def _make_canvas_area(self) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)

    title_row = QHBoxLayout()
    self._canvas_title = QLabel("结果预览")
    self._canvas_title.setObjectName("AISectionTitle")
    title_row.addWidget(self._canvas_title)
    title_row.addStretch()

    self._box_count_lbl = QLabel("")
    self._box_count_lbl.setObjectName("SectionTitle")
    title_row.addWidget(self._box_count_lbl)
    layout.addLayout(title_row)

    self._canvas = QLabel()
    self._canvas.setObjectName("AICanvas")
    self._canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
    self._canvas.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
    )
    self._canvas.setText("请选择图片，检测预览会显示在这里。")
    layout.addWidget(self._canvas, 1)
    return widget


def _section(self, text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("AISectionTitle")
    return label


def _sep(self) -> QFrame:
    frame = QFrame()
    frame.setObjectName("AISeparator")
    frame.setFixedHeight(1)
    return frame


def _btn(self, text: str, role: str) -> QPushButton:
    return action_button(text, role=role)


def install_open_vocab_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui
    page_cls._make_header = _make_header
    page_cls._make_control_panel = _make_control_panel
    page_cls._make_canvas_area = _make_canvas_area
    page_cls._section = _section
    page_cls._sep = _sep
    page_cls._btn = _btn


__all__ = ["_build_ui", "install_open_vocab_page_sections"]
