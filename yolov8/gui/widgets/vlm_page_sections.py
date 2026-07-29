#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VLMPage 的页面布局拆分。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
)

from yolov8.gui.widgets.control_metrics import apply_action_button_metrics
from yolov8.gui.widgets.vlm_page_helpers import _BACKENDS, _PROMPT_PRESETS


def _build_ui(self) -> None:
    self.setObjectName("VLMPage")
    root = QVBoxLayout(self)
    root.setContentsMargins(14, 14, 14, 14)
    root.setSpacing(10)

    title = QLabel("VLM 多模态分析")
    title.setObjectName("PageTitle")
    root.addWidget(title)

    splitter = QSplitter(Qt.Orientation.Horizontal)
    splitter.addWidget(_build_left_panel(self))
    splitter.addWidget(_build_right_panel(self))
    splitter.setStretchFactor(0, 0)
    splitter.setStretchFactor(1, 1)
    root.addWidget(splitter, 1)

    self._status_lbl = QLabel("就绪")
    self._status_lbl.setObjectName("SecondaryText")
    root.addWidget(self._status_lbl)


def _build_left_panel(self) -> QFrame:
    frame = QFrame()
    frame.setObjectName("Card")
    frame.setMinimumWidth(260)
    frame.setMaximumWidth(340)
    frame.setSizePolicy(
        QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding
    )

    layout = QVBoxLayout(frame)
    layout.setSpacing(10)
    layout.setContentsMargins(12, 12, 12, 12)

    layout.addWidget(_mklbl("后端"))
    self._backend_combo = QComboBox()
    self._backend_combo.addItems(_BACKENDS)
    layout.addWidget(self._backend_combo)

    layout.addWidget(_mklbl("API key（可选）"))
    self._api_key_edit = QLineEdit()
    self._api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
    self._api_key_edit.setPlaceholderText("sk-... 或 AIzaSy...")
    layout.addWidget(self._api_key_edit)

    layout.addWidget(_mklbl("分析图片"))
    row_img = QHBoxLayout()
    self._img_lbl = QLabel("未选择图片")
    self._img_lbl.setObjectName("SecondaryText")
    self._img_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
    )
    row_img.addWidget(self._img_lbl, 1)
    btn_img = QPushButton("浏览")
    btn_img.setObjectName("BtnSecondary")
    apply_action_button_metrics(btn_img, fixed_width=78)
    btn_img.clicked.connect(self._on_choose_image)
    row_img.addWidget(btn_img)
    layout.addLayout(row_img)

    layout.addWidget(_mklbl("提示词"))
    self._prompt_edit = QTextEdit()
    self._prompt_edit.setPlaceholderText(
        "描述场景、总结目标，或提出安全复核问题。"
    )
    self._prompt_edit.setMaximumHeight(120)
    self._prompt_edit.setObjectName("VLMTextEdit")
    layout.addWidget(self._prompt_edit)

    prompts_row = QHBoxLayout()
    for label, prompt in _PROMPT_PRESETS:
        btn = QPushButton(label)
        btn.setObjectName("BtnSecondary")
        apply_action_button_metrics(btn)
        btn.clicked.connect(lambda _, p=prompt: self._prompt_edit.setPlainText(p))
        prompts_row.addWidget(btn)
    layout.addLayout(prompts_row)

    temporal_box = QGroupBox("时序上下文")
    temporal_box.setObjectName("VLMTemporalGroup")
    temporal_layout = QVBoxLayout(temporal_box)
    temporal_layout.setSpacing(6)

    window_row = QHBoxLayout()
    window_row.addWidget(_mklbl("窗口（秒）"))
    self._window_spin = QSpinBox()
    self._window_spin.setRange(5, 60)
    self._window_spin.setValue(15)
    self._window_spin.setFixedWidth(60)
    window_row.addWidget(self._window_spin)
    temporal_layout.addLayout(window_row)

    frame_status_row = QHBoxLayout()
    self._frame_count_lbl = QLabel("已缓存: 0 帧")
    self._frame_count_lbl.setObjectName("SecondaryText")
    frame_status_row.addWidget(self._frame_count_lbl)
    frame_status_row.addStretch()
    btn_clear_ctx = QPushButton("清空")
    btn_clear_ctx.setObjectName("BtnSecondary")
    apply_action_button_metrics(btn_clear_ctx, fixed_width=60)
    btn_clear_ctx.clicked.connect(self._on_clear_context)
    frame_status_row.addWidget(btn_clear_ctx)
    temporal_layout.addLayout(frame_status_row)

    self._btn_temporal = QPushButton("分析时序上下文")
    self._btn_temporal.setObjectName("BtnSecondary")
    apply_action_button_metrics(self._btn_temporal)
    self._btn_temporal.clicked.connect(self._on_temporal_analyze)
    temporal_layout.addWidget(self._btn_temporal)

    layout.addWidget(temporal_box)

    btn_row = QHBoxLayout()
    self._btn_analyze_frame = QPushButton("分析当前帧")
    self._btn_analyze_frame.setObjectName("BtnSecondary")
    self._btn_analyze_frame.setEnabled(False)
    self._btn_analyze_frame.setToolTip("使用最新实时推理帧作为 VLM 输入")
    self._btn_analyze_frame.clicked.connect(self._on_analyze_frame_clicked)
    apply_action_button_metrics(self._btn_analyze_frame)
    btn_row.addWidget(self._btn_analyze_frame)

    self._btn_send = QPushButton("发送")
    self._btn_send.setObjectName("BtnPrimary")
    self._btn_send.clicked.connect(self._on_send)
    apply_action_button_metrics(self._btn_send)
    btn_row.addWidget(self._btn_send)
    layout.addLayout(btn_row)

    layout.addStretch()
    return frame


def _build_right_panel(self) -> QFrame:
    frame = QFrame()
    frame.setObjectName("Card")

    layout = QVBoxLayout(frame)
    layout.setContentsMargins(12, 12, 12, 12)

    lbl = QLabel("分析结果")
    lbl.setObjectName("CardTitle")
    layout.addWidget(lbl)

    self._result_edit = QTextEdit()
    self._result_edit.setReadOnly(True)
    self._result_edit.setObjectName("VLMResultEdit")
    layout.addWidget(self._result_edit, 1)

    btn_clear = QPushButton("清空")
    btn_clear.setObjectName("BtnSecondary")
    apply_action_button_metrics(btn_clear, fixed_width=60)
    btn_clear.clicked.connect(self._result_edit.clear)
    layout.addWidget(btn_clear, alignment=Qt.AlignmentFlag.AlignRight)

    return frame


def _mklbl(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("SecondaryText")
    return label


def install_vlm_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui
    page_cls._mklbl = staticmethod(_mklbl)


__all__ = ["_build_ui", "install_vlm_page_sections"]
