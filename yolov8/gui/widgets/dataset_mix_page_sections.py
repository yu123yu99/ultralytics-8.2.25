#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DatasetMixPage 的页面布局。"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.dataset_mix_page_helpers import (
    _SourceRow,
)
from yolov8.gui.widgets.control_metrics import apply_action_button_metrics

def _build_ui(self) -> None:
    self.setObjectName("CentralWidget")
    root = QVBoxLayout(self)
    root.setContentsMargins(16, 16, 16, 16)
    root.setSpacing(12)

    header = QHBoxLayout()
    title = QLabel("数据集混合")
    title.setObjectName("PageTitle")
    header.addWidget(title)
    header.addStretch()

    btn_add = QPushButton("+ 添加数据集")
    btn_add.setObjectName("BtnSecondary")
    apply_action_button_metrics(btn_add, min_width=112)
    btn_add.clicked.connect(lambda: self._add_source_row())
    header.addWidget(btn_add)
    root.addLayout(header)

    desc = QLabel(
        "按数据源权重将多个 YOLO 数据集合成为一个统一训练集。"
    )
    desc.setObjectName("MutedText")
    desc.setWordWrap(True)
    root.addWidget(desc)

    src_box = QGroupBox("数据源列表")
    src_layout = QVBoxLayout(src_box)
    src_layout.setSpacing(6)

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
    scroll.setFixedHeight(220)

    self._source_container = QWidget()
    self._source_vlay = QVBoxLayout(self._source_container)
    self._source_vlay.setContentsMargins(0, 0, 0, 0)
    self._source_vlay.setSpacing(6)
    self._source_vlay.addStretch()
    scroll.setWidget(self._source_container)
    src_layout.addWidget(scroll)
    root.addWidget(src_box)

    cfg_box = QGroupBox("输出配置")
    form = QFormLayout(cfg_box)
    form.setSpacing(8)

    out_row = QHBoxLayout()
    self._out_lbl = QLabel("未选择输出目录")
    self._out_lbl.setObjectName("MutedText")
    self._out_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
    )
    out_row.addWidget(self._out_lbl, 1)
    btn_pick_out = QPushButton("浏览")
    apply_action_button_metrics(btn_pick_out, fixed_width=80)
    btn_pick_out.setObjectName("BtnSecondary")
    btn_pick_out.clicked.connect(self._on_pick_output)
    out_row.addWidget(btn_pick_out)
    form.addRow(QLabel("输出目录:"), out_row)

    self._train_spin = QSpinBox()
    self._train_spin.setRange(0, 1000000)
    self._train_spin.setValue(0)
    self._train_spin.setSuffix(" imgs")
    self._train_spin.setFixedWidth(110)
    self._train_spin.setToolTip("填 0 表示根据现有数据源自动计算。")
    form.addRow(QLabel("目标训练集数量 (0=自动):"), self._train_spin)

    self._val_spin = QSpinBox()
    self._val_spin.setRange(0, 200000)
    self._val_spin.setValue(0)
    self._val_spin.setSuffix(" imgs")
    self._val_spin.setFixedWidth(110)
    self._val_spin.setToolTip("填 0 表示根据现有数据源自动计算。")
    form.addRow(QLabel("目标验证集数量 (0=自动):"), self._val_spin)
    root.addWidget(cfg_box)

    prog_box = QGroupBox("混合进度")
    prog_layout = QVBoxLayout(prog_box)
    prog_layout.setSpacing(6)

    self._progress = QProgressBar()
    self._progress.setRange(0, 100)
    self._progress.setValue(0)
    self._progress.setTextVisible(True)
    self._progress.setFixedHeight(12)
    self._progress.setObjectName("ProgressWarn")
    prog_layout.addWidget(self._progress)

    self._progress_lbl = QLabel("等待开始...")
    self._progress_lbl.setObjectName("MutedText")
    prog_layout.addWidget(self._progress_lbl)
    root.addWidget(prog_box)

    action_row = QHBoxLayout()
    self._btn_mix = QPushButton("开始混合")
    self._btn_mix.setObjectName("BtnWarning")
    self._btn_mix.setFixedHeight(36)
    self._btn_mix.setMinimumWidth(140)
    self._btn_mix.clicked.connect(self._on_start_mix)
    action_row.addWidget(self._btn_mix)

    self._btn_use = QPushButton("使用混合数据集进行训练")
    self._btn_use.setObjectName("BtnPrimary")
    self._btn_use.setFixedHeight(36)
    self._btn_use.setEnabled(False)
    self._btn_use.clicked.connect(self._on_open_in_train)
    action_row.addWidget(self._btn_use)
    action_row.addStretch()
    root.addLayout(action_row)

    self._summary_lbl = QLabel("")
    self._summary_lbl.setObjectName("StatusSuccessLabel")
    self._summary_lbl.setWordWrap(True)
    root.addWidget(self._summary_lbl)
    root.addStretch()


def install_dataset_mix_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui


__all__ = ["_build_ui", "install_dataset_mix_page_sections", "_SourceRow"]
