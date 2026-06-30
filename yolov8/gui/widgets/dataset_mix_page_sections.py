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
    _btn_style,
    _group_style,
    _spin_style,
)
from yolov8.gui.widgets.control_metrics import apply_action_button_metrics

_CYAN = "#00E5FF"
_SUCCESS = "#10B981"
_WARN = "#F59E0B"
_INDIGO = "#6366F1"
_MUTED = "#6B7280"
_PRI = "#E2E8F0"


def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(16, 16, 16, 16)
    root.setSpacing(12)

    header = QHBoxLayout()
    title = QLabel("数据集混合")
    title.setStyleSheet(
        f"color: {_PRI}; font-size: 16px; font-weight: 700; letter-spacing: 0.5px;"
    )
    header.addWidget(title)
    header.addStretch()

    btn_add = QPushButton("+ 添加数据集")
    btn_add.setStyleSheet(_btn_style(_SUCCESS))
    apply_action_button_metrics(btn_add, min_width=112)
    btn_add.clicked.connect(lambda: self._add_source_row())
    header.addWidget(btn_add)
    root.addLayout(header)

    desc = QLabel(
        "按数据源权重将多个 YOLO 数据集合成为一个统一训练集。"
    )
    desc.setStyleSheet(f"color: {_MUTED}; font-size: 11px;")
    desc.setWordWrap(True)
    root.addWidget(desc)

    src_box = QGroupBox("数据源列表")
    src_box.setStyleSheet(_group_style(_CYAN))
    src_layout = QVBoxLayout(src_box)
    src_layout.setSpacing(6)

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
    scroll.setFixedHeight(220)

    self._source_container = QWidget()
    self._source_container.setStyleSheet("background: transparent;")
    self._source_vlay = QVBoxLayout(self._source_container)
    self._source_vlay.setContentsMargins(0, 0, 0, 0)
    self._source_vlay.setSpacing(6)
    self._source_vlay.addStretch()
    scroll.setWidget(self._source_container)
    src_layout.addWidget(scroll)
    root.addWidget(src_box)

    cfg_box = QGroupBox("输出配置")
    cfg_box.setStyleSheet(_group_style(_INDIGO))
    form = QFormLayout(cfg_box)
    form.setSpacing(8)

    out_row = QHBoxLayout()
    self._out_lbl = QLabel("未选择输出目录")
    self._out_lbl.setStyleSheet(f"color: {_MUTED}; font-size: 11px;")
    self._out_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
    )
    out_row.addWidget(self._out_lbl, 1)
    btn_pick_out = QPushButton("浏览")
    apply_action_button_metrics(btn_pick_out, fixed_width=80)
    btn_pick_out.setStyleSheet(_btn_style(_INDIGO))
    btn_pick_out.clicked.connect(self._on_pick_output)
    out_row.addWidget(btn_pick_out)
    form.addRow(QLabel("输出目录:"), out_row)

    self._train_spin = QSpinBox()
    self._train_spin.setRange(0, 1000000)
    self._train_spin.setValue(0)
    self._train_spin.setSuffix(" imgs")
    self._train_spin.setFixedWidth(110)
    self._train_spin.setToolTip("填 0 表示根据现有数据源自动计算。")
    self._train_spin.setStyleSheet(_spin_style())
    form.addRow(QLabel("目标训练集数量 (0=自动):"), self._train_spin)

    self._val_spin = QSpinBox()
    self._val_spin.setRange(0, 200000)
    self._val_spin.setValue(0)
    self._val_spin.setSuffix(" imgs")
    self._val_spin.setFixedWidth(110)
    self._val_spin.setToolTip("填 0 表示根据现有数据源自动计算。")
    self._val_spin.setStyleSheet(_spin_style())
    form.addRow(QLabel("目标验证集数量 (0=自动):"), self._val_spin)
    root.addWidget(cfg_box)

    prog_box = QGroupBox("混合进度")
    prog_box.setStyleSheet(_group_style(_WARN))
    prog_layout = QVBoxLayout(prog_box)
    prog_layout.setSpacing(6)

    self._progress = QProgressBar()
    self._progress.setRange(0, 100)
    self._progress.setValue(0)
    self._progress.setTextVisible(True)
    self._progress.setFixedHeight(12)
    self._progress.setStyleSheet(
        f"""
        QProgressBar {{ background: #131B2E; border-radius: 5px; border: none; }}
        QProgressBar::chunk {{ background: {_WARN}; border-radius: 5px; }}
    """
    )
    prog_layout.addWidget(self._progress)

    self._progress_lbl = QLabel("等待开始...")
    self._progress_lbl.setStyleSheet(f"color: {_MUTED}; font-size: 11px;")
    prog_layout.addWidget(self._progress_lbl)
    root.addWidget(prog_box)

    action_row = QHBoxLayout()
    self._btn_mix = QPushButton("开始混合")
    self._btn_mix.setStyleSheet(_btn_style(_WARN))
    self._btn_mix.setFixedHeight(36)
    self._btn_mix.setMinimumWidth(140)
    self._btn_mix.clicked.connect(self._on_start_mix)
    action_row.addWidget(self._btn_mix)

    self._btn_use = QPushButton("使用混合数据集进行训练")
    self._btn_use.setStyleSheet(_btn_style(_SUCCESS))
    self._btn_use.setFixedHeight(36)
    self._btn_use.setEnabled(False)
    self._btn_use.clicked.connect(self._on_open_in_train)
    action_row.addWidget(self._btn_use)
    action_row.addStretch()
    root.addLayout(action_row)

    self._summary_lbl = QLabel("")
    self._summary_lbl.setStyleSheet(
        f"color: {_SUCCESS}; font-size: 12px; font-weight: 600;"
    )
    self._summary_lbl.setWordWrap(True)
    root.addWidget(self._summary_lbl)
    root.addStretch()


def install_dataset_mix_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui


__all__ = ["_build_ui", "install_dataset_mix_page_sections", "_SourceRow"]
