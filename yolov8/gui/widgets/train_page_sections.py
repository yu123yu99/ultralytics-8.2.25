#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""训练页面界面装配。"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from yolov8.gui.widgets.chart_card import ChartCard
from yolov8.gui.widgets.control_metrics import apply_action_button_metrics
from yolov8.gui.widgets.log_card import LogCard
from yolov8.gui.widgets.yolo_support_panel import create_yolo_support_panel
from yolov8.gui.widgets.train_page_helpers import (
    _AugParamPanel,
    _CollapsibleSection,
)


PARAM_ROWS = (
    ("training.epochs", "训练轮数"),
    ("training.batch_size", "批大小"),
    ("training.imgsz", "训练尺寸"),
    ("training.learning_rate", "学习率"),
    ("training.optimizer", "优化器"),
    ("training.cache", "训练缓存"),
    ("training.device", "训练设备"),
    ("training.workers", "数据加载线程"),
)


def _key_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("ParamKey")
    return label


def _value_label(text: str, tooltip: str = "") -> QLabel:
    label = QLabel(text)
    label.setObjectName("ParamValue")
    label.setMinimumWidth(90)
    label.setMaximumWidth(240)
    label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
    if tooltip:
        label.setToolTip(tooltip)
    return label


def _build_dataset_row(self) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(6)

    current_name = Path(self._data_yaml_path).name if self._data_yaml_path else "未选择"
    self._dataset_lbl = _value_label(current_name, self._data_yaml_path)
    row.addWidget(self._dataset_lbl, 1)

    button = QPushButton("选择 YAML...")
    button.setObjectName("BtnSecondary")
    apply_action_button_metrics(button, fixed_width=128)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    button.setToolTip("选择包含 train/val/nc 字段的 YOLO data.yaml 文件。")
    button.clicked.connect(self._on_select_dataset)
    row.addWidget(button)
    return row


def _build_model_row(self) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(6)

    current_name = Path(self._model_pt_path).name if self._model_pt_path else "未选择"
    self._model_lbl = _value_label(current_name, self._model_pt_path)
    row.addWidget(self._model_lbl, 1)

    button = QPushButton("选择权重...")
    button.setObjectName("BtnSecondary")
    apply_action_button_metrics(button, fixed_width=118)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    button.setToolTip("选择预训练权重或历史检查点，例如 last.pt。")
    button.clicked.connect(self._on_select_model)
    row.addWidget(button)
    return row


def _build_param_group(self) -> QGroupBox:
    group = QGroupBox("config.yaml 超参数")
    group.setObjectName("TrainGroupBox")
    form = QFormLayout(group)
    form.setSpacing(7)
    self._param_labels: dict[str, QLabel] = {}

    form.addRow(_key_label("数据集:"), _build_dataset_row(self))
    form.addRow(_key_label("初始模型:"), _build_model_row(self))

    self._resume_cb = QCheckBox("从断点继续训练")
    self._resume_cb.setToolTip("如果所选检查点用于恢复中断的训练，请启用此项。")
    self._resume_cb.setChecked(self._config.get("progress.resume", False))
    form.addRow(QLabel(""), self._resume_cb)

    for key, label in PARAM_ROWS:
        value = QLabel(str(self._config.get(key, "-")))
        value.setObjectName("ParamValue")
        form.addRow(_key_label(f"{label}:"), value)
        self._param_labels[key] = value

    self._update_param_display()
    return group


def _build_control_group(self) -> QGroupBox:
    group = QGroupBox("训练控制")
    group.setObjectName("TrainGroupBox")
    layout = QVBoxLayout(group)
    layout.setSpacing(12)

    self._progress_bar = QProgressBar()
    self._progress_bar.setObjectName("ProgressCyan")
    self._progress_bar.setRange(0, 100)
    self._progress_bar.setValue(0)
    self._progress_bar.setFixedHeight(8)
    self._progress_bar.setTextVisible(False)
    layout.addWidget(self._progress_bar)

    self._progress_label = QLabel("0 / 0 轮 (0%)")
    self._progress_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    self._progress_label.setObjectName("MetricLabel")
    layout.addWidget(self._progress_label)

    detail_row_1 = QHBoxLayout()
    detail_row_1.setSpacing(10)
    self._stage_detail_lbl = QLabel("阶段: 待启动")
    self._stage_detail_lbl.setObjectName("MetricLabel")
    self._epoch_detail_lbl = QLabel("轮次: --")
    self._epoch_detail_lbl.setObjectName("MetricLabel")
    detail_row_1.addWidget(self._stage_detail_lbl, 1)
    detail_row_1.addWidget(self._epoch_detail_lbl, 1)
    layout.addLayout(detail_row_1)

    detail_row_2 = QHBoxLayout()
    detail_row_2.setSpacing(10)
    self._batch_detail_lbl = QLabel("Batch: --")
    self._batch_detail_lbl.setObjectName("MetricLabel")
    self._loss_detail_lbl = QLabel("Loss: --")
    self._loss_detail_lbl.setObjectName("MetricLabel")
    self._lr_detail_lbl = QLabel("LR: --")
    self._lr_detail_lbl.setObjectName("MetricLabel")
    detail_row_2.addWidget(self._batch_detail_lbl, 1)
    detail_row_2.addWidget(self._loss_detail_lbl, 1)
    detail_row_2.addWidget(self._lr_detail_lbl, 1)
    layout.addLayout(detail_row_2)

    detail_row_3 = QHBoxLayout()
    detail_row_3.setSpacing(10)
    self._runtime_workers_detail_lbl = QLabel("Workers: --")
    self._runtime_workers_detail_lbl.setObjectName("MetricLabel")
    self._runtime_cache_detail_lbl = QLabel("Cache: --")
    self._runtime_cache_detail_lbl.setObjectName("MetricLabel")
    detail_row_3.addWidget(self._runtime_workers_detail_lbl, 1)
    detail_row_3.addWidget(self._runtime_cache_detail_lbl, 1)
    detail_row_3.addStretch()
    layout.addLayout(detail_row_3)

    detail_row_4 = QHBoxLayout()
    detail_row_4.setSpacing(10)
    self._elapsed_detail_lbl = QLabel("已耗时: --")
    self._elapsed_detail_lbl.setObjectName("MetricLabel")
    self._eta_detail_lbl = QLabel("ETA: --")
    self._eta_detail_lbl.setObjectName("MetricLabel")
    self._speed_detail_lbl = QLabel("速度: --")
    self._speed_detail_lbl.setObjectName("MetricLabel")
    detail_row_4.addWidget(self._elapsed_detail_lbl, 1)
    detail_row_4.addWidget(self._eta_detail_lbl, 1)
    detail_row_4.addWidget(self._speed_detail_lbl, 1)
    layout.addLayout(detail_row_4)
    layout.addStretch()

    self._status_lbl = QLabel("状态: 空闲")
    self._status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    self._status_lbl.setObjectName("StatusIdle")
    layout.addWidget(self._status_lbl)
    layout.addStretch()

    self._btn_start = QPushButton("开始训练")
    self._btn_start.setObjectName("BtnPrimary")
    apply_action_button_metrics(self._btn_start)
    self._btn_start.setCursor(Qt.CursorShape.PointingHandCursor)
    self._btn_start.clicked.connect(self._on_start_or_stop)
    layout.addWidget(self._btn_start)
    return group


def _build_top_row(self) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(12)
    row.addWidget(self._build_param_group(), 3)
    row.addWidget(self._build_control_group(), 2)
    return row


def _build_augmentation_section(self) -> _CollapsibleSection:
    self._aug_section = _CollapsibleSection("在线数据增强参数")
    self._aug_panel = _AugParamPanel(self._config)
    self._aug_section.add_widget(self._aug_panel)
    return self._aug_section


def _build_support_section(self):
    return create_yolo_support_panel(
        self,
        self._refresh_support_panel,
        title="YOLO 支持矩阵",
        button_text="刷新支持矩阵",
        summary_text="正在读取训练页当前模型的家族与任务能力...",
    )


def _build_bottom_row(self) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(12)
    self._chart = ChartCard("训练损失曲线")
    self._log = LogCard("训练日志")
    row.addWidget(self._chart, 3)
    row.addWidget(self._log, 2)
    return row


def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(16, 16, 16, 16)
    root.setSpacing(12)

    header = QLabel("训练管理")
    header.setObjectName("PageTitle")
    root.addWidget(header)
    root.addLayout(self._build_top_row())
    root.addWidget(self._build_augmentation_section())
    root.addWidget(self._build_support_section())
    root.addLayout(self._build_bottom_row(), 1)


def install_train_page_sections(page_cls) -> None:
    page_cls._build_dataset_row = _build_dataset_row
    page_cls._build_model_row = _build_model_row
    page_cls._build_param_group = _build_param_group
    page_cls._build_control_group = _build_control_group
    page_cls._build_top_row = _build_top_row
    page_cls._build_augmentation_section = _build_augmentation_section
    page_cls._build_support_section = _build_support_section
    page_cls._build_bottom_row = _build_bottom_row
    page_cls._build_ui = _build_ui


__all__ = [
    "_build_augmentation_section",
    "_build_bottom_row",
    "_build_control_group",
    "_build_dataset_row",
    "_build_model_row",
    "_build_param_group",
    "_build_support_section",
    "_build_top_row",
    "_build_ui",
    "install_train_page_sections",
]
