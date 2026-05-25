#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MLOpsPage 的页面布局拆分。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTextEdit,
    QVBoxLayout,
)

from yolov8.gui.widgets.gui_defaults import get_gui_float_default, get_gui_int_default
from yolov8.gui.widgets.mlops_page_helpers import _DriftGauge
from yolov8.gui.widgets.yolo_support_panel import create_yolo_support_panel


def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(12, 12, 12, 12)
    root.setSpacing(10)

    root.addLayout(_build_header(self))

    splitter = QSplitter(Qt.Orientation.Horizontal)
    splitter.addWidget(_build_left_panel(self))
    splitter.addWidget(_build_right_panel(self))
    splitter.setStretchFactor(0, 1)
    splitter.setStretchFactor(1, 2)
    root.addWidget(splitter, 1)

    self._status_lbl = QLabel("等待启动...")
    self._status_lbl.setObjectName("MutedText")
    root.addWidget(self._status_lbl)


def _build_header(self) -> QHBoxLayout:
    row = QHBoxLayout()

    title = QLabel("自治 MLOps 看板")
    title.setObjectName("PageTitle")
    row.addWidget(title)
    row.addStretch()

    self._start_btn = QPushButton("启动调度器")
    self._start_btn.setObjectName("BtnPrimary")
    self._start_btn.setFixedWidth(130)
    self._start_btn.clicked.connect(self._on_start)
    row.addWidget(self._start_btn)

    self._stop_btn = QPushButton("停止")
    self._stop_btn.setObjectName("BtnDanger")
    self._stop_btn.setFixedWidth(84)
    self._stop_btn.clicked.connect(self._on_stop)
    row.addWidget(self._stop_btn)

    return row


def _build_left_panel(self) -> QFrame:
    frame = QFrame()
    frame.setObjectName("Card")

    layout = QVBoxLayout(frame)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(8)

    self._drift_gauge = _DriftGauge()
    layout.addWidget(self._drift_gauge, 2)

    self._stats_lbl = QLabel("漂移哨兵尚未启动")
    self._stats_lbl.setObjectName("MutedText")
    self._stats_lbl.setWordWrap(True)
    layout.addWidget(self._stats_lbl)

    reset_btn = QPushButton("重置基线")
    reset_btn.setObjectName("BtnSecondary")
    reset_btn.clicked.connect(self._on_reset_baseline)
    layout.addWidget(reset_btn)

    cfg_group = QGroupBox("策略配置")
    cfg_form = QFormLayout(cfg_group)
    cfg_form.setSpacing(6)

    self._threshold_spin = QDoubleSpinBox()
    self._threshold_spin.setRange(1, 50)
    self._threshold_spin.setValue(get_gui_float_default("mlops.drift_threshold_pct"))
    self._threshold_spin.setSuffix("%")
    cfg_form.addRow("漂移阈值", self._threshold_spin)

    self._idle_start_spin = QSpinBox()
    self._idle_start_spin.setRange(0, 23)
    self._idle_start_spin.setValue(get_gui_int_default("mlops.idle_start_hour"))
    self._idle_start_spin.setSuffix(" 时")
    cfg_form.addRow("空闲窗口开始", self._idle_start_spin)

    self._idle_end_spin = QSpinBox()
    self._idle_end_spin.setRange(0, 23)
    self._idle_end_spin.setValue(get_gui_int_default("mlops.idle_end_hour"))
    self._idle_end_spin.setSuffix(" 时")
    cfg_form.addRow("空闲窗口结束", self._idle_end_spin)

    self._max_auto_spin = QSpinBox()
    self._max_auto_spin.setRange(1, 20)
    self._max_auto_spin.setValue(get_gui_int_default("mlops.max_auto_train_count"))
    cfg_form.addRow("最大自动训练次数", self._max_auto_spin)

    data_row = QHBoxLayout()
    self._data_lbl = QLabel("未选择")
    self._data_lbl.setObjectName("MutedText")
    self._data_lbl.setWordWrap(True)
    data_row.addWidget(self._data_lbl, 1)

    pick_btn = QPushButton("浏览")
    pick_btn.setObjectName("BtnSecondary")
    pick_btn.setFixedWidth(76)
    pick_btn.clicked.connect(self._on_pick_data)
    data_row.addWidget(pick_btn)
    cfg_form.addRow("数据集 YAML", data_row)

    layout.addWidget(cfg_group)

    apply_btn = QPushButton("应用配置")
    apply_btn.setObjectName("BtnPrimary")
    apply_btn.clicked.connect(self._on_apply_config)
    layout.addWidget(apply_btn)

    return frame


def _build_right_panel(self) -> QFrame:
    frame = QFrame()
    frame.setObjectName("Card")

    layout = QVBoxLayout(frame)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(8)

    task_title = QLabel("任务队列")
    task_title.setObjectName("SectionTitle")
    layout.addWidget(task_title)

    self._task_table = QTableWidget(0, 6)
    self._task_table.setObjectName("DataTable")
    self._task_table.setHorizontalHeaderLabels(
        ["ID", "触发方式", "状态", "提交时间", "耗时", "结果"]
    )
    self._task_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    self._task_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    self._task_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    layout.addWidget(self._task_table, 2)

    manual_btn = QPushButton("提交手动训练任务")
    manual_btn.setObjectName("BtnSecondary")
    manual_btn.clicked.connect(self._on_manual_train)
    layout.addWidget(manual_btn)

    schedule_title = QLabel("训练任务排程中心")
    schedule_title.setObjectName("SectionTitle")
    layout.addWidget(schedule_title)
    schedule_btn_row = QHBoxLayout()
    self._schedule_train_btn = QPushButton("新增夜间训练")
    self._schedule_train_btn.setObjectName("BtnSecondary")
    self._schedule_train_btn.clicked.connect(self._on_schedule_night_train)
    schedule_btn_row.addWidget(self._schedule_train_btn)
    self._schedule_validate_btn = QPushButton("新增低峰验证")
    self._schedule_validate_btn.setObjectName("BtnSecondary")
    self._schedule_validate_btn.clicked.connect(self._on_schedule_lowpeak_validate)
    schedule_btn_row.addWidget(self._schedule_validate_btn)
    self._schedule_run_btn = QPushButton("执行到期计划")
    self._schedule_run_btn.setObjectName("BtnPrimary")
    self._schedule_run_btn.clicked.connect(self._run_due_schedules)
    schedule_btn_row.addWidget(self._schedule_run_btn)
    schedule_btn_row.addStretch()
    layout.addLayout(schedule_btn_row)
    self._schedule_table = QTableWidget(0, 5)
    self._schedule_table.setObjectName("DataTable")
    self._schedule_table.setHorizontalHeaderLabels(["计划名称", "类型", "下次执行", "最近执行", "状态"])
    self._schedule_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    self._schedule_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    self._schedule_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    self._schedule_table.setMaximumHeight(150)
    layout.addWidget(self._schedule_table)
    self._schedule_status_lbl = QLabel("尚未创建训练排程")
    self._schedule_status_lbl.setObjectName("MutedText")
    layout.addWidget(self._schedule_status_lbl)

    resource_title = QLabel("资源排队中心")
    resource_title.setObjectName("SectionTitleAccent")
    layout.addWidget(resource_title)

    self._resource_queue_table = QTableWidget(0, 7)
    self._resource_queue_table.setObjectName("DataTable")
    self._resource_queue_table.setHorizontalHeaderLabels(
        ["任务ID", "类型", "状态", "数据集", "模型", "尝试次数", "最近结果/问题"]
    )
    self._resource_queue_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    self._resource_queue_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    self._resource_queue_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    self._resource_queue_table.setMaximumHeight(130)
    layout.addWidget(self._resource_queue_table)
    layout.addWidget(
        create_yolo_support_panel(
            self,
            self._refresh_support_panel,
            title="YOLO 支持矩阵",
            button_text="刷新支持矩阵",
            summary_text="正在读取 MLOps 当前模型的家族与任务能力...",
        )
    )

    log_title = QLabel("决策日志")
    log_title.setObjectName("SectionTitle")
    layout.addWidget(log_title)

    self._log_area = QTextEdit()
    self._log_area.setObjectName("LogTextEdit")
    self._log_area.setReadOnly(True)
    self._log_area.setMaximumHeight(130)
    layout.addWidget(self._log_area)

    return frame


def install_mlops_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui


__all__ = ["_build_ui", "install_mlops_page_sections"]
