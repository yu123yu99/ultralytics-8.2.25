#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UI construction for the multi-site batch tasks page."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.multi_site_batch_tasks_page_common import page_attr as _page_attr
from yolov8.gui.widgets.responsive_layout import ResponsiveFlowLayout


def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(14, 14, 14, 14)
    root.setSpacing(10)

    title_box = QVBoxLayout()
    title = QLabel("多站点批量任务中心")
    title.setObjectName("PageTitle")
    title_box.addWidget(title)
    subtitle = QLabel("支持按站点组批量执行同步、巡检、备份、验证，并提供定时排程、失败自动重试和批次队列。")
    subtitle.setObjectName("MutedText")
    subtitle.setWordWrap(True)
    title_box.addWidget(subtitle)
    root.addLayout(title_box)
    header = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)

    self._group_combo = QComboBox()
    self._group_combo.currentIndexChanged.connect(self._apply_group_filter)
    header.addWidget(self._group_combo)

    self._task_type_combo = QComboBox()
    self._task_type_combo.addItem("批量同步", "sync")
    self._task_type_combo.addItem("批量巡检", "inspection")
    self._task_type_combo.addItem("批量备份", "backup")
    self._task_type_combo.addItem("批量验证", "validate")
    self._task_type_combo.currentIndexChanged.connect(self._update_option_state)
    header.addWidget(self._task_type_combo)

    self._refresh_btn = QPushButton("刷新中心")
    self._refresh_btn.setObjectName("BtnSecondary")
    self._refresh_btn.clicked.connect(self._refresh_page)
    header.addWidget(self._refresh_btn)

    self._execute_btn = QPushButton("执行批量任务")
    self._execute_btn.setObjectName("BtnPrimary")
    self._execute_btn.clicked.connect(self._execute_task)
    header.addWidget(self._execute_btn)

    self._save_schedule_btn = QPushButton("保存排程")
    self._save_schedule_btn.setObjectName("BtnSecondary")
    self._save_schedule_btn.clicked.connect(self._save_schedule)
    header.addWidget(self._save_schedule_btn)

    self._delete_schedule_btn = QPushButton("删除排程")
    self._delete_schedule_btn.setObjectName("BtnSecondary")
    self._delete_schedule_btn.clicked.connect(self._delete_schedule)
    header.addWidget(self._delete_schedule_btn)

    self._pause_queue_btn = QPushButton("暂停队列")
    self._pause_queue_btn.setObjectName("BtnSecondary")
    self._pause_queue_btn.clicked.connect(self._pause_queue_item)
    header.addWidget(self._pause_queue_btn)

    self._resume_queue_btn = QPushButton("恢复队列")
    self._resume_queue_btn.setObjectName("BtnSecondary")
    self._resume_queue_btn.clicked.connect(self._resume_queue_item)
    header.addWidget(self._resume_queue_btn)

    self._run_cycle_btn = QPushButton("执行排程周期")
    self._run_cycle_btn.setObjectName("BtnSecondary")
    self._run_cycle_btn.clicked.connect(lambda: self._run_scheduler_cycle(silent=False))
    header.addWidget(self._run_cycle_btn)

    self._open_btn = QPushButton("打开最近报告")
    self._open_btn.setObjectName("BtnSecondary")
    self._open_btn.clicked.connect(self._open_last_report)
    header.addWidget(self._open_btn)
    root.addLayout(header)

    option_card = QFrame()
    option_card.setObjectName("Card")
    option_layout = QGridLayout(option_card)
    option_layout.setContentsMargins(12, 12, 12, 12)
    option_layout.setHorizontalSpacing(10)
    option_layout.setVerticalSpacing(8)

    option_layout.addWidget(QLabel("巡检模板"), 0, 0)
    self._inspection_combo = QComboBox()
    self._inspection_combo.addItem("交付前检查", "delivery")
    self._inspection_combo.addItem("换模型前检查", "model_switch")
    self._inspection_combo.addItem("启用摄像头前检查", "camera_enable")
    self._inspection_combo.addItem("恢复备份前检查", "backup_restore")
    option_layout.addWidget(self._inspection_combo, 0, 1)

    option_layout.addWidget(QLabel("验证图像尺寸"), 0, 2)
    self._imgsz_spin = QSpinBox()
    self._imgsz_spin.setRange(320, 2048)
    self._imgsz_spin.setSingleStep(32)
    self._imgsz_spin.setValue(640)
    option_layout.addWidget(self._imgsz_spin, 0, 3)

    self._include_weights_cb = QCheckBox("备份时包含模型权重")
    self._include_weights_cb.setChecked(True)
    option_layout.addWidget(self._include_weights_cb, 0, 4)

    option_layout.addWidget(QLabel("任务备注"), 1, 0)
    self._note_edit = QLineEdit()
    self._note_edit.setPlaceholderText("例如：夜间批量验证 / 交付前批量备份")
    option_layout.addWidget(self._note_edit, 1, 1, 1, 4)

    option_layout.addWidget(QLabel("排程时间"), 2, 0)
    schedule_row = QHBoxLayout()
    schedule_row.setContentsMargins(0, 0, 0, 0)
    schedule_row.setSpacing(6)
    self._hour_spin = QSpinBox()
    self._hour_spin.setRange(0, 23)
    self._hour_spin.setValue(2)
    schedule_row.addWidget(self._hour_spin)
    schedule_row.addWidget(QLabel("时"))
    self._minute_spin = QSpinBox()
    self._minute_spin.setRange(0, 59)
    self._minute_spin.setValue(0)
    schedule_row.addWidget(self._minute_spin)
    schedule_row.addWidget(QLabel("分"))
    option_layout.addLayout(schedule_row, 2, 1)

    option_layout.addWidget(QLabel("重试次数"), 2, 2)
    self._retry_limit_spin = QSpinBox()
    self._retry_limit_spin.setRange(0, 10)
    self._retry_limit_spin.setValue(1)
    option_layout.addWidget(self._retry_limit_spin, 2, 3)

    option_layout.addWidget(QLabel("重试间隔(分钟)"), 2, 4)
    self._retry_interval_spin = QSpinBox()
    self._retry_interval_spin.setRange(1, 1440)
    self._retry_interval_spin.setValue(30)
    option_layout.addWidget(self._retry_interval_spin, 2, 5)

    option_layout.addWidget(QLabel("队列优先级"), 3, 0)
    self._priority_spin = QSpinBox()
    self._priority_spin.setRange(1, 10)
    self._priority_spin.setValue(5)
    option_layout.addWidget(self._priority_spin, 3, 1)

    option_layout.addWidget(QLabel("并发上限"), 3, 2)
    self._concurrency_limit_spin = QSpinBox()
    self._concurrency_limit_spin.setRange(1, 8)
    self._concurrency_limit_spin.setValue(1)
    option_layout.addWidget(self._concurrency_limit_spin, 3, 3)

    option_layout.addWidget(QLabel("并发分组键"), 3, 4)
    self._concurrency_key_edit = QLineEdit()
    self._concurrency_key_edit.setPlaceholderText("留空则按任务类型限流")
    option_layout.addWidget(self._concurrency_key_edit, 3, 5)

    self._resource_guard_cb = QCheckBox("执行前资源检查")
    self._resource_guard_cb.setChecked(True)
    option_layout.addWidget(self._resource_guard_cb, 4, 0, 1, 2)
    root.addWidget(option_card)

    tabs = QTabWidget()
    root.addWidget(tabs, 1)

    exec_tab = QWidget()
    exec_layout = QVBoxLayout(exec_tab)
    exec_layout.setContentsMargins(0, 0, 0, 0)
    exec_layout.setSpacing(10)

    self._site_table = QTableWidget(0, 6)
    self._site_table.setObjectName("DataTable")
    self._site_table.setHorizontalHeaderLabels(["站点", "分组", "状态", "健康", "风险分", "待处理工单"])
    self._site_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    self._site_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    self._site_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    self._site_table.verticalHeader().setVisible(False)
    self._site_table.setAlternatingRowColors(True)
    self._site_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    self._site_table.itemSelectionChanged.connect(self._refresh_detail_text)
    exec_layout.addWidget(self._site_table, 1)

    self._task_table = QTableWidget(0, 8)
    self._task_table.setObjectName("DataTable")
    self._task_table.setHorizontalHeaderLabels(["时间", "任务类型", "分组", "站点数", "成功/失败", "耗时(秒)", "来源", "说明"])
    self._task_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    self._task_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    self._task_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    self._task_table.verticalHeader().setVisible(False)
    self._task_table.setAlternatingRowColors(True)
    self._task_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    self._task_table.itemSelectionChanged.connect(self._refresh_detail_text)
    exec_layout.addWidget(self._task_table, 1)

    self._detail_text = QTextEdit()
    self._detail_text.setObjectName("CodeDisplay")
    self._detail_text.setReadOnly(True)
    exec_layout.addWidget(self._detail_text, 1)
    tabs.addTab(exec_tab, "即时执行")

    scheduler_tab = QWidget()
    scheduler_layout = QVBoxLayout(scheduler_tab)
    scheduler_layout.setContentsMargins(0, 0, 0, 0)
    scheduler_layout.setSpacing(10)

    self._schedule_table = QTableWidget(0, 10)
    self._schedule_table.setObjectName("DataTable")
    self._schedule_table.setHorizontalHeaderLabels(["状态", "优先级", "任务类型", "分组", "排程时间", "并发键", "资源检查", "重试策略", "下次执行", "备注"])
    self._schedule_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    self._schedule_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    self._schedule_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    self._schedule_table.verticalHeader().setVisible(False)
    self._schedule_table.setAlternatingRowColors(True)
    self._schedule_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    self._schedule_table.itemSelectionChanged.connect(self._refresh_scheduler_detail_text)
    scheduler_layout.addWidget(self._schedule_table, 1)

    self._queue_table = QTableWidget(0, 11)
    self._queue_table.setObjectName("DataTable")
    self._queue_table.setHorizontalHeaderLabels(["状态", "优先级", "任务类型", "分组", "计划执行", "重试", "资源", "根因", "最近结果", "任务编号", "报告"])
    self._queue_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    self._queue_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    self._queue_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    self._queue_table.verticalHeader().setVisible(False)
    self._queue_table.setAlternatingRowColors(True)
    self._queue_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    self._queue_table.itemSelectionChanged.connect(self._refresh_scheduler_detail_text)
    scheduler_layout.addWidget(self._queue_table, 1)

    self._scheduler_detail_text = QTextEdit()
    self._scheduler_detail_text.setObjectName("CodeDisplay")
    self._scheduler_detail_text.setReadOnly(True)
    scheduler_layout.addWidget(self._scheduler_detail_text, 1)
    tabs.addTab(scheduler_tab, "排程队列")

    self._status_lbl = QLabel("等待刷新多站点批量任务中心。")
    self._status_lbl.setObjectName("MutedText")
    root.addWidget(
        _page_attr("create_yolo_support_panel")(
            self,
            self._refresh_support_panel,
            title="YOLO 支持矩阵",
            button_text="刷新支持矩阵",
            summary_text="正在读取批量任务中心当前模型的家族与任务能力...",
        )
    )
    root.addWidget(self._status_lbl)

    self._scheduler_status_lbl = QLabel("排程中心等待执行。")
    self._scheduler_status_lbl.setObjectName("MutedText")
    root.addWidget(self._scheduler_status_lbl)

    self._update_option_state()


def install_multi_site_batch_tasks_page_sections(page_cls: type) -> None:
    page_cls._build_ui = _build_ui
