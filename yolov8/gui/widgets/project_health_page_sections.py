#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""项目健康中心的界面装配。"""
from __future__ import annotations

from PySide6.QtCore import Qt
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
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.project_health_page_simulation_sections import (
    build_simulation_acceptance_panel,
)

def _build_ui(self) -> None:
    self.setObjectName("ProjectHealthPage")

    root = QVBoxLayout(self)
    root.setContentsMargins(14, 14, 14, 14)
    root.setSpacing(10)

    root.addLayout(_build_header(self))
    root.addLayout(_build_summary_row(self))
    root.addWidget(_build_main_tabs(self), 1)

    self._status_lbl = QLabel("等待检测")
    self._status_lbl.setObjectName("MutedText")
    root.addWidget(self._status_lbl)


def _build_main_tabs(self) -> QTabWidget:
    self._diagnostic_tabs = QTabWidget()
    self._diagnostic_tabs.setObjectName("HealthTabs")
    self._diagnostic_tabs.setDocumentMode(True)
    self._diagnostic_tabs.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Expanding,
    )

    overview_page = _make_tab_page(
        (_build_result_table(self), 2),
        (_build_repair_panel(self), 0),
        (_build_detail_panel(self), 1),
    )
    self._diagnostic_tabs.addTab(overview_page, "诊断总览")
    self._diagnostic_tabs.addTab(_make_tab_page((_build_support_panel(self), 1)), "YOLO 能力")
    self._diagnostic_tabs.addTab(_make_tab_page((build_simulation_acceptance_panel(self), 1)), "无硬件验收")
    self._diagnostic_tabs.addTab(_make_tab_page((_build_acceptance_center_panel(self), 1)), "验收报告")
    self._diagnostic_tabs.addTab(_make_tab_page((_build_gui_fix_panel(self), 1)), "中文化修复")
    return self._diagnostic_tabs


def _make_tab_page(*items: tuple[QWidget, int]) -> QScrollArea:
    content = QWidget()
    content.setObjectName("HealthTabContent")
    layout = QVBoxLayout(content)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(10)

    for widget, stretch in items:
        layout.addWidget(widget, stretch)
    layout.addStretch(1)

    scroll = QScrollArea()
    scroll.setObjectName("HealthTabScroll")
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    scroll.setWidget(content)
    return scroll


def _build_header(self) -> QHBoxLayout:
    row = QHBoxLayout()

    title_box = QVBoxLayout()
    title = QLabel("项目健康中心")
    title.setObjectName("PageTitle")
    title_box.addWidget(title)

    subtitle = QLabel("一键检查环境、配置、依赖、模型资产和文本编码状态")
    subtitle.setObjectName("MutedText")
    title_box.addWidget(subtitle)
    row.addLayout(title_box, 1)

    self._copy_btn = _make_header_action_button(self, "复制诊断摘要", self._copy_summary)
    self._export_btn = _make_header_action_button(self, "导出报告", self._export_report)
    self._support_report_btn = _make_header_action_button(
        self,
        "导出 YOLO 支持报告",
        self._export_yolo_support_report,
    )
    self._gui_i18n_btn = _make_header_action_button(self, "GUI 中文化巡检", self._run_gui_localization_audit)
    self._acceptance_btn = _make_header_action_button(self, "一页验收报告", self._export_field_acceptance_report)
    self._archive_models_btn = _make_header_action_button(self, "归档历史模型", self._on_archive_training_models)

    self._field_check_btn = QPushButton("一键实机自检")
    self._field_check_btn.setObjectName("BtnSecondary")
    self._field_check_btn.clicked.connect(self._run_field_diagnostics)
    row.addWidget(self._field_check_btn)

    self._refresh_btn = QPushButton("重新检测")
    self._refresh_btn.setObjectName("BtnPrimary")
    self._refresh_btn.clicked.connect(
        lambda: self._start_health_refresh(show_toast=True)
    )
    row.addWidget(self._refresh_btn)

    self._more_actions_btn = QPushButton("更多操作")
    self._more_actions_btn.setObjectName("BtnSecondary")
    self._more_actions_menu = QMenu(self._more_actions_btn)
    self._more_actions_btn.setMenu(self._more_actions_menu)
    self._more_action_entries = {}
    for button in (
        self._copy_btn,
        self._export_btn,
        self._support_report_btn,
        self._gui_i18n_btn,
        self._acceptance_btn,
        self._archive_models_btn,
    ):
        action = self._more_actions_menu.addAction(button.text())
        action.triggered.connect(lambda _checked=False, target=button: target.click())
        self._more_action_entries[button.text()] = action
        if button is self._archive_models_btn:
            self._archive_models_action = action
    row.addWidget(self._more_actions_btn)

    return row


def _make_header_action_button(self, text: str, slot) -> QPushButton:
    button = QPushButton(text, self)
    button.setObjectName("BtnSecondary")
    button.clicked.connect(slot)
    button.hide()
    return button


def _build_summary_row(self) -> QGridLayout:
    row = QGridLayout()
    row.setHorizontalSpacing(10)
    row.setVerticalSpacing(8)

    self._total_value_lbl = QLabel("0")
    self._ok_value_lbl = QLabel("0")
    self._warn_value_lbl = QLabel("0")
    self._fail_value_lbl = QLabel("0")

    cards = (
        ("检查项", self._total_value_lbl, "MetricValue"),
        ("正常", self._ok_value_lbl, "MetricValueGreen"),
        ("提醒", self._warn_value_lbl, "MetricValueWarn"),
        ("异常", self._fail_value_lbl, "MetricValueError"),
    )
    for col, (label, value_label, object_name) in enumerate(cards):
        row.addWidget(_make_summary_card(label, value_label, object_name), 0, col)
    return row


def _make_summary_card(title: str, value_label: QLabel, object_name: str) -> QFrame:
    card = QFrame()
    card.setObjectName("Card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(12, 10, 12, 10)
    layout.setSpacing(4)

    title_label = QLabel(title)
    title_label.setObjectName("MutedText")
    layout.addWidget(title_label)

    value_label.setObjectName(object_name)
    layout.addWidget(value_label)
    return card


def _build_result_table(self) -> QFrame:
    frame = QFrame()
    frame.setObjectName("Card")
    frame.setMinimumHeight(220)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(8)

    title = QLabel("检查结果")
    title.setObjectName("SectionTitle")
    layout.addWidget(title)

    self._check_table = QTableWidget(0, 4)
    self._check_table.setObjectName("DataTable")
    self._check_table.setHorizontalHeaderLabels(["检查项", "状态", "详情", "建议"])
    self._check_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
    self._check_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
    self._check_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
    self._check_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
    self._check_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    self._check_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    self._check_table.setAlternatingRowColors(False)
    self._check_table.setMinimumHeight(150)
    layout.addWidget(self._check_table, 1)

    return frame


def _build_repair_panel(self) -> QFrame:
    self._repair_frame = QFrame()
    self._repair_frame.setObjectName("Card")
    layout = QVBoxLayout(self._repair_frame)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(8)

    title = QLabel("配置路径修复")
    title.setObjectName("SectionTitle")
    layout.addWidget(title)

    self._repair_hint = QLabel("未发现需要修复的配置路径。")
    self._repair_hint.setObjectName("MutedText")
    layout.addWidget(self._repair_hint)

    row = QHBoxLayout()
    self._repair_combo = QComboBox()
    self._repair_combo.currentIndexChanged.connect(self._refresh_repair_actions)
    row.addWidget(self._repair_combo, 1)

    self._repair_select_btn = QPushButton("选择文件并修复")
    self._repair_select_btn.setObjectName("BtnPrimary")
    self._repair_select_btn.clicked.connect(self._on_repair_config_path)
    row.addWidget(self._repair_select_btn)

    layout.addLayout(row)

    action_row = QHBoxLayout()
    self._repair_copy_btn = QPushButton("复制缺失路径")
    self._repair_copy_btn.setObjectName("BtnSecondary")
    self._repair_copy_btn.clicked.connect(self._on_copy_config_path)
    action_row.addWidget(self._repair_copy_btn)

    self._repair_create_dir_btn = QPushButton("创建目标目录")
    self._repair_create_dir_btn.setObjectName("BtnSecondary")
    self._repair_create_dir_btn.clicked.connect(self._on_create_config_path_dir)
    action_row.addWidget(self._repair_create_dir_btn)

    self._repair_open_dir_btn = QPushButton("打开目标目录")
    self._repair_open_dir_btn.setObjectName("BtnSecondary")
    self._repair_open_dir_btn.clicked.connect(self._on_open_config_path_dir)
    action_row.addWidget(self._repair_open_dir_btn)

    self._repair_install_depth_btn = QPushButton("安装 MiDaS（可选）")
    self._repair_install_depth_btn.setObjectName("BtnPrimary")
    self._repair_install_depth_btn.clicked.connect(self._on_install_depth_model)
    action_row.addWidget(self._repair_install_depth_btn)

    self._repair_ignore_btn = QPushButton("忽略当前项")
    self._repair_ignore_btn.setObjectName("BtnSecondary")
    self._repair_ignore_btn.clicked.connect(self._on_ignore_config_path)
    action_row.addWidget(self._repair_ignore_btn)
    action_row.addStretch()

    layout.addLayout(action_row)
    self._repair_frame.setVisible(False)
    return self._repair_frame


def _build_detail_panel(self) -> QFrame:
    frame = QFrame()
    frame.setObjectName("Card")
    frame.setMinimumHeight(170)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(8)

    title = QLabel("诊断摘要")
    title.setObjectName("SectionTitle")
    layout.addWidget(title)

    self._detail_text = QTextEdit()
    self._detail_text.setObjectName("CodeDisplay")
    self._detail_text.setReadOnly(True)
    self._detail_text.setMinimumHeight(105)
    layout.addWidget(self._detail_text, 1)

    return frame


def _build_support_panel(self) -> QFrame:
    frame = QFrame()
    frame.setObjectName("Card")
    frame.setMinimumHeight(520)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(8)

    ppyoloe_row = QHBoxLayout()
    ppyoloe_title = QLabel("PP-YOLOE 运行时")
    ppyoloe_title.setObjectName("SectionTitle")
    ppyoloe_row.addWidget(ppyoloe_title)
    ppyoloe_row.addStretch()
    self._ppyoloe_probe_btn = QPushButton("验证状态")
    self._ppyoloe_probe_btn.setObjectName("BtnSecondary")
    self._ppyoloe_probe_btn.clicked.connect(lambda: self._start_ppyoloe_runtime_task("inspect"))
    ppyoloe_row.addWidget(self._ppyoloe_probe_btn)
    self._ppyoloe_prepare_btn = QPushButton("准备/修复")
    self._ppyoloe_prepare_btn.setObjectName("BtnPrimary")
    self._ppyoloe_prepare_btn.clicked.connect(lambda: self._start_ppyoloe_runtime_task("prepare"))
    ppyoloe_row.addWidget(self._ppyoloe_prepare_btn)
    self._ppyoloe_cancel_btn = QPushButton("取消")
    self._ppyoloe_cancel_btn.setObjectName("BtnSecondary")
    self._ppyoloe_cancel_btn.setEnabled(False)
    self._ppyoloe_cancel_btn.clicked.connect(self._cancel_ppyoloe_runtime_task)
    ppyoloe_row.addWidget(self._ppyoloe_cancel_btn)
    layout.addLayout(ppyoloe_row)

    self._ppyoloe_status_lbl = QLabel("正在检查 PaddleDetection 源码与解释器注册状态...")
    self._ppyoloe_status_lbl.setObjectName("MutedText")
    self._ppyoloe_status_lbl.setWordWrap(True)
    layout.addWidget(self._ppyoloe_status_lbl)

    ppyoloe_separator = QFrame()
    ppyoloe_separator.setFrameShape(QFrame.Shape.HLine)
    layout.addWidget(ppyoloe_separator)

    row = QHBoxLayout()
    title = QLabel("YOLO 支持矩阵")
    title.setObjectName("SectionTitle")
    row.addWidget(title)
    row.addStretch()

    self._support_refresh_btn = QPushButton("刷新支持矩阵")
    self._support_refresh_btn.setObjectName("BtnSecondary")
    self._support_refresh_btn.clicked.connect(self._refresh_yolo_support_panel)
    row.addWidget(self._support_refresh_btn)
    layout.addLayout(row)

    self._support_summary_lbl = QLabel("正在加载当前 YOLO 家族支持情况...")
    self._support_summary_lbl.setObjectName("MutedText")
    layout.addWidget(self._support_summary_lbl)

    self._support_table = QTableWidget(0, 12)
    self._support_table.setObjectName("DataTable")
    self._support_table.setHorizontalHeaderLabels(
        ["家族", "任务", "训练", "验证", "推理", "跟踪", "导出", "报告", "排行", "A/B", "发布", "说明"]
    )
    self._support_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    self._support_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    self._support_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
    self._support_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
    for column in range(2, 11):
        self._support_table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
    self._support_table.horizontalHeader().setSectionResizeMode(11, QHeaderView.ResizeMode.Stretch)
    self._support_table.setMinimumHeight(240)
    layout.addWidget(self._support_table)

    smoke_row = QHBoxLayout()
    smoke_title = QLabel("外部生态能力 Smoke 台账")
    smoke_title.setObjectName("SectionTitle")
    smoke_row.addWidget(smoke_title)
    smoke_row.addStretch()

    self._support_smoke_refresh_btn = QPushButton("运行能力 Smoke")
    self._support_smoke_refresh_btn.setObjectName("BtnSecondary")
    self._support_smoke_refresh_btn.clicked.connect(self._request_refresh_ecosystem_capability_smoke_panel)
    smoke_row.addWidget(self._support_smoke_refresh_btn)
    layout.addLayout(smoke_row)

    self._support_smoke_summary_lbl = QLabel("尚未执行外部生态能力 Smoke，可手动运行以查看真实推理、跟踪、导出证明。")
    self._support_smoke_summary_lbl.setObjectName("MutedText")
    layout.addWidget(self._support_smoke_summary_lbl)

    self._support_smoke_table = QTableWidget(0, 5)
    self._support_smoke_table.setObjectName("DataTable")
    self._support_smoke_table.setHorizontalHeaderLabels(["家族", "推理", "跟踪", "导出", "运行说明"])
    self._support_smoke_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    self._support_smoke_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    self._support_smoke_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
    self._support_smoke_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
    self._support_smoke_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
    self._support_smoke_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
    self._support_smoke_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
    self._support_smoke_table.setMinimumHeight(160)
    layout.addWidget(self._support_smoke_table)
    return frame


def _build_acceptance_center_panel(self) -> QFrame:
    frame = QFrame()
    frame.setObjectName("Card")
    frame.setMinimumHeight(250)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(8)

    title = QLabel("验收报告中心")
    title.setObjectName("SectionTitle")
    layout.addWidget(title)

    self._acceptance_center_hint = QLabel("集中管理一页验收报告、签字状态、备注和归档。")
    self._acceptance_center_hint.setObjectName("MutedText")
    layout.addWidget(self._acceptance_center_hint)

    row = QHBoxLayout()
    self._acceptance_center_combo = QComboBox()
    row.addWidget(self._acceptance_center_combo, 1)

    self._acceptance_reload_btn = QPushButton("刷新报告列表")
    self._acceptance_reload_btn.setObjectName("BtnSecondary")
    self._acceptance_reload_btn.clicked.connect(self._refresh_acceptance_reports)
    row.addWidget(self._acceptance_reload_btn)

    self._acceptance_load_btn = QPushButton("加载报告")
    self._acceptance_load_btn.setObjectName("BtnSecondary")
    self._acceptance_load_btn.clicked.connect(self._load_selected_acceptance_report)
    row.addWidget(self._acceptance_load_btn)
    layout.addLayout(row)

    meta_row = QHBoxLayout()
    self._acceptance_signature_combo = QComboBox()
    self._acceptance_signature_combo.addItem("待签字", userData="待签字")
    self._acceptance_signature_combo.addItem("已签字", userData="已签字")
    self._acceptance_signature_combo.addItem("已退回", userData="已退回")
    meta_row.addWidget(self._acceptance_signature_combo)

    self._acceptance_signer_edit = QLineEdit()
    self._acceptance_signer_edit.setPlaceholderText("签字人")
    meta_row.addWidget(self._acceptance_signer_edit)

    self._acceptance_note_edit = QLineEdit()
    self._acceptance_note_edit.setPlaceholderText("备注")
    meta_row.addWidget(self._acceptance_note_edit, 1)
    layout.addLayout(meta_row)

    action_row = QHBoxLayout()
    self._acceptance_save_btn = QPushButton("保存签字/备注")
    self._acceptance_save_btn.setObjectName("BtnPrimary")
    self._acceptance_save_btn.clicked.connect(self._save_acceptance_report_meta)
    action_row.addWidget(self._acceptance_save_btn)

    self._acceptance_pdf_btn = QPushButton("打开 PDF 位置")
    self._acceptance_pdf_btn.setObjectName("BtnSecondary")
    self._acceptance_pdf_btn.clicked.connect(self._export_selected_acceptance_pdf)
    action_row.addWidget(self._acceptance_pdf_btn)

    self._acceptance_archive_btn = QPushButton("归档报告")
    self._acceptance_archive_btn.setObjectName("BtnSecondary")
    self._acceptance_archive_btn.clicked.connect(self._archive_selected_acceptance_report)
    action_row.addWidget(self._acceptance_archive_btn)
    action_row.addStretch()
    layout.addLayout(action_row)
    return frame


def _build_gui_fix_panel(self) -> QFrame:
    frame = QFrame()
    frame.setObjectName("Card")
    frame.setMinimumHeight(420)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(8)

    title = QLabel("中文化自动修复助手")
    title.setObjectName("SectionTitle")
    layout.addWidget(title)

    self._gui_fix_hint = QLabel("先生成候选替换建议，再人工确认后写回 GUI 文案。")
    self._gui_fix_hint.setObjectName("MutedText")
    layout.addWidget(self._gui_fix_hint)

    row = QHBoxLayout()
    self._gui_fix_new_only_chk = QCheckBox("仅扫描本次新增文件")
    row.addWidget(self._gui_fix_new_only_chk)
    self._gui_fix_combo = QComboBox()
    row.addWidget(self._gui_fix_combo, 1)

    self._gui_fix_generate_btn = QPushButton("生成修复建议")
    self._gui_fix_generate_btn.setObjectName("BtnSecondary")
    self._gui_fix_generate_btn.clicked.connect(self._build_gui_fix_candidates)
    row.addWidget(self._gui_fix_generate_btn)

    self._gui_fix_preview_btn = QPushButton("预览候选")
    self._gui_fix_preview_btn.setObjectName("BtnSecondary")
    self._gui_fix_preview_btn.clicked.connect(self._preview_selected_gui_fix)
    row.addWidget(self._gui_fix_preview_btn)

    self._gui_fix_apply_btn = QPushButton("应用当前")
    self._gui_fix_apply_btn.setObjectName("BtnPrimary")
    self._gui_fix_apply_btn.clicked.connect(self._apply_selected_gui_fix)
    row.addWidget(self._gui_fix_apply_btn)

    self._gui_fix_apply_all_btn = QPushButton("全部应用")
    self._gui_fix_apply_all_btn.setObjectName("BtnSecondary")
    self._gui_fix_apply_all_btn.clicked.connect(self._apply_all_gui_fixes)
    row.addWidget(self._gui_fix_apply_all_btn)
    layout.addLayout(row)

    action_row = QHBoxLayout()
    self._gui_fix_select_all_btn = QPushButton("勾选全部未应用")
    self._gui_fix_select_all_btn.setObjectName("BtnSecondary")
    self._gui_fix_select_all_btn.clicked.connect(self._select_all_pending_gui_fixes)
    action_row.addWidget(self._gui_fix_select_all_btn)

    self._gui_fix_apply_checked_btn = QPushButton("应用勾选项")
    self._gui_fix_apply_checked_btn.setObjectName("BtnPrimary")
    self._gui_fix_apply_checked_btn.clicked.connect(self._apply_checked_gui_fixes)
    action_row.addWidget(self._gui_fix_apply_checked_btn)
    action_row.addStretch()
    layout.addLayout(action_row)

    self._gui_fix_table = QTableWidget(0, 7)
    self._gui_fix_table.setObjectName("DataTable")
    self._gui_fix_table.setHorizontalHeaderLabels(["选择", "文件", "行号", "原文", "建议", "置信度", "状态"])
    self._gui_fix_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    self._gui_fix_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    self._gui_fix_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
    self._gui_fix_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
    self._gui_fix_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
    self._gui_fix_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
    self._gui_fix_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
    self._gui_fix_table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)
    self._gui_fix_table.itemSelectionChanged.connect(self._preview_selected_gui_fix)
    self._gui_fix_table.setMinimumHeight(260)
    layout.addWidget(self._gui_fix_table)
    return frame


def install_project_health_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui
    page_cls._build_header = _build_header
    page_cls._build_main_tabs = _build_main_tabs
    page_cls._build_summary_row = _build_summary_row
    page_cls._build_acceptance_center_panel = _build_acceptance_center_panel
    page_cls._build_result_table = _build_result_table
    page_cls._build_repair_panel = _build_repair_panel
    page_cls._build_support_panel = _build_support_panel
    page_cls._build_detail_panel = _build_detail_panel
    page_cls._build_gui_fix_panel = _build_gui_fix_panel


__all__ = [
    "_build_detail_panel",
    "_build_header",
    "_build_main_tabs",
    "_build_acceptance_center_panel",
    "_build_repair_panel",
    "_build_support_panel",
    "_build_result_table",
    "_build_summary_row",
    "_build_gui_fix_panel",
    "_build_ui",
    "install_project_health_page_sections",
]
