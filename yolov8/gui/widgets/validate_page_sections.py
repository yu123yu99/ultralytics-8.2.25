#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UI sections extracted from ValidatePage."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QSpinBox,
    QTableWidget,
    QVBoxLayout,
)

from yolov8.gui.widgets.control_metrics import apply_action_button_metrics


def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(16, 16, 16, 16)
    root.setSpacing(12)

    title = QLabel("📊 模型验证")
    title.setObjectName("CardTitleAccent")
    root.addWidget(title)

    sel_frame = QFrame()
    sel_frame.setObjectName("Card")
    sel_layout = QVBoxLayout(sel_frame)
    sel_layout.setSpacing(8)

    row_model = QHBoxLayout()
    row_model.addWidget(QLabel("模型权重 (.pt):"))
    self._model_path_lbl = QLabel(
        Path(self._model_path).name if self._model_path else "— 未选择 —"
    )
    self._model_path_lbl.setObjectName("MutedText")
    self._model_path_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
    )
    self._model_path_lbl.setToolTip(self._model_path or "")
    row_model.addWidget(self._model_path_lbl, 1)
    btn_recent = QPushButton("最近训练")
    btn_recent.setObjectName("BtnSecondary")
    apply_action_button_metrics(btn_recent, min_width=86)
    btn_recent.setToolTip("优先使用最近一次训练后同步到统一模型目录的最佳模型。")
    btn_recent.clicked.connect(self._on_use_trained_model)
    row_model.addWidget(btn_recent)
    btn_recommend = QPushButton("推荐模型")
    btn_recommend.setObjectName("BtnSecondary")
    apply_action_button_metrics(btn_recommend, min_width=86)
    btn_recommend.setToolTip("根据当前数据集、验证排行榜和最近验证时间推荐最合适的模型，并设为推理默认")
    btn_recommend.clicked.connect(self._on_use_recommended_model)
    row_model.addWidget(btn_recommend)
    btn_model = QPushButton("浏览...")
    btn_model.setObjectName("BtnSecondary")
    apply_action_button_metrics(btn_model, min_width=90)
    btn_model.clicked.connect(self._on_choose_model)
    row_model.addWidget(btn_model)
    sel_layout.addLayout(row_model)

    row_data = QHBoxLayout()
    row_data.addWidget(QLabel("数据集 (data.yaml):"))
    self._data_path_lbl = QLabel(
        Path(self._data_path).name if self._data_path else "— 未选择 —"
    )
    self._data_path_lbl.setObjectName("MutedText")
    self._data_path_lbl.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
    )
    self._data_path_lbl.setToolTip(self._data_path or "")
    row_data.addWidget(self._data_path_lbl, 1)
    btn_data = QPushButton("浏览...")
    btn_data.setObjectName("BtnSecondary")
    apply_action_button_metrics(btn_data, min_width=90)
    btn_data.clicked.connect(self._on_choose_data)
    row_data.addWidget(btn_data)
    sel_layout.addLayout(row_data)
    root.addWidget(sel_frame)

    self._progress = QProgressBar()
    self._progress.setRange(0, 100)
    self._progress.setValue(0)
    self._progress.setTextVisible(True)
    self._progress.setObjectName("ProgressCyan")
    root.addWidget(self._progress)

    self._progress_msg = QLabel("等待开始...")
    self._progress_msg.setObjectName("MutedText")
    root.addWidget(self._progress_msg)

    action_row = QHBoxLayout()
    self._btn_val = QPushButton("开始验证")
    self._btn_val.setObjectName("BtnPrimary")
    apply_action_button_metrics(self._btn_val, fixed_width=130)
    self._btn_val.clicked.connect(self._on_start)
    action_row.addWidget(self._btn_val)

    self._btn_reports = QPushButton("打开验证报告中心")
    self._btn_reports.setObjectName("BtnSecondary")
    apply_action_button_metrics(self._btn_reports, fixed_width=150)
    self._btn_reports.clicked.connect(self._on_open_report_center)
    action_row.addWidget(self._btn_reports)
    action_row.addStretch()
    root.addLayout(action_row)

    res_frame = QFrame()
    res_frame.setObjectName("Card")
    res_layout = QHBoxLayout(res_frame)
    res_layout.setSpacing(24)
    res_layout.setContentsMargins(20, 16, 20, 16)

    self._result_labels = {}
    self._result_caption_labels = {}
    for metric in ("mAP50", "mAP50-95", "Precision", "Recall"):
        col = QVBoxLayout()
        col.setSpacing(4)
        val_lbl = QLabel("—")
        val_lbl.setObjectName("MetricValue")
        val_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        key_lbl = QLabel(metric)
        key_lbl.setObjectName("MetricLabel")
        key_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        col.addWidget(val_lbl)
        col.addWidget(key_lbl)
        res_layout.addLayout(col)
        self._result_labels[metric] = val_lbl
        self._result_caption_labels[metric] = key_lbl
    root.addWidget(res_frame)

    export_box = QGroupBox("🎯 漏检图片导出（阶段二：难例挖掘）")
    export_box.setObjectName("HardExampleExportBox")
    exp_root = QVBoxLayout(export_box)
    exp_root.setSpacing(8)

    hint = QLabel(
        "💡 对验证集每张图执行推理，将漏检图片（GT 框未被预测框覆盖）"
        "自动复制到指定目录，然后用「难例复核」页面进行审核与气象增强。"
    )
    hint.setObjectName("MutedText")
    hint.setWordWrap(True)
    exp_root.addWidget(hint)

    form = QFormLayout()
    form.setSpacing(6)

    out_row = QHBoxLayout()
    self._exp_out_lbl = QLabel("（与 data.yaml 同级 mined_hard_samples/）")
    self._exp_out_lbl.setObjectName("MutedText")
    out_row.addWidget(self._exp_out_lbl, 1)
    btn_out = QPushButton("选择目录")
    btn_out.setObjectName("BtnSecondary")
    apply_action_button_metrics(btn_out, min_width=78)
    btn_out.setToolTip("自定义漏检导出目录")
    btn_out.clicked.connect(self._on_pick_export_dir)
    out_row.addWidget(btn_out)
    form.addRow(QLabel("导出目录:"), out_row)

    self._iou_spin = QDoubleSpinBox()
    self._iou_spin.setRange(0.01, 0.99)
    self._iou_spin.setValue(
        float(self._config.get("validation.hard_example_export.iou_threshold", self._iou_spin.minimum()))
    )
    self._iou_spin.setSingleStep(0.05)
    self._iou_spin.setDecimals(2)
    self._iou_spin.setFixedWidth(70)
    self._iou_spin.setToolTip(
        "GT 框与最优预测框 IoU < 此阈值时判定为漏检\n推荐：0.3（召回更多难例）或 0.5（更严格）"
    )
    form.addRow(QLabel("漏检 IoU 阈值:"), self._iou_spin)

    self._conf_spin = QDoubleSpinBox()
    self._conf_spin.setRange(0.01, 0.99)
    self._conf_spin.setValue(
        float(self._config.get("validation.hard_example_export.conf_threshold", self._conf_spin.minimum()))
    )
    self._conf_spin.setSingleStep(0.05)
    self._conf_spin.setDecimals(2)
    self._conf_spin.setFixedWidth(70)
    self._conf_spin.setToolTip("推理时的置信度阈值")
    form.addRow(QLabel("推理置信度:"), self._conf_spin)

    self._max_exp_spin = QSpinBox()
    self._max_exp_spin.setRange(0, 99999)
    self._max_exp_spin.setValue(
        int(self._config.get("validation.hard_example_export.max_export", self._max_exp_spin.minimum()))
    )
    self._max_exp_spin.setFixedWidth(80)
    self._max_exp_spin.setToolTip("0 = 不限制，导出全部漏检图片")
    self._max_exp_spin.setSuffix(" 张")
    form.addRow(QLabel("最大导出数 (0=无限):"), self._max_exp_spin)
    exp_root.addLayout(form)

    ep_row = QHBoxLayout()
    self._exp_progress = QProgressBar()
    self._exp_progress.setRange(0, 100)
    self._exp_progress.setValue(0)
    self._exp_progress.setFixedHeight(5)
    self._exp_progress.setObjectName("ProgressWarn")
    ep_row.addWidget(self._exp_progress, 1)
    self._exp_log_lbl = QLabel("就绪")
    self._exp_log_lbl.setObjectName("MutedText")
    self._exp_log_lbl.setFixedWidth(320)
    ep_row.addWidget(self._exp_log_lbl)
    self._btn_export = QPushButton("导出漏检图片")
    self._btn_export.setObjectName("BtnExportHard")
    apply_action_button_metrics(self._btn_export, fixed_width=130)
    self._btn_export.clicked.connect(self._on_export_start)
    ep_row.addWidget(self._btn_export)
    exp_root.addLayout(ep_row)

    self._export_output_dir = None
    root.addWidget(export_box)

    support_box = QGroupBox("YOLO 支持矩阵")
    support_box.setObjectName("YoloSupportBox")
    support_root = QVBoxLayout(support_box)
    support_root.setSpacing(8)

    support_row = QHBoxLayout()
    self._support_summary_lbl = QLabel("正在加载当前验证工作流支持情况...")
    self._support_summary_lbl.setObjectName("MutedText")
    self._support_summary_lbl.setWordWrap(True)
    support_row.addWidget(self._support_summary_lbl, 1)
    self._support_refresh_btn = QPushButton("刷新支持矩阵")
    self._support_refresh_btn.setObjectName("BtnSecondary")
    apply_action_button_metrics(self._support_refresh_btn)
    self._support_refresh_btn.clicked.connect(self._refresh_support_panel)
    support_row.addWidget(self._support_refresh_btn)
    support_root.addLayout(support_row)

    self._support_table = QTableWidget(0, 12)
    self._support_table.setHorizontalHeaderLabels(
        ["家族", "任务", "训练", "验证", "推理", "跟踪", "导出", "报告", "排行", "A/B", "发布", "说明"]
    )
    self._support_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    self._support_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    self._support_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    self._support_table.verticalHeader().setVisible(False)
    self._support_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
    self._support_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
    for column in range(2, 11):
        self._support_table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
    self._support_table.horizontalHeader().setSectionResizeMode(11, QHeaderView.ResizeMode.Stretch)
    support_root.addWidget(self._support_table)
    root.addWidget(support_box)
    root.addStretch()


def _create_report_center_dialog(self):
    dialog = QDialog(self)
    dialog.setWindowTitle("验证报告中心")
    dialog.resize(980, 640)

    root = QVBoxLayout(dialog)
    root.setContentsMargins(16, 16, 16, 16)
    root.setSpacing(12)

    title = QLabel("验证报告中心")
    title.setObjectName("CardTitleAccent")
    root.addWidget(title)

    top_row = QHBoxLayout()
    top_row.addWidget(QLabel("最近验证记录与导出文件"))
    self._report_filter_edit = QLineEdit()
    self._report_filter_edit.setPlaceholderText("按模型名、数据集或时间筛选")
    self._report_filter_edit.setClearButtonEnabled(True)
    self._report_filter_edit.textChanged.connect(self._on_report_filter_changed)
    top_row.addWidget(self._report_filter_edit, 1)
    self._report_count_lbl = QLabel("0 条")
    self._report_count_lbl.setObjectName("MutedText")
    top_row.addWidget(self._report_count_lbl)
    top_row.addStretch()
    self._report_refresh_btn = QPushButton("刷新列表")
    self._report_refresh_btn.setObjectName("BtnSecondary")
    self._report_refresh_btn.clicked.connect(lambda: self._refresh_report_center(show_toast=True))
    top_row.addWidget(self._report_refresh_btn)
    self._report_export_digest_btn = QPushButton("导出筛选摘要")
    self._report_export_digest_btn.setObjectName("BtnSecondary")
    self._report_export_digest_btn.clicked.connect(self._export_filtered_report_digest)
    top_row.addWidget(self._report_export_digest_btn)
    self._report_open_dir_btn = QPushButton("打开报告目录")
    self._report_open_dir_btn.setObjectName("BtnSecondary")
    self._report_open_dir_btn.clicked.connect(self._open_report_directory)
    top_row.addWidget(self._report_open_dir_btn)
    root.addLayout(top_row)

    splitter = QSplitter(Qt.Orientation.Horizontal)
    splitter.setChildrenCollapsible(False)

    self._report_list = QListWidget()
    self._report_list.setMinimumWidth(300)
    self._report_list.itemSelectionChanged.connect(self._on_report_selection_changed)
    splitter.addWidget(self._report_list)

    self._report_preview = QPlainTextEdit()
    self._report_preview.setReadOnly(True)
    self._report_preview.setPlaceholderText("暂无可预览的验证报告")
    self._report_preview.setObjectName("ReportPreviewEdit")
    splitter.addWidget(self._report_preview)
    splitter.setStretchFactor(0, 2)
    splitter.setStretchFactor(1, 5)
    root.addWidget(splitter, 1)

    bottom_row = QHBoxLayout()
    bottom_row.addStretch()
    self._report_open_md_btn = QPushButton("打开 Markdown")
    self._report_open_md_btn.setObjectName("BtnSecondary")
    self._report_open_md_btn.clicked.connect(lambda: self._open_selected_report("markdown_path", "Markdown"))
    bottom_row.addWidget(self._report_open_md_btn)
    self._report_open_html_btn = QPushButton("打开 HTML")
    self._report_open_html_btn.setObjectName("BtnSecondary")
    self._report_open_html_btn.clicked.connect(lambda: self._open_selected_report("html_path", "HTML"))
    bottom_row.addWidget(self._report_open_html_btn)
    self._report_open_pdf_btn = QPushButton("打开 PDF")
    self._report_open_pdf_btn.setObjectName("BtnSecondary")
    self._report_open_pdf_btn.clicked.connect(lambda: self._open_selected_report("pdf_path", "PDF"))
    bottom_row.addWidget(self._report_open_pdf_btn)
    close_btn = QPushButton("关闭")
    close_btn.setObjectName("BtnPrimary")
    close_btn.clicked.connect(dialog.close)
    bottom_row.addWidget(close_btn)
    root.addLayout(bottom_row)

    return dialog


def install_validate_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui
    page_cls._create_report_center_dialog = _create_report_center_dialog


__all__ = ["_build_ui", "_create_report_center_dialog", "install_validate_page_sections"]
