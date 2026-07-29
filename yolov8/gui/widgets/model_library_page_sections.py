#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模型库页面的界面装配。"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.model_library_page_helpers import (
    TASK_TYPE_EDIT_OPTIONS,
    TASK_TYPE_FILTER_OPTIONS,
)
from yolov8.gui.widgets.gui_defaults import (
    get_gui_float_default,
    get_gui_int_default,
)
from yolov8.gui.widgets.ui_components import (
    card_frame,
    create_data_table,
    create_keyboard_hint_bar,
    create_log_text_edit,
    danger_button,
    primary_button,
    secondary_button,
    section_title,
)
from yolov8.gui.widgets.responsive_layout import ResponsiveFlowLayout


def _build_ui(self) -> None:
    self.setObjectName("CentralWidget")
    root = QVBoxLayout(self)
    root.setContentsMargins(14, 14, 14, 14)
    root.setSpacing(10)

    root.addLayout(_build_header(self))

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    scroll.setObjectName("ModelLibraryScrollArea")
    content = QWidget()
    content.setObjectName("ModelLibraryScrollContent")
    content_layout = QVBoxLayout(content)
    content_layout.setContentsMargins(0, 0, 0, 0)
    content_layout.setSpacing(10)

    content_layout.addWidget(_build_filter_panel(self))
    content_layout.addLayout(_build_summary_row(self))
    content_layout.addWidget(_build_support_panel(self))
    content_layout.addWidget(_build_result_table(self))
    content_layout.addWidget(_build_detail_panel(self))

    self._status_lbl = QLabel("等待加载模型库")
    self._status_lbl.setObjectName("MutedText")
    content_layout.addWidget(self._status_lbl)
    scroll.setWidget(content)
    root.addWidget(scroll, 1)


def _build_header(self) -> QVBoxLayout:
    row = QVBoxLayout()

    title_box = QVBoxLayout()
    title = QLabel("模型库管理")
    title.setObjectName("PageTitle")
    title_box.addWidget(title)

    subtitle = QLabel("集中查看 yolov8/weights 下的模型资产，并管理默认模型、标签备注与历史归档")
    subtitle.setObjectName("MutedText")
    title_box.addWidget(subtitle)
    row.addLayout(title_box)
    actions = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)

    self._open_dir_btn = secondary_button("打开模型目录")
    self._open_dir_btn.clicked.connect(self._open_model_dir)
    actions.addWidget(self._open_dir_btn)

    self._model_market_btn = secondary_button("模型市场")
    self._model_market_btn.clicked.connect(self._on_open_model_marketplace)
    actions.addWidget(self._model_market_btn)

    self._import_btn = secondary_button("导入历史训练模型")
    self._import_btn.clicked.connect(self._on_import_historical_models)
    actions.addWidget(self._import_btn)

    self._refresh_btn = primary_button("刷新模型库")
    self._refresh_btn.clicked.connect(lambda: self._refresh_models(show_toast=True))
    actions.addWidget(self._refresh_btn)
    row.addLayout(actions)
    return row


def _build_filter_panel(self) -> QFrame:
    frame, layout = card_frame(margins=(10, 10, 10, 10))
    frame.setMinimumHeight(240)
    layout.addWidget(section_title("筛选与操作"))

    filter_row = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)
    self._keyword_edit = QLineEdit()
    self._keyword_edit.setPlaceholderText("按模型名、标签或备注筛选，例如：shape / 夜间 / 产线")
    self._keyword_edit.setMinimumWidth(280)
    self._keyword_edit.textChanged.connect(self._apply_filters)
    filter_row.addWidget(self._keyword_edit, 1)

    self._source_combo = QComboBox()
    self._source_combo.addItem("全部来源", userData="all")
    self._source_combo.addItem("当前默认", userData="current_default")
    self._source_combo.addItem("训练归档", userData="archived_training")
    self._source_combo.addItem("基础模型", userData="base_model")
    self._source_combo.addItem("手动入库", userData="manual")
    self._source_combo.currentIndexChanged.connect(self._apply_filters)
    filter_row.addWidget(self._source_combo)

    self._task_filter_combo = QComboBox()
    for label, value in TASK_TYPE_FILTER_OPTIONS:
        self._task_filter_combo.addItem(label, userData=value)
    self._task_filter_combo.currentIndexChanged.connect(self._apply_filters)
    filter_row.addWidget(self._task_filter_combo)

    self._tag_filter_combo = QComboBox()
    self._tag_filter_combo.addItem("全部标签", userData="all")
    self._tag_filter_combo.addItem("未设置标签", userData="unset")
    self._tag_filter_combo.currentIndexChanged.connect(self._apply_filters)
    filter_row.addWidget(self._tag_filter_combo)

    self._sort_combo = QComboBox()
    self._sort_combo.addItem("按更新时间：新到旧", userData="modified_desc")
    self._sort_combo.addItem("按更新时间：旧到新", userData="modified_asc")
    self._sort_combo.addItem("按文件大小：大到小", userData="size_desc")
    self._sort_combo.addItem("按文件大小：小到大", userData="size_asc")
    self._sort_combo.addItem("按模型名称：A-Z", userData="name_asc")
    self._sort_combo.addItem("按模型名称：Z-A", userData="name_desc")
    self._sort_combo.addItem("按最佳 mAP50：高到低", userData="map50_desc")
    self._sort_combo.currentIndexChanged.connect(self._apply_filters)
    filter_row.addWidget(self._sort_combo)
    for widget in (
        self._keyword_edit,
        self._source_combo,
        self._task_filter_combo,
        self._tag_filter_combo,
        self._sort_combo,
    ):
        widget.setMinimumHeight(30)
    layout.addLayout(filter_row)

    action_row = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)
    self._set_prediction_btn = primary_button("设为推理默认")
    self._set_prediction_btn.setMinimumWidth(126)
    self._set_prediction_btn.clicked.connect(self._on_set_prediction_default)
    action_row.addWidget(self._set_prediction_btn)

    self._set_training_btn = secondary_button("设为训练默认")
    self._set_training_btn.setMinimumWidth(126)
    self._set_training_btn.clicked.connect(self._on_set_training_default)
    action_row.addWidget(self._set_training_btn)

    self._compare_best_btn = secondary_button("与最佳模型对比")
    self._compare_best_btn.setMinimumWidth(138)
    self._compare_best_btn.clicked.connect(self._on_compare_with_best)
    action_row.addWidget(self._compare_best_btn)

    self._recommend_btn = secondary_button("智能推荐默认模型")
    self._recommend_btn.setMinimumWidth(150)
    self._recommend_btn.clicked.connect(self._on_recommend_default_model)
    action_row.addWidget(self._recommend_btn)
    layout.addLayout(action_row)

    release_row = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)
    self._publish_release_btn = secondary_button("灰度发布到生产")
    self._publish_release_btn.setMinimumWidth(138)
    self._publish_release_btn.clicked.connect(self._on_publish_gray_release)
    release_row.addWidget(self._publish_release_btn)
    self._rollback_release_btn = secondary_button("一键回滚")
    self._rollback_release_btn.setMinimumWidth(96)
    self._rollback_release_btn.clicked.connect(self._on_rollback_gray_release)
    release_row.addWidget(self._rollback_release_btn)
    self._release_status_lbl = QLabel("尚未发布生产模型")
    self._release_status_lbl.setObjectName("MutedText")
    release_row.addWidget(self._release_status_lbl)
    release_row.addWidget(QLabel("审批人"))
    self._release_approver_edit = QLineEdit()
    self._release_approver_edit.setPlaceholderText("必填")
    self._release_approver_edit.setFixedWidth(88)
    release_row.addWidget(self._release_approver_edit)
    release_row.addWidget(QLabel("发布备注"))
    self._release_note_edit = QLineEdit()
    self._release_note_edit.setPlaceholderText("例如：夜班产线灰度")
    self._release_note_edit.setFixedWidth(140)
    release_row.addWidget(self._release_note_edit)
    release_row.addWidget(QLabel("回滚原因"))
    self._rollback_reason_edit = QLineEdit()
    self._rollback_reason_edit.setPlaceholderText("回滚时填写")
    self._rollback_reason_edit.setFixedWidth(120)
    release_row.addWidget(self._rollback_reason_edit)
    layout.addLayout(release_row)

    cleanup_row = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)
    cleanup_row.addWidget(QLabel("保留最近归档组"))
    self._cleanup_keep_spin = QSpinBox()
    self._cleanup_keep_spin.setRange(0, 999)
    self._cleanup_keep_spin.setValue(
        get_gui_int_default("model_library.cleanup_keep_groups")
    )
    self._cleanup_keep_spin.setToolTip("批量清理时保留最近多少组训练归档模型")
    cleanup_row.addWidget(self._cleanup_keep_spin)

    self._cleanup_btn = danger_button("清理旧归档模型")
    self._cleanup_btn.setMinimumWidth(138)
    self._cleanup_btn.clicked.connect(self._on_cleanup_old_archives)
    cleanup_row.addWidget(self._cleanup_btn)

    self._delete_btn = danger_button("删除选中模型")
    self._delete_btn.setMinimumWidth(126)
    self._delete_btn.clicked.connect(self._on_delete_selected)
    cleanup_row.addWidget(self._delete_btn)
    layout.addLayout(cleanup_row)

    ab_row = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)
    ab_row.addWidget(QLabel("A/B 站点"))
    self._ab_site_edit = QLineEdit()
    self._ab_site_edit.setPlaceholderText("例如：一号站点")
    self._ab_site_edit.setFixedWidth(120)
    ab_row.addWidget(self._ab_site_edit)
    ab_row.addWidget(QLabel("A/B 摄像头"))
    self._ab_camera_edit = QLineEdit()
    self._ab_camera_edit.setPlaceholderText("例如：cam_01")
    self._ab_camera_edit.setFixedWidth(120)
    ab_row.addWidget(self._ab_camera_edit)
    ab_row.addWidget(QLabel("候选流量"))
    self._ab_ratio_spin = QSpinBox()
    self._ab_ratio_spin.setRange(1, 100)
    self._ab_ratio_spin.setValue(
        get_gui_int_default("model_library.ab_candidate_ratio_pct")
    )
    self._ab_ratio_spin.setSuffix("%")
    ab_row.addWidget(self._ab_ratio_spin)
    self._ab_experiment_btn = secondary_button("生成 A/B 灰度方案")
    self._ab_experiment_btn.clicked.connect(self._on_create_ab_experiment)
    ab_row.addWidget(self._ab_experiment_btn)
    self._ab_apply_btn = secondary_button("按 A/B 采纳候选")
    self._ab_apply_btn.clicked.connect(self._on_apply_ab_candidate)
    ab_row.addWidget(self._ab_apply_btn)
    layout.addLayout(ab_row)
    return frame


def _build_summary_row(self) -> QGridLayout:
    row = QGridLayout()
    row.setHorizontalSpacing(10)
    row.setVerticalSpacing(8)

    self._total_value_lbl = QLabel("0")
    self._archived_value_lbl = QLabel("0")
    self._base_value_lbl = QLabel("0")
    self._manual_value_lbl = QLabel("0")
    self._default_value_lbl = QLabel("0")

    cards = (
        ("模型总数", self._total_value_lbl, "MetricValue"),
        ("训练归档", self._archived_value_lbl, "MetricValueGreen"),
        ("基础模型", self._base_value_lbl, "MetricValueWarn"),
        ("手动入库", self._manual_value_lbl, "MetricValue"),
        ("当前默认", self._default_value_lbl, "MetricValueError"),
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


def _build_support_panel(self) -> QFrame:
    frame, layout = card_frame(margins=(10, 10, 10, 10))

    row = QHBoxLayout()
    row.addWidget(section_title("YOLO 支持矩阵"))
    row.addStretch()

    self._support_refresh_btn = secondary_button("刷新支持矩阵")
    self._support_refresh_btn.clicked.connect(self._refresh_support_panel)
    row.addWidget(self._support_refresh_btn)
    layout.addLayout(row)

    self._support_summary_lbl = QLabel("正在加载当前模型工作流支持情况...")
    self._support_summary_lbl.setObjectName("MutedText")
    layout.addWidget(self._support_summary_lbl)

    self._support_table = create_data_table(
        ["家族", "任务", "训练", "验证", "推理", "跟踪", "导出", "报告", "排行", "A/B", "发布", "说明"],
        stretch_column=11,
        accessible_name="YOLO 支持矩阵",
    )
    layout.addWidget(self._support_table)

    smoke_row = QHBoxLayout()
    smoke_row.addWidget(section_title("外部生态能力 Smoke 台账"))
    smoke_row.addStretch()

    self._support_smoke_refresh_btn = secondary_button("运行能力 Smoke")
    self._support_smoke_refresh_btn.clicked.connect(self._request_refresh_ecosystem_capability_smoke_panel)
    smoke_row.addWidget(self._support_smoke_refresh_btn)
    layout.addLayout(smoke_row)

    self._support_smoke_summary_lbl = QLabel("尚未执行外部生态能力 Smoke，可手动运行以查看真实推理、跟踪、导出证明。")
    self._support_smoke_summary_lbl.setObjectName("MutedText")
    layout.addWidget(self._support_smoke_summary_lbl)

    self._support_smoke_table = create_data_table(
        ["家族", "推理", "跟踪", "导出", "运行说明"],
        stretch_column=4,
        accessible_name="外部生态能力 Smoke 台账",
    )
    layout.addWidget(self._support_smoke_table)
    return frame


def _build_result_table(self) -> QFrame:
    frame, layout = card_frame(margins=(10, 10, 10, 10))
    layout.addWidget(section_title("模型列表"))
    layout.addWidget(
        create_keyboard_hint_bar(
            (
                ("↑/↓", "切换模型"),
                ("Enter", "查看详情"),
                ("Ctrl+K", "快速跳转"),
            )
        )
    )

    self._model_table = create_data_table(
        ["模型名", "来源", "任务类型", "最佳 mAP50", "验证次数", "状态", "大小", "更新时间", "相对路径"],
        stretch_column=8,
        single_selection=True,
        accessible_name="模型列表",
    )
    self._model_table.itemSelectionChanged.connect(self._on_table_selection_changed)
    layout.addWidget(self._model_table, 1)
    return frame


def _build_detail_panel(self) -> QFrame:
    frame, layout = card_frame(margins=(10, 10, 10, 10))
    layout.addWidget(section_title("模型详情"))

    self._detail_text = create_log_text_edit(placeholder_text="选择一个模型后显示路径、来源、验证和发布信息")
    layout.addWidget(self._detail_text, 1)

    layout.addWidget(section_title("A/B 灰度实验台"))

    self._ab_table = create_data_table(
        ["时间", "基线模型", "候选模型", "范围", "离线结论", "线上状态", "止损", "转正", "采纳状态"],
        stretch_column=3,
        single_selection=True,
        accessible_name="A/B 灰度实验台",
    )
    self._ab_table.itemSelectionChanged.connect(self._on_ab_selection_changed)
    layout.addWidget(self._ab_table)

    ab_runtime_form = QGridLayout()
    ab_runtime_form.setHorizontalSpacing(8)
    ab_runtime_form.setVerticalSpacing(6)
    metric_defs = (
        ("基线 FPS", "_ab_baseline_fps_spin"),
        ("候选 FPS", "_ab_candidate_fps_spin"),
        ("基线告警率", "_ab_baseline_alert_spin"),
        ("候选告警率", "_ab_candidate_alert_spin"),
        ("基线命中率", "_ab_baseline_hit_spin"),
        ("候选命中率", "_ab_candidate_hit_spin"),
    )
    metric_step = get_gui_float_default("model_library.ab_metric_step")
    for index, (label, attr) in enumerate(metric_defs):
        spin = QDoubleSpinBox()
        spin.setRange(0.0, 9999.0)
        spin.setDecimals(2)
        spin.setSingleStep(metric_step)
        setattr(self, attr, spin)
        row_idx = index // 3
        col_idx = (index % 3) * 2
        ab_runtime_form.addWidget(QLabel(label), row_idx, col_idx)
        ab_runtime_form.addWidget(spin, row_idx, col_idx + 1)
    threshold_step = get_gui_float_default("model_library.ab_stop_loss_step")
    threshold_defs = (
        (
            "止损告警升幅",
            "_ab_stop_loss_alert_spin",
            "%",
            get_gui_float_default("model_library.ab_stop_loss_alert_pct"),
        ),
        (
            "止损 FPS 降幅",
            "_ab_stop_loss_fps_spin",
            "%",
            get_gui_float_default("model_library.ab_stop_loss_fps_pct"),
        ),
        (
            "止损命中率降幅",
            "_ab_stop_loss_hit_spin",
            "%",
            get_gui_float_default("model_library.ab_stop_loss_hit_pct"),
        ),
    )
    for index, (label, attr, suffix, value) in enumerate(threshold_defs):
        spin = QDoubleSpinBox()
        spin.setRange(0.0, 1000.0)
        spin.setDecimals(1)
        spin.setSingleStep(threshold_step)
        spin.setValue(value)
        spin.setSuffix(suffix)
        setattr(self, attr, spin)
        ab_runtime_form.addWidget(QLabel(label), 2, index * 2)
        ab_runtime_form.addWidget(spin, 2, index * 2 + 1)
    layout.addLayout(ab_runtime_form)

    ab_action_row = QHBoxLayout()
    self._ab_metrics_btn = secondary_button("写入线上指标")
    self._ab_metrics_btn.clicked.connect(self._on_update_ab_metrics)
    ab_action_row.addWidget(self._ab_metrics_btn)
    self._ab_evaluate_btn = secondary_button("评估止损 / 转正")
    self._ab_evaluate_btn.clicked.connect(self._on_evaluate_ab_experiment)
    ab_action_row.addWidget(self._ab_evaluate_btn)
    self._ab_promote_btn = primary_button("达标转正式发布")
    self._ab_promote_btn.clicked.connect(self._on_promote_ab_experiment)
    ab_action_row.addWidget(self._ab_promote_btn)
    ab_action_row.addStretch()
    layout.addLayout(ab_action_row)

    form = QGridLayout()
    form.setHorizontalSpacing(8)
    form.setVerticalSpacing(8)

    form.addWidget(QLabel("任务类型"), 0, 0)
    self._task_type_edit_combo = QComboBox()
    for label, value in TASK_TYPE_EDIT_OPTIONS:
        self._task_type_edit_combo.addItem(label, userData=value)
    form.addWidget(self._task_type_edit_combo, 0, 1)

    form.addWidget(QLabel("模型标签"), 1, 0)
    self._tags_edit = QLineEdit()
    self._tags_edit.setPlaceholderText("多个标签请用逗号分隔，例如：夜间, 产线, 巡检")
    form.addWidget(self._tags_edit, 1, 1)

    form.addWidget(QLabel("备注说明"), 2, 0)
    self._note_edit = create_log_text_edit(read_only=False)
    self._note_edit.setPlaceholderText("记录这个模型的用途、数据集来源、部署位置或实验结论")
    self._note_edit.setFixedHeight(84)
    form.addWidget(self._note_edit, 2, 1)
    layout.addLayout(form)

    self._save_meta_btn = primary_button("保存标签与备注")
    self._save_meta_btn.clicked.connect(self._on_save_metadata)
    layout.addWidget(self._save_meta_btn)
    return frame


def install_model_library_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui
    page_cls._build_header = _build_header
    page_cls._build_filter_panel = _build_filter_panel
    page_cls._build_summary_row = _build_summary_row
    page_cls._build_support_panel = _build_support_panel
    page_cls._build_result_table = _build_result_table
    page_cls._build_detail_panel = _build_detail_panel


__all__ = [
    "_build_detail_panel",
    "_build_filter_panel",
    "_build_header",
    "_build_result_table",
    "_build_support_panel",
    "_build_summary_row",
    "_build_ui",
    "install_model_library_page_sections",
]
