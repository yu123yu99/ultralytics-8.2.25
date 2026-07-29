#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core UI sections extracted from DatasetPage."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSizePolicy,
    QStyle,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from yolov8.data.dataset_ingest_config import DatasetIngestSettings
from yolov8.gui.widgets.ui_components import (
    BatchActionBar,
    create_data_table,
    create_log_text_edit,
    muted_label,
    secondary_button as _shared_secondary_button,
    section_title,
    workflow_step_button,
)





def _lbl(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("FormLabel")
    return label


def _path_label(text: str = "未选择") -> QLabel:
    label = QLabel(text)
    label.setObjectName("MutedText")
    label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
    return label


def _secondary_button(text: str, width: int) -> QPushButton:
    return _shared_secondary_button(text, width=width)


def _build_ui(self) -> None:
    self.setObjectName("CentralWidget")
    root = QVBoxLayout(self)
    root.setContentsMargins(14, 14, 14, 14)
    root.setSpacing(10)

    title = QLabel("数据集管理")
    title.setObjectName("CardTitleAccent")
    root.addWidget(title)

    tabs = QTabWidget()
    self._dataset_tabs = tabs
    self._dataset_tab_ids = []
    tabs.setObjectName("DatasetPageTabs")

    def add_tab(widget: QWidget, label: str, tab_id: str) -> None:
        widget.setProperty("datasetTabPage", True)
        self._dataset_tab_ids.append(tab_id)
        tabs.addTab(widget, label)

    add_tab(self._build_workflow_tab(), "工作流引导", "workflow")
    add_tab(self._build_quality_tab(), "质量检查", "quality")
    add_tab(self._build_quality_rank_tab(), "质量排行榜", "quality_rank")
    add_tab(self._build_augment_tab(), "数据增强", "augment")
    add_tab(self._build_convert_tab(), "格式转换", "convert")
    add_tab(self._build_factory_tab(), "数据集生成", "factory")
    add_tab(self._build_generic_dataset_tab(), "通用数据集", "generic_dataset")
    add_tab(self._build_industrial_experiment_tab(), "工业缺陷实验", "industrial_experiment")
    add_tab(self._build_traffic_intersection_tab(), "交通路口源", "traffic_intersection")
    add_tab(self._build_reorder_tab(), "类别重排", "reorder")
    add_tab(self._build_autolabel_tab(), "自动标注", "autolabel")

    from yolov8.gui.widgets.manual_annotation_tab import ManualAnnotationTab

    add_tab(ManualAnnotationTab(parent=self), "手工标注", "manual_annotation")
    add_tab(self._build_analysis_tab(), "数据集分析", "analysis")
    add_tab(self._build_viewer_tab(), "可视化浏览", "viewer")
    add_tab(self._build_splitmerge_tab(), "切分合并", "split_merge")
    add_tab(self._build_dedup_tab(), "重复清理", "dedup")
    add_tab(self._build_cluster_tab(), "特征聚类", "cluster")
    add_tab(self._build_poisson_tab(), "背景融合", "poisson")
    add_tab(self._build_pseudo_label_tab(), "伪标注蒸馏", "pseudo_label")
    add_tab(self._build_drift_tracker_tab(), "漂移预警", "drift_tracker")
    add_tab(self._build_version_ingest_tab(), "格式接管与版本池", "version_ingest")
    add_tab(self._build_label_cleaner_tab(), "智能洗标", "label_cleaner")
    add_tab(self._build_remote_sync_tab(), "集群云同步", "remote_sync")
    add_tab(self._build_advanced_analytics_tab(), "高级分析", "advanced_analytics")
    add_tab(self._build_blend_tab(), "数据集混合", "dataset_mix")
    root.addWidget(tabs, 1)


def _build_workflow_tab(self) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(12)
    layout.setContentsMargins(10, 10, 10, 10)

    layout.addWidget(section_title("数据集 & AI 工作流", parent=widget))
    layout.addWidget(
        muted_label(
            "按真实使用顺序串起数据集管理、数据飞轮、困难样本复核和 BI 仪表盘。"
            "这不是合并功能，而是让下一步更清楚。",
            word_wrap=True,
            parent=widget,
        )
    )

    steps = (
        ("1. 数据集管理", "质量检查、格式转换、版本快照", "quality"),
        ("2. 数据飞轮", "线上样本回流、闭环再训练", "flywheel"),
        ("3. 复核工作站", "困难样本审核与修正", "hard_review"),
        ("4. BI 仪表盘", "数据资产、趋势与运营视角", "bi_dashboard"),
    )
    grid = QHBoxLayout()
    grid.setSpacing(10)
    for title, subtitle, target in steps:
        button = workflow_step_button(title, subtitle, parent=widget)
        button.clicked.connect(lambda _checked=False, page_id=target: self._open_workflow_target(page_id))
        grid.addWidget(button, 1)
    layout.addLayout(grid)

    hint = muted_label(
        "建议顺序：先完成数据质量治理，再把新样本进入飞轮；复核后用 BI 看整体收益。",
        word_wrap=True,
        parent=widget,
    )
    layout.addWidget(hint)
    layout.addStretch(1)
    return widget


def _open_workflow_target(self, page_id: str) -> None:
    tab_ids = list(getattr(self, "_dataset_tab_ids", []))
    tabs = getattr(self, "_dataset_tabs", None)
    if tabs is not None and page_id in tab_ids:
        tabs.setCurrentIndex(tab_ids.index(page_id))
        return

    self._last_workflow_target = page_id
    window = self.window()
    nav_bar = getattr(window, "nav_bar", None)
    if nav_bar is not None and hasattr(nav_bar, "set_page"):
        nav_bar.set_page(page_id)


def _build_quality_tab(self) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(8)

    image_row = QHBoxLayout()
    image_row.addWidget(self._lbl("图像目录:"))
    self._q_img_lbl = _path_label()
    image_row.addWidget(self._q_img_lbl, 1)
    image_button = _secondary_button("浏览", 56)
    image_button.clicked.connect(
        lambda: self._pick_images_dir(
            self._q_img_lbl,
            "_q_img_path",
            self._q_lbl_lbl,
            "_q_lbl_path",
        )
    )
    image_row.addWidget(image_button)
    layout.addLayout(image_row)

    label_row = QHBoxLayout()
    label_row.addWidget(self._lbl("标签目录:"))
    self._q_lbl_lbl = _path_label()
    label_row.addWidget(self._q_lbl_lbl, 1)
    label_button = _secondary_button("浏览", 56)
    label_button.clicked.connect(lambda: self._pick_dir(self._q_lbl_lbl, "_q_lbl_path"))
    label_row.addWidget(label_button)
    layout.addLayout(label_row)

    self._q_btn = QPushButton("开始质量检查")
    self._q_btn.setObjectName("BtnPrimary")
    self._q_btn.setFixedWidth(150)
    self._q_btn.clicked.connect(self._on_quality_run)
    layout.addWidget(self._q_btn)

    self._q_log = create_log_text_edit()
    layout.addWidget(self._q_log, 1)

    self._q_score_lbl = QLabel("评分: -")
    self._q_score_lbl.setObjectName("QualityScoreLabel")
    layout.addWidget(self._q_score_lbl)
    return widget


def _build_quality_rank_tab(self) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(8)

    top_row = QHBoxLayout()
    title = QLabel("数据集质量排行榜")
    title.setObjectName("SectionTitleBold")
    top_row.addWidget(title)
    top_row.addStretch()

    self._q_rank_refresh_btn = QPushButton("刷新排行榜")
    self._q_rank_refresh_btn.setObjectName("BtnPrimary")
    self._q_rank_refresh_btn.setFixedWidth(110)
    self._q_rank_refresh_btn.clicked.connect(self._refresh_quality_rankings)
    top_row.addWidget(self._q_rank_refresh_btn)

    self._q_rank_open_btn = QPushButton("打开排行榜文件")
    self._q_rank_open_btn.setObjectName("BtnSecondary")
    self._q_rank_open_btn.setFixedWidth(130)
    self._q_rank_open_btn.clicked.connect(self._open_quality_leaderboard_file)
    top_row.addWidget(self._q_rank_open_btn)
    self._q_snapshot_btn = QPushButton("记录版本快照")
    self._q_snapshot_btn.setObjectName("BtnSecondary")
    self._q_snapshot_btn.setFixedWidth(110)
    self._q_snapshot_btn.clicked.connect(self._on_capture_quality_snapshot)
    top_row.addWidget(self._q_snapshot_btn)
    self._q_snapshot_diff_btn = QPushButton("对比最近两版")
    self._q_snapshot_diff_btn.setObjectName("BtnSecondary")
    self._q_snapshot_diff_btn.setFixedWidth(120)
    self._q_snapshot_diff_btn.clicked.connect(self._on_compare_latest_snapshot)
    top_row.addWidget(self._q_snapshot_diff_btn)
    self._q_governance_btn = QPushButton("生成治理任务")
    self._q_governance_btn.setObjectName("BtnPrimary")
    self._q_governance_btn.setFixedWidth(120)
    self._q_governance_btn.clicked.connect(self._on_create_governance_tasks)
    top_row.addWidget(self._q_governance_btn)
    layout.addLayout(top_row)

    hint = QLabel("质量检查完成后会自动进入排行榜，便于比较不同数据集的样本数、类别分布、坏图、空标签、越界标签和长尾类别。")
    hint.setObjectName("MutedText")
    hint.setWordWrap(True)
    layout.addWidget(hint)
    self._q_snapshot_status = QLabel("尚未记录数据集版本快照")
    self._q_snapshot_status.setObjectName("MutedText")
    layout.addWidget(self._q_snapshot_status)

    self._q_rank_table = create_data_table(
        [
            "排名",
            "数据集",
            "评分",
            "样本数",
            "类别数",
            "坏图",
            "空标签",
            "越界标签",
            "长尾类别",
            "错误",
            "警告",
            "检查时间",
        ],
        stretch_column=1,
        sorting=True,
    )
    self._q_rank_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    self._q_rank_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    self._q_rank_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    self._q_rank_table.itemSelectionChanged.connect(self._on_quality_rank_selection_changed)
    layout.addWidget(self._q_rank_table, 2)

    self._q_rank_batch_bar = BatchActionBar(
        (
            ("记录版本快照", self._on_capture_quality_snapshot, "secondary"),
            ("生成治理任务", self._on_create_governance_tasks, "primary"),
        )
    )
    layout.addWidget(self._q_rank_batch_bar)

    self._q_rank_detail = create_log_text_edit()
    self._q_rank_detail.setPlaceholderText("选择一条数据集记录后，这里会显示类别分布、历史趋势和中文修复建议。")
    layout.addWidget(self._q_rank_detail, 1)

    governance_row = QHBoxLayout()
    governance_title = QLabel("数据治理任务看板")
    governance_title.setObjectName("SectionTitleNormalBold")
    governance_row.addWidget(governance_title)
    governance_row.addStretch()
    self._governance_status_combo = QComboBox()
    self._governance_status_combo.addItems(["待处理", "处理中", "已完成", "已忽略"])
    self._governance_status_combo.setFixedWidth(100)
    governance_row.addWidget(self._governance_status_combo)
    self._governance_update_btn = QPushButton("更新状态")
    self._governance_update_btn.setObjectName("BtnSecondary")
    self._governance_update_btn.clicked.connect(self._on_update_governance_status)
    governance_row.addWidget(self._governance_update_btn)
    self._governance_refresh_btn = QPushButton("刷新看板")
    self._governance_refresh_btn.setObjectName("BtnSecondary")
    self._governance_refresh_btn.clicked.connect(self._refresh_governance_board)
    governance_row.addWidget(self._governance_refresh_btn)
    layout.addLayout(governance_row)

    self._governance_table = create_data_table(
        ["任务ID", "数据集", "类型", "优先级", "状态", "更新时间", "建议"],
        stretch_column=6,
    )
    self._governance_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    self._governance_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    self._governance_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    layout.addWidget(self._governance_table, 1)

    self._q_rank_status = QLabel("排行榜尚未刷新")
    self._q_rank_status.setObjectName("MutedText")
    layout.addWidget(self._q_rank_status)

    self._quality_rank_records = []
    self._refresh_quality_rankings()
    self._refresh_governance_board()
    return widget


def _build_convert_tab(self) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(8)

    format_row = QHBoxLayout()
    format_row.addWidget(self._lbl("转换格式:"))
    self._fmt_combo = QComboBox()
    self._fmt_combo.addItems(["COCO->YOLO", "VOC->YOLO"])
    self._fmt_combo.setFixedWidth(130)
    format_row.addWidget(self._fmt_combo)
    format_row.addStretch()
    layout.addLayout(format_row)

    source_row = QHBoxLayout()
    source_row.addWidget(self._lbl("源文件/目录:"))
    self._c_src_lbl = _path_label("COCO: JSON 文件 / VOC: XML 目录")
    source_row.addWidget(self._c_src_lbl, 1)
    file_button = _secondary_button("文件", 52)
    file_button.clicked.connect(self._pick_convert_file)
    dir_button = _secondary_button("目录", 52)
    dir_button.clicked.connect(self._pick_convert_dir)
    source_row.addWidget(file_button)
    source_row.addWidget(dir_button)
    layout.addLayout(source_row)

    output_row = QHBoxLayout()
    output_row.addWidget(self._lbl("输出目录:"))
    self._c_out_lbl = _path_label()
    output_row.addWidget(self._c_out_lbl, 1)
    output_button = _secondary_button("浏览", 56)
    output_button.clicked.connect(lambda: self._pick_dir(self._c_out_lbl, "_c_out_path"))
    output_row.addWidget(output_button)
    layout.addLayout(output_row)

    action_row = QHBoxLayout()
    self._c_cancel_btn = QPushButton("取消")
    self._c_cancel_btn.setObjectName("BtnSecondary")
    self._c_cancel_btn.setIcon(
        self._c_cancel_btn.style().standardIcon(QStyle.StandardPixmap.SP_MediaStop)
    )
    self._c_cancel_btn.setFixedWidth(90)
    self._c_cancel_btn.setEnabled(False)
    self._c_cancel_btn.clicked.connect(self._on_convert_cancel)
    action_row.addWidget(self._c_cancel_btn)
    self._c_btn = QPushButton("开始转换")
    self._c_btn.setObjectName("BtnPrimary")
    self._c_btn.setFixedWidth(110)
    self._c_btn.clicked.connect(self._on_convert_run)
    action_row.addWidget(self._c_btn)
    self._c_overwrite = QCheckBox("允许替换已存在的转换产物")
    self._c_overwrite.setChecked(DatasetIngestSettings.from_config().overwrite)
    action_row.addWidget(self._c_overwrite)
    action_row.addStretch()
    layout.addLayout(action_row)

    self._c_log = create_log_text_edit()
    layout.addWidget(self._c_log, 1)
    return widget


def _build_factory_tab(self) -> QWidget:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setSpacing(10)
    layout.setContentsMargins(10, 10, 10, 10)

    hint = QLabel(
        "以下生成器会从 scripts/ 目录扫描 DATASET_META。"
        "点击“打开数据集工厂”后可配置参数并生成 YOLO 数据集。"
    )
    hint.setWordWrap(True)
    hint.setObjectName("MutedText")
    layout.addWidget(hint)

    self._factory_list = QListWidget()
    self._factory_list.setObjectName("FactoryListWidget")
    self._factory_list.setMaximumHeight(200)
    self._refresh_factory_list()
    layout.addWidget(self._factory_list)

    button_row = QHBoxLayout()
    refresh_button = _secondary_button("刷新列表", 100)
    refresh_button.clicked.connect(self._refresh_factory_list)
    button_row.addWidget(refresh_button)
    button_row.addStretch()

    open_button = QPushButton("打开数据集工厂")
    open_button.setObjectName("BtnPrimary")
    open_button.setCursor(Qt.CursorShape.PointingHandCursor)
    open_button.clicked.connect(self._on_open_factory)
    button_row.addWidget(open_button)
    layout.addLayout(button_row)
    layout.addStretch()
    return widget


def install_dataset_page_sections(page_cls) -> None:
    page_cls._lbl = staticmethod(_lbl)
    page_cls._build_ui = _build_ui
    page_cls._build_workflow_tab = _build_workflow_tab
    page_cls._build_quality_tab = _build_quality_tab
    page_cls._build_quality_rank_tab = _build_quality_rank_tab
    page_cls._build_convert_tab = _build_convert_tab
    page_cls._build_factory_tab = _build_factory_tab
    page_cls._open_workflow_target = _open_workflow_target


__all__ = [
    "_build_convert_tab",
    "_build_factory_tab",
    "_build_quality_rank_tab",
    "_build_quality_tab",
    "_build_workflow_tab",
    "_build_ui",
    "_lbl",
    "_open_workflow_target",
    "install_dataset_page_sections",
]
