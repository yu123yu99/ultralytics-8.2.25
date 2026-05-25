"""UI section builder for the multi-site registry page."""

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
    QTableWidget,
    QTextEdit,
    QVBoxLayout,
)



def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(14, 14, 14, 14)
    root.setSpacing(10)

    header = QHBoxLayout()
    title_box = QVBoxLayout()
    title = QLabel("多站点注册表与同步中心")
    title.setObjectName("PageTitle")
    title_box.addWidget(title)
    subtitle = QLabel("管理多个站点项目路径、启停状态与备注，并支持对默认模型、摄像头策略和告警规则做差异预览与一键同步。")
    subtitle.setObjectName("MutedText")
    subtitle.setWordWrap(True)
    title_box.addWidget(subtitle)
    header.addLayout(title_box, 1)

    self._health_filter_combo = QComboBox()
    self._health_filter_combo.addItem("全部站点", "全部站点")
    self._health_filter_combo.addItem("仅健康站点", "仅健康站点")
    self._health_filter_combo.addItem("有风险站点", "有风险站点")
    self._health_filter_combo.addItem("高风险站点", "高风险站点")
    self._health_filter_combo.addItem("停用站点", "停用站点")
    self._health_filter_combo.currentIndexChanged.connect(self._apply_health_filter)
    header.addWidget(self._health_filter_combo)

    self._refresh_btn = QPushButton("刷新中心")
    self._refresh_btn.setObjectName("BtnSecondary")
    self._refresh_btn.clicked.connect(self._refresh_page)
    header.addWidget(self._refresh_btn)

    self._export_btn = QPushButton("导出筛选报告")
    self._export_btn.setObjectName("BtnSecondary")
    self._export_btn.clicked.connect(self._export_sync_report)
    header.addWidget(self._export_btn)

    self._open_btn = QPushButton("打开最近同步报告")
    self._open_btn.setObjectName("BtnSecondary")
    self._open_btn.clicked.connect(self._open_last_report)
    header.addWidget(self._open_btn)
    root.addLayout(header)

    form_card = QFrame()
    form_card.setObjectName("Card")
    form_layout = QGridLayout(form_card)
    form_layout.setContentsMargins(12, 12, 12, 12)
    form_layout.setHorizontalSpacing(10)
    form_layout.setVerticalSpacing(8)

    form_layout.addWidget(QLabel("站点名称"), 0, 0)
    self._site_name_edit = QLineEdit()
    self._site_name_edit.setPlaceholderText("例如：上海一号站点")
    form_layout.addWidget(self._site_name_edit, 0, 1)

    form_layout.addWidget(QLabel("项目路径"), 0, 2)
    self._site_path_edit = QLineEdit()
    self._site_path_edit.setPlaceholderText("请选择站点项目根目录")
    form_layout.addWidget(self._site_path_edit, 0, 3)

    self._browse_btn = QPushButton("浏览")
    self._browse_btn.setObjectName("BtnSecondary")
    self._browse_btn.clicked.connect(self._browse_site_path)
    form_layout.addWidget(self._browse_btn, 0, 4)

    form_layout.addWidget(QLabel("备注"), 1, 0)
    self._site_note_edit = QLineEdit()
    self._site_note_edit.setPlaceholderText("例如：华东生产线 / 夜班现场")
    form_layout.addWidget(self._site_note_edit, 1, 1, 1, 2)

    form_layout.addWidget(QLabel("站点分组"), 1, 3)
    self._site_group_edit = QLineEdit()
    self._site_group_edit.setPlaceholderText("例如：华东 / 华南 / 总部")
    form_layout.addWidget(self._site_group_edit, 1, 4)

    self._add_btn = QPushButton("新增站点")
    self._add_btn.setObjectName("BtnPrimary")
    self._add_btn.clicked.connect(self._add_site)
    form_layout.addWidget(self._add_btn, 2, 3)

    button_row = QHBoxLayout()
    self._update_btn = QPushButton("更新选中")
    self._update_btn.setObjectName("BtnSecondary")
    self._update_btn.clicked.connect(self._update_selected_site)
    button_row.addWidget(self._update_btn)

    self._toggle_btn = QPushButton("启用/停用")
    self._toggle_btn.setObjectName("BtnSecondary")
    self._toggle_btn.clicked.connect(self._toggle_selected_sites)
    button_row.addWidget(self._toggle_btn)

    self._delete_btn = QPushButton("删除选中")
    self._delete_btn.setObjectName("BtnSecondary")
    self._delete_btn.clicked.connect(self._delete_selected_sites)
    button_row.addWidget(self._delete_btn)
    form_layout.addLayout(button_row, 2, 4)
    root.addWidget(form_card)

    self._registry_table = QTableWidget(0, 10)
    self._registry_table.setObjectName("DataTable")
    self._registry_table.setHorizontalHeaderLabels(
        ["站点 ID", "站点名称", "分组", "项目路径", "状态", "备注", "健康状态", "风险", "当前模型", "待处理工单"]
    )
    self._registry_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    self._registry_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    self._registry_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    self._registry_table.setAlternatingRowColors(True)
    self._registry_table.verticalHeader().setVisible(False)
    self._registry_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    self._registry_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
    self._registry_table.itemSelectionChanged.connect(self._on_registry_selection_changed)
    root.addWidget(self._registry_table, 1)

    sync_card = QFrame()
    sync_card.setObjectName("Card")
    sync_layout = QVBoxLayout(sync_card)
    sync_layout.setContentsMargins(12, 12, 12, 12)
    sync_layout.setSpacing(8)

    sync_title = QLabel("配置差异预览与一键同步")
    sync_title.setObjectName("SectionTitle")
    sync_layout.addWidget(sync_title)

    option_row = QHBoxLayout()
    self._sync_default_model_cb = QCheckBox("同步默认模型")
    self._sync_default_model_cb.setChecked(True)
    option_row.addWidget(self._sync_default_model_cb)
    self._sync_camera_policy_cb = QCheckBox("同步摄像头策略")
    self._sync_camera_policy_cb.setChecked(True)
    option_row.addWidget(self._sync_camera_policy_cb)
    self._sync_alert_rule_cb = QCheckBox("同步告警规则")
    self._sync_alert_rule_cb.setChecked(True)
    option_row.addWidget(self._sync_alert_rule_cb)
    option_row.addStretch(1)

    self._preview_btn = QPushButton("生成差异预览")
    self._preview_btn.setObjectName("BtnSecondary")
    self._preview_btn.clicked.connect(self._preview_selected_sites)
    option_row.addWidget(self._preview_btn)

    self._sync_selected_btn = QPushButton("同步到选中站点")
    self._sync_selected_btn.setObjectName("BtnPrimary")
    self._sync_selected_btn.clicked.connect(self._sync_selected_sites)
    option_row.addWidget(self._sync_selected_btn)

    self._sync_all_btn = QPushButton("同步到全部启用站点")
    self._sync_all_btn.setObjectName("BtnSecondary")
    self._sync_all_btn.clicked.connect(self._sync_all_sites)
    option_row.addWidget(self._sync_all_btn)
    sync_layout.addLayout(option_row)

    merge_row = QHBoxLayout()
    merge_row.addWidget(QLabel("基线模板"))
    self._baseline_template_combo = QComboBox()
    self._baseline_template_combo.addItem("自动选择最新基线", "")
    self._baseline_template_combo.currentIndexChanged.connect(self._refresh_detail_text)
    merge_row.addWidget(self._baseline_template_combo)
    self._baseline_name_edit = QLineEdit()
    self._baseline_name_edit.setPlaceholderText("例如：华东基线 / 夜班现场基线")
    merge_row.addWidget(self._baseline_name_edit, 1)
    self._save_baseline_btn = QPushButton("保存当前为基线")
    self._save_baseline_btn.setObjectName("BtnSecondary")
    self._save_baseline_btn.clicked.connect(self._save_baseline_template)
    merge_row.addWidget(self._save_baseline_btn)
    self._three_way_diff_btn = QPushButton("生成三方对比")
    self._three_way_diff_btn.setObjectName("BtnSecondary")
    self._three_way_diff_btn.clicked.connect(self._build_three_way_diff)
    merge_row.addWidget(self._three_way_diff_btn)
    self._three_way_merge_btn = QPushButton("按建议合并到选中站点")
    self._three_way_merge_btn.setObjectName("BtnPrimary")
    self._three_way_merge_btn.clicked.connect(self._apply_three_way_merge)
    merge_row.addWidget(self._three_way_merge_btn)
    sync_layout.addLayout(merge_row)

    self._preview_table = QTableWidget(0, 7)
    self._preview_table.setObjectName("DataTable")
    self._preview_table.setHorizontalHeaderLabels(
        ["站点", "默认模型差异", "摄像头策略差异", "告警规则差异", "健康状态", "上次同步", "建议"]
    )
    self._preview_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    self._preview_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    self._preview_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    self._preview_table.setAlternatingRowColors(True)
    self._preview_table.verticalHeader().setVisible(False)
    self._preview_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    self._preview_table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
    self._preview_table.itemSelectionChanged.connect(self._refresh_detail_text)
    sync_layout.addWidget(self._preview_table, 1)

    self._three_way_table = QTableWidget(0, 5)
    self._three_way_table.setObjectName("DataTable")
    self._three_way_table.setHorizontalHeaderLabels(["站点", "当前 vs 基线", "待发布 vs 基线", "待发布 vs 当前", "合并建议"])
    self._three_way_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    self._three_way_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    self._three_way_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    self._three_way_table.setAlternatingRowColors(True)
    self._three_way_table.verticalHeader().setVisible(False)
    self._three_way_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    self._three_way_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
    self._three_way_table.itemSelectionChanged.connect(self._refresh_detail_text)
    sync_layout.addWidget(self._three_way_table, 1)

    detail_action_row = QHBoxLayout()
    self._merge_default_model_cb = QCheckBox("合并默认模型")
    self._merge_default_model_cb.setChecked(True)
    detail_action_row.addWidget(self._merge_default_model_cb)
    self._select_all_merge_btn = QPushButton("全选差异项")
    self._select_all_merge_btn.setObjectName("BtnSecondary")
    self._select_all_merge_btn.clicked.connect(self._select_all_merge_items)
    detail_action_row.addWidget(self._select_all_merge_btn)
    self._select_safe_merge_btn = QPushButton("仅选安全项")
    self._select_safe_merge_btn.setObjectName("BtnSecondary")
    self._select_safe_merge_btn.clicked.connect(self._select_safe_merge_items)
    detail_action_row.addWidget(self._select_safe_merge_btn)
    detail_action_row.addStretch()
    sync_layout.addLayout(detail_action_row)

    self._camera_diff_table = QTableWidget(0, 6)
    self._camera_diff_table.setObjectName("DataTable")
    self._camera_diff_table.setHorizontalHeaderLabels(["合并", "摄像头", "类型", "基线", "当前站点", "待发布"])
    self._camera_diff_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    self._camera_diff_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    self._camera_diff_table.setAlternatingRowColors(True)
    self._camera_diff_table.verticalHeader().setVisible(False)
    self._camera_diff_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    sync_layout.addWidget(self._camera_diff_table, 1)

    self._rule_diff_table = QTableWidget(0, 6)
    self._rule_diff_table.setObjectName("DataTable")
    self._rule_diff_table.setHorizontalHeaderLabels(["合并", "规则", "类型", "基线", "当前站点", "待发布"])
    self._rule_diff_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    self._rule_diff_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    self._rule_diff_table.setAlternatingRowColors(True)
    self._rule_diff_table.verticalHeader().setVisible(False)
    self._rule_diff_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    sync_layout.addWidget(self._rule_diff_table, 1)
    root.addWidget(sync_card, 1)

    self._detail_text = QTextEdit()
    self._detail_text.setObjectName("CodeDisplay")
    self._detail_text.setReadOnly(True)
    root.addWidget(self._detail_text, 1)

    self._status_lbl = QLabel("等待刷新多站点注册表与同步中心。")
    self._status_lbl.setObjectName("MutedText")
    root.addWidget(self._status_lbl)


def install_multi_site_registry_page_sections(page_cls) -> None:
    page_cls._build_ui = _build_ui


__all__ = ["install_multi_site_registry_page_sections"]
