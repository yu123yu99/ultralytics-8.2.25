"""UI section builders for the ops policy orchestration page."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QVBoxLayout,
)

from yolov8.gui.widgets.ui_components import (
    create_data_table,
    create_log_text_edit,
    primary_button,
    secondary_button,
)
from yolov8.gui.widgets.responsive_layout import ResponsiveFlowLayout


def _action_button(text: str, callback, *, primary: bool = False):
    button = primary_button(text) if primary else secondary_button(text)
    button.clicked.connect(callback)
    return button


def _build_ui(self) -> None:
    root = QVBoxLayout(self)
    root.setContentsMargins(14, 14, 14, 14)
    root.setSpacing(10)

    title_box = QVBoxLayout()
    title = QLabel("运维自动策略编排")
    title.setObjectName("PageTitle")
    title_box.addWidget(title)
    subtitle = QLabel("把收件箱高优先级消息、站点健康预测、批量任务失败和上线观察风险串成规则，自动执行巡检、催办、工单、暂停同步和周报留痕。")
    subtitle.setObjectName("MutedText")
    subtitle.setWordWrap(True)
    title_box.addWidget(subtitle)
    root.addLayout(title_box)
    header = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)

    for text, callback, primary in (
        ("执行策略编排", self._run_orchestration, True),
        ("预演策略编排", self._dry_run_orchestration, False),
        ("模拟命中", self._simulate_orchestration, False),
        ("执行到期排程", self._run_due_schedules, False),
        ("打开最近报告", self._open_last_report, False),
        ("刷新页面", self._refresh_page, False),
    ):
        header.addWidget(_action_button(text, callback, primary=primary))
    root.addLayout(header)

    self._summary_lbl = QLabel("等待执行策略编排。")
    self._summary_lbl.setObjectName("SectionTitle")
    root.addWidget(self._summary_lbl)

    self._build_schedule_panel(root)

    rule_card = QFrame()
    rule_card.setObjectName("Card")
    rule_layout = QVBoxLayout(rule_card)
    rule_layout.setContentsMargins(10, 10, 10, 10)
    rule_title = QLabel("策略规则")
    rule_title.setObjectName("SectionTitle")
    rule_layout.addWidget(rule_title)
    self._rule_table = create_data_table(
        ["策略", "启用", "信号阈值", "健康连续", "批量失败", "冷却", "动作"],
        stretch_all=True,
        accessible_name="策略规则",
    )
    self._rule_table.itemSelectionChanged.connect(self._on_rule_selection_changed)
    rule_layout.addWidget(self._rule_table)
    self._build_rule_editor(rule_layout)
    self._build_flow_panel(rule_layout)
    root.addWidget(rule_card, 1)

    run_card = QFrame()
    run_card.setObjectName("Card")
    run_layout = QVBoxLayout(run_card)
    run_layout.setContentsMargins(10, 10, 10, 10)
    run_title = QLabel("执行记录")
    run_title.setObjectName("SectionTitle")
    run_layout.addWidget(run_title)
    self._run_table = create_data_table(
        ["时间", "策略", "状态", "严重度", "站点", "信号数", "动作数", "摘要"],
        stretch_all=True,
        single_selection=True,
        accessible_name="执行记录",
    )
    self._run_table.itemSelectionChanged.connect(lambda: self._on_table_selection_changed("run"))
    run_layout.addWidget(self._run_table)
    root.addWidget(run_card, 2)

    self._build_dashboard_panel(root)

    self._detail_text = create_log_text_edit(placeholder_text="选择一条策略、排程或执行记录后显示详情")
    root.addWidget(self._detail_text, 1)

    self._status_lbl = QLabel("等待执行策略编排。")
    self._status_lbl.setObjectName("MutedText")
    root.addWidget(self._status_lbl)


def _build_schedule_panel(self, root: QVBoxLayout) -> None:
    card = QFrame()
    card.setObjectName("Card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(10, 10, 10, 10)
    title = QLabel("自动运行与安全恢复")
    title.setObjectName("SectionTitle")
    layout.addWidget(title)

    controls = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)
    self._schedule_enabled_check = QCheckBox("启用定时自动运行")
    self._schedule_enabled_check.setChecked(True)
    self._schedule_dry_run_check = QCheckBox("仅预演不执行动作")
    self._schedule_interval_spin = QSpinBox()
    self._schedule_interval_spin.setRange(1, 1440)
    self._schedule_interval_spin.setValue(30)
    self._schedule_interval_spin.setSuffix(" 分钟")
    self._schedule_max_retries_spin = QSpinBox()
    self._schedule_max_retries_spin.setRange(0, 10)
    self._schedule_max_retries_spin.setValue(2)
    self._schedule_max_retries_spin.setSuffix(" 次")
    self._schedule_backoff_spin = QSpinBox()
    self._schedule_backoff_spin.setRange(1, 240)
    self._schedule_backoff_spin.setValue(5)
    self._schedule_backoff_spin.setSuffix(" 分钟")
    controls.addWidget(self._schedule_enabled_check)
    controls.addWidget(QLabel("运行间隔"))
    controls.addWidget(self._schedule_interval_spin)
    controls.addWidget(QLabel("失败重试"))
    controls.addWidget(self._schedule_max_retries_spin)
    controls.addWidget(QLabel("退避基准"))
    controls.addWidget(self._schedule_backoff_spin)
    controls.addWidget(self._schedule_dry_run_check)
    for text, callback, primary in (
        ("保存自动运行", self._save_schedule, True),
        ("解除选中站点暂停", self._release_selected_site_pause, False),
        ("回滚选中执行", self._rollback_selected_execution, False),
    ):
        controls.addWidget(_action_button(text, callback, primary=primary))
    layout.addLayout(controls)

    self._schedule_table = create_data_table(
        ["排程", "启用", "间隔", "模式", "下次运行", "上次状态", "重试", "退避", "最近错误"],
        stretch_all=True,
        single_selection=True,
        accessible_name="自动运行排程",
    )
    self._schedule_table.itemSelectionChanged.connect(lambda: self._on_table_selection_changed("schedule"))
    layout.addWidget(self._schedule_table)

    digest_title = QLabel("策略日报/周报自动排程")
    digest_title.setObjectName("SectionTitle")
    layout.addWidget(digest_title)

    digest_controls = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)
    self._digest_schedule_enabled_check = QCheckBox("启用报告自动排程")
    self._digest_schedule_enabled_check.setChecked(True)
    self._digest_schedule_auto_deliver_check = QCheckBox("自动投递到消息中心")
    self._digest_schedule_auto_deliver_check.setChecked(True)
    self._digest_period_combo = QComboBox()
    self._digest_period_combo.addItem("日报", "daily")
    self._digest_period_combo.addItem("周报", "weekly")
    self._digest_weekday_combo = QComboBox()
    for index, label in enumerate(("周一", "周二", "周三", "周四", "周五", "周六", "周日")):
        self._digest_weekday_combo.addItem(label, index)
    self._digest_weekday_combo.setEnabled(False)
    self._digest_period_combo.currentIndexChanged.connect(
        lambda _index: self._digest_weekday_combo.setEnabled(self._digest_period_combo.currentData() == "weekly")
    )
    self._digest_hour_spin = QSpinBox()
    self._digest_hour_spin.setRange(0, 23)
    self._digest_hour_spin.setValue(9)
    self._digest_hour_spin.setSuffix(" 时")
    self._digest_minute_spin = QSpinBox()
    self._digest_minute_spin.setRange(0, 59)
    self._digest_minute_spin.setValue(0)
    self._digest_minute_spin.setSuffix(" 分")
    self._digest_template_combo = QComboBox()
    self._digest_template_combo.addItem("不使用模板", "")
    self._digest_template_combo.currentIndexChanged.connect(self._apply_digest_template_from_combo)
    self._digest_template_name_edit = QLineEdit()
    self._digest_template_name_edit.setPlaceholderText("模板名称，例如 华东高风险摘要")
    self._digest_delivery_scope_combo = QComboBox()
    self._digest_delivery_scope_combo.addItem("全部站点", "all")
    self._digest_delivery_scope_combo.addItem("站点组", "site_group")
    self._digest_delivery_scope_combo.addItem("指定站点", "selected")
    self._digest_delivery_sites_edit = QLineEdit()
    self._digest_delivery_sites_edit.setPlaceholderText("站点组名称，或站点 ID/名称；多个站点用逗号、顿号或空格分隔")
    self._digest_message_overview_check = QCheckBox("总览")
    self._digest_message_overview_check.setChecked(True)
    self._digest_message_high_risk_check = QCheckBox("高风险摘要")
    self._digest_message_benefit_check = QCheckBox("收益变化")
    self._digest_schedule_auto_deliver_check.toggled.connect(self._sync_digest_delivery_controls)
    self._digest_delivery_scope_combo.currentIndexChanged.connect(self._sync_digest_delivery_controls)
    digest_controls.addWidget(self._digest_schedule_enabled_check)
    digest_controls.addWidget(QLabel("周期"))
    digest_controls.addWidget(self._digest_period_combo)
    digest_controls.addWidget(QLabel("周计划日"))
    digest_controls.addWidget(self._digest_weekday_combo)
    digest_controls.addWidget(QLabel("时间"))
    digest_controls.addWidget(self._digest_hour_spin)
    digest_controls.addWidget(self._digest_minute_spin)
    digest_controls.addWidget(self._digest_schedule_auto_deliver_check)
    digest_controls.addWidget(QLabel("投递模板"))
    digest_controls.addWidget(self._digest_template_combo)
    digest_controls.addWidget(self._digest_template_name_edit)
    digest_controls.addWidget(QLabel("投递范围"))
    digest_controls.addWidget(self._digest_delivery_scope_combo)
    digest_controls.addWidget(self._digest_delivery_sites_edit, 1)
    digest_controls.addWidget(self._digest_message_overview_check)
    digest_controls.addWidget(self._digest_message_high_risk_check)
    digest_controls.addWidget(self._digest_message_benefit_check)
    for text, callback, primary in (
        ("保存投递模板", self._save_digest_delivery_template, False),
        ("保存报告排程", self._save_digest_schedule, True),
        ("立即执行报告排程", self._run_due_digest_schedules, False),
    ):
        digest_controls.addWidget(_action_button(text, callback, primary=primary))
    layout.addLayout(digest_controls)

    self._digest_schedule_table = create_data_table(
        ["排程", "周期", "时间", "启用", "自动投递", "投递模板", "投递站点", "消息类型", "下次运行", "上次状态", "上次投递"],
        stretch_all=True,
        single_selection=True,
        accessible_name="策略日报周报自动排程",
    )
    self._digest_schedule_table.itemSelectionChanged.connect(self._on_digest_schedule_selection_changed)
    layout.addWidget(self._digest_schedule_table)
    self._sync_digest_delivery_controls()
    root.addWidget(card, 1)


def _build_dashboard_panel(self, root: QVBoxLayout) -> None:
    card = QFrame()
    card.setObjectName("Card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(10, 10, 10, 10)
    title = QLabel("预演、报告、影响与趋势看板")
    title.setObjectName("SectionTitle")
    layout.addWidget(title)

    actions = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)
    for text, callback, primary in (
        ("审批前预演", self._preview_for_approval, True),
        ("预演转审批", self._create_approval_from_preview, False),
        ("审批通过并执行", self._approve_selected_approval, False),
        ("驳回审批", self._reject_selected_approval, False),
        ("生成策略日报", lambda _checked=False: self._generate_policy_digest("daily"), False),
        ("生成策略周报", lambda _checked=False: self._generate_policy_digest("weekly"), False),
        ("刷新影响分析", self._refresh_impact_analysis, False),
        ("刷新效果排行榜", self._refresh_page, False),
    ):
        actions.addWidget(_action_button(text, callback, primary=primary))
    layout.addLayout(actions)

    approval_form = QHBoxLayout()
    self._approval_note_edit = QLineEdit()
    self._approval_note_edit.setPlaceholderText("审批备注：例如先执行巡检，再落地策略动作")
    self._approval_conclusion_edit = QLineEdit()
    self._approval_conclusion_edit.setPlaceholderText("审批结论：例如同意执行 / 建议观察 / 先人工复核")
    approval_form.addWidget(self._approval_note_edit, 1)
    approval_form.addWidget(self._approval_conclusion_edit, 1)
    layout.addLayout(approval_form)

    top_tables = QHBoxLayout()
    self._simulation_table = create_data_table(
        ["策略", "站点", "结果", "信号", "摘要"],
        stretch_all=True,
        single_selection=True,
        accessible_name="策略预演结果",
    )
    self._approval_preview_table = create_data_table(
        ["时间", "策略", "站点", "建议审批", "阻断"],
        stretch_all=True,
        single_selection=True,
        accessible_name="审批前预演",
    )
    self._approval_table = create_data_table(
        ["时间", "策略", "站点", "状态", "执行留痕"],
        stretch_all=True,
        single_selection=True,
        accessible_name="策略审批记录",
    )
    for table in (self._simulation_table, self._approval_preview_table, self._approval_table):
        top_tables.addWidget(table)
    self._simulation_table.itemSelectionChanged.connect(lambda: self._on_table_selection_changed("simulation"))
    self._approval_preview_table.itemSelectionChanged.connect(lambda: self._on_table_selection_changed("approval_preview"))
    self._approval_table.itemSelectionChanged.connect(lambda: self._on_table_selection_changed("approval"))
    self._approval_preview_table.itemDoubleClicked.connect(lambda _item: self._open_last_report())
    self._approval_table.itemDoubleClicked.connect(lambda _item: self._open_last_report())
    layout.addLayout(top_tables)

    middle_tables = QHBoxLayout()
    self._digest_table = create_data_table(
        ["时间", "周期", "命中", "高风险", "节省"],
        stretch_all=True,
        single_selection=True,
        accessible_name="策略摘要报告",
    )
    self._rule_leaderboard_table = create_data_table(
        ["策略", "命中率", "失败率", "近 7 天收益", "近 30 天收益", "7 天变化", "回滚", "高风险"],
        stretch_all=True,
        single_selection=True,
        accessible_name="策略效果排行榜",
    )
    self._site_leaderboard_table = create_data_table(
        ["站点", "命中率", "失败率", "近 7 天收益", "近 30 天收益", "7 天变化", "回滚", "高风险"],
        stretch_all=True,
        single_selection=True,
        accessible_name="站点效果排行榜",
    )
    for table in (self._digest_table, self._rule_leaderboard_table, self._site_leaderboard_table):
        middle_tables.addWidget(table)
    self._digest_table.itemSelectionChanged.connect(lambda: self._on_table_selection_changed("digest"))
    self._rule_leaderboard_table.itemSelectionChanged.connect(lambda: self._on_table_selection_changed("leaderboard_rule"))
    self._site_leaderboard_table.itemSelectionChanged.connect(lambda: self._on_table_selection_changed("leaderboard_site"))
    self._digest_table.itemDoubleClicked.connect(lambda _item: self._open_last_report())
    layout.addLayout(middle_tables)

    bottom_tables = QHBoxLayout()
    self._rollback_table = create_data_table(
        ["时间", "类型", "状态", "站点", "摘要"],
        stretch_all=True,
        single_selection=True,
        accessible_name="策略回滚记录",
    )
    self._trend_table = create_data_table(
        ["日期", "总数", "执行", "预演", "高风险", "回滚"],
        stretch_all=True,
        single_selection=True,
        accessible_name="策略趋势",
    )
    self._impact_table = create_data_table(
        ["时间", "执行", "高风险", "节省", "风险下降"],
        stretch_all=True,
        single_selection=True,
        accessible_name="策略影响分析",
    )
    for table in (self._rollback_table, self._trend_table, self._impact_table):
        bottom_tables.addWidget(table)
    self._rollback_table.itemSelectionChanged.connect(lambda: self._on_table_selection_changed("rollback"))
    self._trend_table.itemSelectionChanged.connect(lambda: self._on_table_selection_changed("trend"))
    self._impact_table.itemSelectionChanged.connect(lambda: self._on_table_selection_changed("impact"))
    self._run_table.itemDoubleClicked.connect(lambda _item: self._open_last_report())
    self._impact_table.itemDoubleClicked.connect(lambda _item: self._open_last_report())
    layout.addLayout(bottom_tables)
    root.addWidget(card, 2)


def _build_rule_editor(self, parent_layout: QVBoxLayout) -> None:
    editor = QFrame()
    editor.setObjectName("SubCard")
    layout = QGridLayout(editor)
    layout.setContentsMargins(8, 8, 8, 8)
    layout.setHorizontalSpacing(8)
    layout.setVerticalSpacing(6)

    self._rule_name_edit = QLineEdit()
    self._rule_name_edit.setPlaceholderText("例如：高风险站点自动编排")
    self._rule_desc_edit = QLineEdit()
    self._rule_desc_edit.setPlaceholderText("写清楚触发条件和处置目标")
    self._rule_enabled_check = QCheckBox("启用策略")
    self._rule_enabled_check.setChecked(True)
    self._min_signal_spin = QSpinBox()
    self._min_signal_spin.setRange(1, 10)
    self._min_signal_spin.setValue(2)
    self._health_chain_spin = QSpinBox()
    self._health_chain_spin.setRange(1, 20)
    self._health_chain_spin.setValue(2)
    self._batch_failed_spin = QSpinBox()
    self._batch_failed_spin.setRange(1, 100)
    self._batch_failed_spin.setValue(1)
    self._cooldown_spin = QSpinBox()
    self._cooldown_spin.setRange(1, 1440)
    self._cooldown_spin.setValue(60)
    self._cooldown_spin.setSuffix(" 分钟")
    self._sources_edit = QLineEdit("收件箱、健康预测、批量任务失败、上线观察")
    self._actions_edit = QLineEdit("生成巡检任务、暂停站点同步、催办收件箱、生成处置工单、记录周报备注")
    self._keywords_edit = QLineEdit("建议回滚、建议降级、高风险、回滚、告警上升")
    self._note_edit = QLineEdit()
    self._note_edit.setPlaceholderText("可选：策略备注")

    fields = [
        ("策略名称", self._rule_name_edit),
        ("策略说明", self._rule_desc_edit),
        ("启用状态", self._rule_enabled_check),
        ("信号阈值", self._min_signal_spin),
        ("健康连续", self._health_chain_spin),
        ("批量失败阈值", self._batch_failed_spin),
        ("冷却时间", self._cooldown_spin),
        ("信号来源", self._sources_edit),
        ("执行动作", self._actions_edit),
        ("观察关键词", self._keywords_edit),
        ("备注", self._note_edit),
    ]
    for row, (label, widget) in enumerate(fields):
        layout.addWidget(QLabel(label), row, 0)
        layout.addWidget(widget, row, 1)

    button_row = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)
    for text, callback, primary in (
        ("保存当前策略", self._save_current_rule, True),
        ("另存为新策略", self._save_as_new_rule, False),
        ("从选中策略载入", self._reload_selected_rule, False),
        ("刷新流程预演", self._refresh_flow_snapshot, False),
    ):
        button_row.addWidget(_action_button(text, callback, primary=primary))
    layout.addLayout(button_row, len(fields), 1)
    parent_layout.addWidget(editor)


def _build_flow_panel(self, parent_layout: QVBoxLayout) -> None:
    card = QFrame()
    card.setObjectName("SubCard")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(8, 8, 8, 8)
    layout.setSpacing(6)

    title = QLabel("策略可视化流程")
    title.setObjectName("SectionTitle")
    layout.addWidget(title)

    self._flow_summary_lbl = QLabel("请选择策略后生成流程预演。")
    self._flow_summary_lbl.setObjectName("MutedText")
    self._flow_summary_lbl.setWordWrap(True)
    layout.addWidget(self._flow_summary_lbl)

    template_row = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)
    template_row.addWidget(QLabel("流程模板"))
    self._flow_template_combo = QComboBox()
    self._flow_template_combo.addItem("不使用模板", "")
    self._flow_template_combo.currentIndexChanged.connect(self._on_flow_template_changed)
    template_row.addWidget(self._flow_template_combo)
    self._flow_template_name_edit = QLineEdit()
    self._flow_template_name_edit.setPlaceholderText("例如：夜班高风险编排 / 摄像头巡检流程")
    template_row.addWidget(self._flow_template_name_edit, 1)
    for text, callback, primary in (
        ("保存当前模板", self._save_flow_template, True),
        ("删除模板", self._delete_flow_template, False),
        ("重置视图", self._reset_flow_template_view, False),
    ):
        template_row.addWidget(_action_button(text, callback, primary=primary))
    layout.insertLayout(1, template_row)

    flow_hint = QLabel("支持直接拖拽调整节点顺序，并勾选启停节点；保存模板后可在不同策略间复用。")
    flow_hint.setObjectName("MutedText")
    flow_hint.setWordWrap(True)
    layout.insertWidget(3, flow_hint)

    self._flow_table = create_data_table(
        ["启用", "阶段", "节点", "状态", "说明"],
        stretch_all=True,
        single_selection=True,
        accessible_name="策略可视化流程",
    )
    self._flow_table.setDragEnabled(True)
    self._flow_table.setAcceptDrops(True)
    self._flow_table.setDropIndicatorShown(True)
    self._flow_table.setDragDropOverwriteMode(False)
    self._flow_table.setDefaultDropAction(Qt.DropAction.MoveAction)
    self._flow_table.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
    layout.addWidget(self._flow_table)
    parent_layout.addWidget(card)



_SECTION_METHODS = (
    "_build_ui",
    "_build_schedule_panel",
    "_build_dashboard_panel",
    "_build_rule_editor",
    "_build_flow_panel",
)


def install_ops_policy_orchestration_sections(page_cls) -> None:
    for name in _SECTION_METHODS:
        setattr(page_cls, name, globals()[name])


__all__ = ["install_ops_policy_orchestration_sections"]
