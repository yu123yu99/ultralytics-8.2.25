#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""策略投递模板运营中心页面。"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.ui_components import set_table_empty_state
from yolov8.utils.ops_feature_hub import (
    build_ops_policy_digest_template_effects,
    copy_ops_policy_digest_delivery_template,
    delete_ops_policy_digest_delivery_template,
    detect_ops_policy_conflicts,
    list_multi_site_registry_groups,
    query_ops_policy_digest_delivery_templates,
    run_field_delivery_wizard,
    run_ops_policy_inspection_drill,
    set_ops_policy_digest_delivery_template_enabled,
)


_MESSAGE_TYPE_LABELS = {
    "overview": "总览",
    "high_risk": "高风险摘要",
    "benefit": "收益变化",
}


def _value(obj, key: str, default=""):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _scope_label(scope: str) -> str:
    return {
        "all": "全部站点",
        "site_group": "站点组",
        "selected": "指定站点",
    }.get(str(scope or ""), str(scope or "未设置"))


def _message_type_text(values: list[str] | tuple[str, ...] | None) -> str:
    return "、".join(_MESSAGE_TYPE_LABELS.get(str(item), str(item)) for item in list(values or [])) or "未设置"


class OpsPolicyDeliveryCenterPage(QWidget):
    """管理策略投递模板、效果追踪、冲突检测、巡检演练和现场交付向导。"""

    def __init__(self, parent=None, project_root: Path | None = None) -> None:
        super().__init__(parent)
        self._project_root = Path(project_root).resolve() if project_root else None
        self._templates = []
        self._effects = []
        self._conflicts = []
        self._last_drill = None
        self._last_wizard = None
        self._last_open_path = ""
        self._navigation_context: dict = {}
        self._build_ui()
        self._refresh_page()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("策略运营中心")
        title.setObjectName("PageTitle")
        title_box.addWidget(title)
        subtitle = QLabel("集中管理策略投递模板台账、投递效果、规则冲突、一键巡检演练和现场交付向导。")
        subtitle.setObjectName("MutedText")
        subtitle.setWordWrap(True)
        title_box.addWidget(subtitle)
        header.addLayout(title_box, 1)

        for text, callback, primary in (
            ("刷新中心", self._refresh_page, False),
            ("冲突检测", self._run_conflict_detection, False),
            ("一键巡检演练", self._run_drill, True),
            ("生成交付向导", self._run_wizard, False),
            ("打开最近报告", self._open_last_report, False),
        ):
            btn = QPushButton(text)
            btn.setObjectName("BtnPrimary" if primary else "BtnSecondary")
            btn.clicked.connect(callback)
            header.addWidget(btn)
        root.addLayout(header)

        filter_card = QFrame()
        filter_card.setObjectName("Card")
        filter_layout = QGridLayout(filter_card)
        filter_layout.setContentsMargins(10, 10, 10, 10)
        filter_layout.setHorizontalSpacing(8)
        filter_layout.addWidget(QLabel("关键字"), 0, 0)
        self._keyword_edit = QLineEdit()
        self._keyword_edit.setPlaceholderText("搜索模板名称、站点、备注")
        self._keyword_edit.textChanged.connect(self._refresh_templates)
        filter_layout.addWidget(self._keyword_edit, 0, 1)
        filter_layout.addWidget(QLabel("站点组"), 0, 2)
        self._group_combo = QComboBox()
        self._group_combo.setEditable(True)
        self._group_combo.currentTextChanged.connect(self._refresh_templates)
        filter_layout.addWidget(self._group_combo, 0, 3)
        filter_layout.addWidget(QLabel("消息类型"), 0, 4)
        self._message_type_combo = QComboBox()
        self._message_type_combo.addItem("全部类型", "all")
        self._message_type_combo.addItem("总览", "overview")
        self._message_type_combo.addItem("高风险摘要", "high_risk")
        self._message_type_combo.addItem("收益变化", "benefit")
        self._message_type_combo.currentIndexChanged.connect(self._refresh_templates)
        filter_layout.addWidget(self._message_type_combo, 0, 5)
        root.addWidget(filter_card)

        self._summary_lbl = QLabel("等待刷新策略运营数据。")
        self._summary_lbl.setObjectName("SectionTitle")
        root.addWidget(self._summary_lbl)

        template_card = QFrame()
        template_card.setObjectName("Card")
        template_layout = QVBoxLayout(template_card)
        template_layout.setContentsMargins(10, 10, 10, 10)
        template_header = QHBoxLayout()
        template_title = QLabel("策略投递模板台账")
        template_title.setObjectName("SectionTitle")
        template_header.addWidget(template_title, 1)
        for text, callback in (
            ("复制模板", self._copy_selected_template),
            ("启用/禁用模板", self._toggle_selected_template),
            ("删除模板", self._delete_selected_template),
        ):
            btn = QPushButton(text)
            btn.setObjectName("BtnSecondary")
            btn.clicked.connect(callback)
            template_header.addWidget(btn)
        template_layout.addLayout(template_header)
        self._template_table = QTableWidget(0, 8)
        self._template_table.setObjectName("DataTable")
        self._template_table.setHorizontalHeaderLabels(["模板", "范围", "站点组", "站点数", "消息类型", "状态", "来源", "备注"])
        self._setup_table(self._template_table)
        self._template_table.itemSelectionChanged.connect(self._show_selected_template_detail)
        template_layout.addWidget(self._template_table)
        root.addWidget(template_card, 2)

        effect_card = QFrame()
        effect_card.setObjectName("Card")
        effect_layout = QVBoxLayout(effect_card)
        effect_layout.setContentsMargins(10, 10, 10, 10)
        effect_title = QLabel("策略投递效果追踪")
        effect_title.setObjectName("SectionTitle")
        effect_layout.addWidget(effect_title)
        self._effect_table = QTableWidget(0, 9)
        self._effect_table.setObjectName("DataTable")
        self._effect_table.setHorizontalHeaderLabels(["模板", "7天投递", "30天投递", "7天转工单", "30天转工单", "30天已读", "30天待办", "评分", "建议"])
        self._setup_table(self._effect_table)
        self._effect_table.itemSelectionChanged.connect(self._show_selected_effect_detail)
        effect_layout.addWidget(self._effect_table)
        root.addWidget(effect_card, 2)

        conflict_card = QFrame()
        conflict_card.setObjectName("Card")
        conflict_layout = QVBoxLayout(conflict_card)
        conflict_layout.setContentsMargins(10, 10, 10, 10)
        conflict_title = QLabel("运维规则冲突检测")
        conflict_title.setObjectName("SectionTitle")
        conflict_layout.addWidget(conflict_title)
        self._conflict_table = QTableWidget(0, 5)
        self._conflict_table.setObjectName("DataTable")
        self._conflict_table.setHorizontalHeaderLabels(["级别", "类别", "对象", "摘要", "建议"])
        self._setup_table(self._conflict_table)
        self._conflict_table.itemSelectionChanged.connect(self._show_selected_conflict_detail)
        conflict_layout.addWidget(self._conflict_table)
        root.addWidget(conflict_card, 2)

        self._detail_text = QTextEdit()
        self._detail_text.setObjectName("CodeDisplay")
        self._detail_text.setReadOnly(True)
        self._detail_text.setPlaceholderText("选中模板、效果行、冲突项或运行演练后，这里会显示中文明细。")
        root.addWidget(self._detail_text, 1)

        self._status_lbl = QLabel("等待刷新。")
        self._status_lbl.setObjectName("MutedText")
        root.addWidget(self._status_lbl)

    def _setup_table(self, table: QTableWidget) -> None:
        table.verticalHeader().setVisible(False)
        table.setAlternatingRowColors(True)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

    def _set_item(self, table: QTableWidget, row: int, col: int, text: str, data=None) -> None:
        item = QTableWidgetItem(str(text))
        item.setToolTip(str(text))
        if data is not None:
            item.setData(Qt.ItemDataRole.UserRole, data)
        table.setItem(row, col, item)

    def _selected_template_id(self) -> str:
        selected = self._template_table.selectedItems()
        if not selected:
            return ""
        row = selected[0].row()
        item = self._template_table.item(row, 0)
        return str(item.data(Qt.ItemDataRole.UserRole) if item else "")

    def _selected_template(self):
        template_id = self._selected_template_id()
        return next((item for item in self._templates if _value(item, "template_id") == template_id), None)

    def _refresh_page(self) -> None:
        try:
            self._refresh_group_options()
            self._refresh_templates()
            self._effects = build_ops_policy_digest_template_effects(project_root=self._project_root)
            self._conflicts = detect_ops_policy_conflicts(project_root=self._project_root)
            self._fill_effects()
            self._fill_conflicts()
            self._summary_lbl.setText(
                f"模板 {len(self._templates)} 个，效果追踪 {len(self._effects)} 条，冲突/风险 {len(self._conflicts)} 个。"
            )
            self._status_lbl.setText("策略运营中心已刷新。")
        except Exception as exc:
            self._status_lbl.setText(f"刷新失败：{exc}")
            ToastNotification.show_message(f"策略运营中心刷新失败：{exc}", level="ERROR", parent=self)

    def _refresh_group_options(self) -> None:
        current = self._group_combo.currentText().strip() if hasattr(self, "_group_combo") else ""
        self._group_combo.blockSignals(True)
        self._group_combo.clear()
        self._group_combo.addItem("全部站点组", "")
        for group in list_multi_site_registry_groups(project_root=self._project_root, enabled_only=False):
            self._group_combo.addItem(group, group)
        if current:
            index = self._group_combo.findText(current)
            if index >= 0:
                self._group_combo.setCurrentIndex(index)
            else:
                self._group_combo.setEditText(current)
        self._group_combo.blockSignals(False)

    def _refresh_templates(self) -> None:
        current_template_id = self._selected_template_id()
        keyword = self._keyword_edit.text().strip()
        site_group = self._group_combo.currentData()
        if site_group is None:
            site_group = self._group_combo.currentText().strip()
            if site_group == "全部站点组":
                site_group = ""
        message_type = self._message_type_combo.currentData() or "all"
        self._templates = query_ops_policy_digest_delivery_templates(
            project_root=self._project_root,
            keyword=keyword,
            site_group=str(site_group or ""),
            message_type=str(message_type or "all"),
            include_builtin=True,
            enabled_only=False,
        )
        self._fill_templates()
        if current_template_id:
            self._select_template_by_id(current_template_id)

    def _select_template_by_id(self, template_id: str) -> None:
        wanted = str(template_id or "")
        if not wanted:
            return
        for row in range(self._template_table.rowCount()):
            item = self._template_table.item(row, 0)
            if item and str(item.data(Qt.ItemDataRole.UserRole)) == wanted:
                self._template_table.selectRow(row)
                return

    def _fill_templates(self) -> None:
        self._template_table.setRowCount(0)
        for row, item in enumerate(self._templates):
            self._template_table.insertRow(row)
            template_id = _value(item, "template_id")
            self._set_item(self._template_table, row, 0, _value(item, "name"), template_id)
            self._set_item(self._template_table, row, 1, _scope_label(_value(item, "delivery_scope")))
            self._set_item(self._template_table, row, 2, _value(item, "site_group") or "全部")
            self._set_item(self._template_table, row, 3, str(len(_value(item, "delivery_site_ids", []) or [])))
            self._set_item(self._template_table, row, 4, _message_type_text(_value(item, "delivery_message_types", [])))
            self._set_item(self._template_table, row, 5, "启用" if _value(item, "enabled", True) else "禁用")
            self._set_item(self._template_table, row, 6, "系统预设" if _value(item, "builtin", False) else "自定义")
            self._set_item(self._template_table, row, 7, _value(item, "note") or "无")
        set_table_empty_state(
            self._template_table,
            not self._templates,
            title="\u6682\u65e0\u7b56\u7565\u6295\u9012\u6a21\u677f",
            message="\u5f53\u524d\u7b5b\u9009\u6761\u4ef6\u4e0b\u6682\u65e0\u7b56\u7565\u6295\u9012\u6a21\u677f\uff0c\u53ef\u8c03\u6574\u5173\u952e\u8bcd\u3001\u7ad9\u70b9\u7ec4\u6216\u6d88\u606f\u7c7b\u578b\u3002",
        )


    def _fill_effects(self) -> None:
        self._effect_table.setRowCount(0)
        for row, item in enumerate(self._effects):
            self._effect_table.insertRow(row)
            template_id = _value(item, "template_id")
            self._set_item(self._effect_table, row, 0, _value(item, "template_name"), template_id)
            self._set_item(self._effect_table, row, 1, str(_value(item, "delivered_7d", 0)))
            self._set_item(self._effect_table, row, 2, str(_value(item, "delivered_30d", 0)))
            self._set_item(self._effect_table, row, 3, str(_value(item, "converted_7d", 0)))
            self._set_item(self._effect_table, row, 4, str(_value(item, "converted_30d", 0)))
            self._set_item(self._effect_table, row, 5, str(_value(item, "read_30d", 0)))
            self._set_item(self._effect_table, row, 6, str(_value(item, "pending_30d", 0)))
            self._set_item(self._effect_table, row, 7, f"{float(_value(item, 'score', 0.0)):.1f}")
            self._set_item(self._effect_table, row, 8, _value(item, "suggestion"))
        set_table_empty_state(
            self._effect_table,
            not self._effects,
            title="\u6682\u65e0\u6295\u9012\u6548\u679c",
            message="\u6682\u65e0\u53ef\u5206\u6790\u7684\u7b56\u7565\u6295\u9012\u6548\u679c\uff0c\u8fd0\u884c\u62a5\u544a\u6392\u7a0b\u540e\u4f1a\u5728\u8fd9\u91cc\u6c47\u603b\u3002",
        )


    def _fill_conflicts(self) -> None:
        self._conflict_table.setRowCount(0)
        for row, item in enumerate(self._conflicts):
            self._conflict_table.insertRow(row)
            self._set_item(self._conflict_table, row, 0, _value(item, "severity"), _value(item, "issue_id"))
            self._set_item(self._conflict_table, row, 1, _value(item, "category"))
            self._set_item(self._conflict_table, row, 2, _value(item, "target"))
            self._set_item(self._conflict_table, row, 3, _value(item, "summary"))
            self._set_item(self._conflict_table, row, 4, "；".join(_value(item, "suggestions", []) or []))
        set_table_empty_state(
            self._conflict_table,
            not self._conflicts,
            title="\u6682\u65e0\u89c4\u5219\u51b2\u7a81",
            message="\u5f53\u524d\u672a\u68c0\u6d4b\u5230\u7b56\u7565\u89c4\u5219\u51b2\u7a81\u6216\u98ce\u9669\u9879\u3002",
        )


    def _show_selected_template_detail(self) -> None:
        item = self._selected_template()
        if item is None:
            return
        lines = [
            "策略投递模板",
            f"模板名称：{_value(item, 'name')}",
            f"模板编号：{_value(item, 'template_id')}",
            f"范围：{_scope_label(_value(item, 'delivery_scope'))}",
            f"站点组：{_value(item, 'site_group') or '全部'}",
            f"站点：{'、'.join(_value(item, 'delivery_site_names', []) or _value(item, 'delivery_site_ids', []) or []) or '全部'}",
            f"消息类型：{_message_type_text(_value(item, 'delivery_message_types', []))}",
            f"状态：{'启用' if _value(item, 'enabled', True) else '禁用'}",
            f"来源：{'系统预设' if _value(item, 'builtin', False) else '自定义'}",
            f"备注：{_value(item, 'note') or '无'}",
        ]
        self._detail_text.setPlainText("\n".join(lines))

    def _show_selected_effect_detail(self) -> None:
        selected = self._effect_table.selectedItems()
        if not selected:
            return
        row = selected[0].row()
        template_id = str(self._effect_table.item(row, 0).data(Qt.ItemDataRole.UserRole))
        item = next((row_item for row_item in self._effects if _value(row_item, "template_id") == template_id), None)
        if item is None:
            return
        lines = [
            "策略投递效果追踪",
            f"模板：{_value(item, 'template_name')}",
            f"近 7 天投递：{_value(item, 'delivered_7d', 0)} 条，转工单 {_value(item, 'converted_7d', 0)} 条",
            f"近 30 天投递：{_value(item, 'delivered_30d', 0)} 条，转工单 {_value(item, 'converted_30d', 0)} 条",
            f"近 30 天已读：{_value(item, 'read_30d', 0)} 条，待办 {_value(item, 'pending_30d', 0)} 条，忽略 {_value(item, 'ignored_30d', 0)} 条",
            f"最近投递：{_value(item, 'last_delivered_at') or '暂无'}",
            f"效果评分：{float(_value(item, 'score', 0.0)):.1f}",
            f"建议：{_value(item, 'suggestion')}",
        ]
        self._detail_text.setPlainText("\n".join(lines))

    def _show_selected_conflict_detail(self) -> None:
        selected = self._conflict_table.selectedItems()
        if not selected:
            return
        row = selected[0].row()
        issue_id = str(self._conflict_table.item(row, 0).data(Qt.ItemDataRole.UserRole))
        item = next((row_item for row_item in self._conflicts if _value(row_item, "issue_id") == issue_id), None)
        if item is None:
            return
        lines = [
            "运维规则冲突检测",
            f"级别：{_value(item, 'severity')}",
            f"类别：{_value(item, 'category')}",
            f"对象：{_value(item, 'target')}",
            f"摘要：{_value(item, 'summary')}",
            f"相关编号：{'、'.join(_value(item, 'related_ids', []) or []) or '无'}",
            "建议：",
            *[f"- {text}" for text in (_value(item, "suggestions", []) or [])],
        ]
        self._detail_text.setPlainText("\n".join(lines))

    def _copy_selected_template(self) -> None:
        item = self._selected_template()
        if item is None:
            ToastNotification.show_message("请先选择一个模板。", level="WARN", parent=self)
            return
        try:
            copied = copy_ops_policy_digest_delivery_template(
                _value(item, "template_id"),
                project_root=self._project_root,
                new_name=f"{_value(item, 'name')} 副本",
            )
            self._refresh_page()
            ToastNotification.show_message(f"已复制模板：{copied.name}", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"复制模板失败：{exc}", level="ERROR", parent=self)

    def _toggle_selected_template(self) -> None:
        item = self._selected_template()
        if item is None:
            ToastNotification.show_message("请先选择一个模板。", level="WARN", parent=self)
            return
        try:
            enabled = not bool(_value(item, "enabled", True))
            updated = set_ops_policy_digest_delivery_template_enabled(
                _value(item, "template_id"),
                project_root=self._project_root,
                enabled=enabled,
            )
            self._refresh_page()
            ToastNotification.show_message(f"模板已{'启用' if updated.enabled else '禁用'}：{updated.name}", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"模板状态更新失败：{exc}", level="ERROR", parent=self)

    def _delete_selected_template(self) -> None:
        item = self._selected_template()
        if item is None:
            ToastNotification.show_message("请先选择一个模板。", level="WARN", parent=self)
            return
        try:
            delete_ops_policy_digest_delivery_template(_value(item, "template_id"), project_root=self._project_root)
            self._refresh_page()
            ToastNotification.show_message("模板已删除。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"删除模板失败：{exc}", level="ERROR", parent=self)

    def _run_conflict_detection(self) -> None:
        self._conflicts = detect_ops_policy_conflicts(project_root=self._project_root)
        self._fill_conflicts()
        self._status_lbl.setText(f"冲突检测完成，发现 {len(self._conflicts)} 个风险项。")
        ToastNotification.show_message(f"冲突检测完成：{len(self._conflicts)} 个风险项", level="INFO", parent=self)

    def _run_drill(self) -> None:
        try:
            self._last_drill = run_ops_policy_inspection_drill(project_root=self._project_root, persist=True)
            self._last_open_path = _value(self._last_drill, "markdown_path")
            self._detail_text.setPlainText(
                "\n".join(
                    [
                        "一键巡检演练",
                        f"摘要：{_value(self._last_drill, 'summary')}",
                        f"预计投递消息：{_value(self._last_drill, 'expected_message_count', 0)} 条",
                        f"冲突/风险：{_value(self._last_drill, 'conflict_count', 0)} 个",
                        "建议：",
                        *[f"- {text}" for text in (_value(self._last_drill, "suggestions", []) or [])],
                    ]
                )
            )
            self._status_lbl.setText("一键巡检演练已生成。")
            ToastNotification.show_message("一键巡检演练已生成。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"巡检演练失败：{exc}", level="ERROR", parent=self)

    def _run_wizard(self) -> None:
        try:
            self._last_wizard = run_field_delivery_wizard(project_root=self._project_root, persist=True)
            self._last_open_path = _value(self._last_wizard, "markdown_path")
            self._detail_text.setPlainText(
                "\n".join(
                    [
                        "现场交付向导",
                        f"交付评分：{float(_value(self._last_wizard, 'score', 0.0)):.1f}",
                        f"交付结论：{_value(self._last_wizard, 'grade')}",
                        f"已就绪步骤：{_value(self._last_wizard, 'ready_steps', 0)} / {_value(self._last_wizard, 'total_steps', 0)}",
                        "待办建议：",
                        *[f"- {text}" for text in (_value(self._last_wizard, "suggestions", []) or [])],
                    ]
                )
            )
            self._status_lbl.setText("现场交付向导已生成。")
            ToastNotification.show_message("现场交付向导已生成。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"交付向导生成失败：{exc}", level="ERROR", parent=self)

    def _open_last_report(self) -> None:
        if not self._last_open_path:
            ToastNotification.show_message("暂无可打开的报告，请先运行演练或交付向导。", level="WARN", parent=self)
            return
        path = Path(self._last_open_path or "")
        if not path.exists():
            ToastNotification.show_message("暂无可打开的报告，请先运行演练或交付向导。", level="WARN", parent=self)
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def apply_navigation_context(self, context: dict | None = None) -> None:
        self._navigation_context = dict(context or {})
        site_group = str(self._navigation_context.get("site_group") or "")
        template_id = str(self._navigation_context.get("template_id") or "")
        if site_group:
            self._group_combo.setEditText(site_group)
        self._refresh_templates()
        if template_id:
            self._select_template_by_id(template_id)


__all__ = ["OpsPolicyDeliveryCenterPage"]
