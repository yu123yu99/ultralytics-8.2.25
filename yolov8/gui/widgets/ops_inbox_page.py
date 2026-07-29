#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""运维消息收件箱中心。"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFrame,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.responsive_layout import ResponsiveFlowLayout
from yolov8.utils.ops_feature_hub import (
    bulk_update_ops_inbox_messages,
    convert_ops_inbox_message_to_ticket,
    list_ops_inbox_messages,
    merge_duplicate_ops_inbox_messages,
    remind_ops_inbox_messages,
    sync_ops_message_inbox,
)


def _value(message, key: str, default=""):
    if isinstance(message, dict):
        return message.get(key, default)
    return getattr(message, key, default)


class OpsInboxPage(QWidget):
    """汇总健康预测、运行守护、上线观察、SLA 与批量失败消息。"""

    def __init__(self, parent=None, project_root: Path | None = None) -> None:
        super().__init__(parent)
        self._project_root = Path(project_root).resolve() if project_root else None
        self._messages = []
        self._filtered_messages = []
        self._navigation_context: dict = {}
        self._last_open_path = ""
        self._build_ui()
        self._refresh_page()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        title_box = QVBoxLayout()
        title = QLabel("运维消息收件箱中心")
        title.setObjectName("PageTitle")
        title_box.addWidget(title)
        subtitle = QLabel("把健康预测、运行守护、上线观察、SLA 与批量任务失败统一收口，支持批量处理、催办、去重和跳转。")
        subtitle.setObjectName("MutedText")
        subtitle.setWordWrap(True)
        title_box.addWidget(subtitle)
        root.addLayout(title_box)

        toolbar = ResponsiveFlowLayout(horizontal_spacing=8, vertical_spacing=8)

        self._status_combo = QComboBox()
        self._status_combo.addItem("全部状态", "全部")
        self._status_combo.addItem("待办", "待办")
        self._status_combo.addItem("已读", "已读")
        self._status_combo.addItem("已转工单", "已转工单")
        self._status_combo.currentIndexChanged.connect(self._apply_filters)
        toolbar.addWidget(self._status_combo)

        self._source_combo = QComboBox()
        self._source_combo.addItem("全部来源", "全部")
        for item in ("健康预测", "运行守护", "上线观察", "SLA联动", "批量任务失败", "策略命中报告", "策略审批", "治理巡检", "审批SLA", "报告分发", "报告回执", "容量联动"):
            self._source_combo.addItem(item, item)
        self._source_combo.currentIndexChanged.connect(self._apply_filters)
        toolbar.addWidget(self._source_combo)

        self._priority_combo = QComboBox()
        self._priority_combo.addItem("全部优先级", "全部")
        self._priority_combo.addItem("仅紧急/高", "high")
        self._priority_combo.addItem("仅中", "medium")
        self._priority_combo.addItem("仅普通/低", "low")
        self._priority_combo.currentIndexChanged.connect(self._apply_filters)
        toolbar.addWidget(self._priority_combo)

        actions = (
            ("同步收件箱", self._refresh_page, True),
            ("批量已读", self._mark_read, False),
            ("批量恢复待办", self._mark_pending, False),
            ("批量转工单", self._convert_ticket, False),
            ("批量催办", self._remind_selected, False),
            ("合并重复", self._merge_duplicates, False),
            ("跳转来源页", self._jump_target, False),
            ("打开关联文件", self._open_reference, False),
        )
        for text, callback, primary in actions:
            btn = QPushButton(text)
            btn.setObjectName("BtnPrimary" if primary else "BtnSecondary")
            btn.clicked.connect(callback)
            toolbar.addWidget(btn)
        root.addLayout(toolbar)

        self._summary_lbl = QLabel("等待同步运维消息。")
        self._summary_lbl.setObjectName("SectionTitle")
        root.addWidget(self._summary_lbl)

        table_card = QFrame()
        table_card.setObjectName("Card")
        table_layout = QVBoxLayout(table_card)
        table_layout.setContentsMargins(10, 10, 10, 10)

        self._table = QTableWidget(0, 8)
        self._table.setObjectName("DataTable")
        self._table.setHorizontalHeaderLabels(["时间", "来源", "优先级", "标题", "状态", "站点/工单", "重复", "摘要"])
        self._table.verticalHeader().setVisible(False)
        self._table.setAlternatingRowColors(True)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._table.itemSelectionChanged.connect(self._refresh_detail)
        table_layout.addWidget(self._table)
        root.addWidget(table_card, 2)

        self._detail_text = QTextEdit()
        self._detail_text.setObjectName("CodeDisplay")
        self._detail_text.setReadOnly(True)
        root.addWidget(self._detail_text, 1)

        self._status_lbl = QLabel("等待同步运维消息。")
        self._status_lbl.setObjectName("MutedText")
        root.addWidget(self._status_lbl)

    def _selected_message(self):
        rows = sorted({item.row() for item in self._table.selectedItems()})
        if not rows or rows[0] >= len(self._filtered_messages):
            return None
        return self._filtered_messages[rows[0]]

    def _selected_message_ids(self) -> list[str]:
        rows = sorted({item.row() for item in self._table.selectedItems()})
        message_ids: list[str] = []
        for row in rows:
            if row < 0 or row >= len(self._filtered_messages):
                continue
            message_id = str(_value(self._filtered_messages[row], "message_id", "") or "")
            if message_id:
                message_ids.append(message_id)
        return message_ids

    def apply_navigation_context(self, context: dict | None) -> None:
        self._navigation_context = dict(context or {})
        self._apply_filters()

    def _apply_navigation_context(self) -> bool:
        context = self._navigation_context
        if not context or not self._filtered_messages:
            return False
        best_row = -1
        best_score = 0
        target_message_id = str(context.get("message_id", "") or "")
        target_ticket_id = str(context.get("ticket_id", "") or context.get("converted_ticket_id", "") or "")
        target_site = str(context.get("site_name", "") or context.get("source_label", "") or "")
        for row, message in enumerate(self._filtered_messages):
            score = 0
            if target_message_id and str(_value(message, "message_id", "")) == target_message_id:
                score = max(score, 180)
            if target_ticket_id:
                ticket_id = str(_value(message, "ticket_id", "") or _value(message, "converted_ticket_id", ""))
                if ticket_id == target_ticket_id:
                    score = max(score, 150)
            if target_site:
                haystack = " | ".join(
                    [
                        str(_value(message, "title", "")),
                        str(_value(message, "summary", "")),
                        str(_value(message, "site_name", "")),
                    ]
                )
                if target_site in haystack:
                    score = max(score, 90)
            if score > best_score:
                best_score = score
                best_row = row
        if best_row < 0 or best_score <= 0:
            return False
        self._table.selectRow(best_row)
        matched = self._filtered_messages[best_row]
        self._status_lbl.setText(f"已根据深链上下文定位到消息：{_value(matched, 'title', '-')}")
        return True

    def _apply_filters(self) -> None:
        status_filter = str(self._status_combo.currentData() or "全部")
        source_filter = str(self._source_combo.currentData() or "全部")
        priority_filter = str(self._priority_combo.currentData() or "全部")
        self._filtered_messages = [
            item
            for item in self._messages
            if (status_filter in {"全部", "all"} or _value(item, "status", "") == status_filter)
            and (source_filter in {"全部", "all"} or _value(item, "source_type", "") == source_filter)
            and (
                priority_filter in {"全部", "all"}
                or (priority_filter == "high" and int(_value(item, "priority", 5) or 5) <= 2)
                or (priority_filter == "medium" and int(_value(item, "priority", 5) or 5) == 3)
                or (priority_filter == "low" and int(_value(item, "priority", 5) or 5) >= 4)
            )
        ]
        self._table.setRowCount(len(self._filtered_messages))
        for row, message in enumerate(self._filtered_messages):
            ticket_or_site = (
                _value(message, "converted_ticket_id", "")
                or _value(message, "ticket_id", "")
                or _value(message, "site_name", "")
                or "-"
            )
            values = [
                _value(message, "created_at", "-"),
                _value(message, "source_type", "-"),
                _value(message, "priority_label", "-"),
                _value(message, "title", "-"),
                _value(message, "status", "-"),
                ticket_or_site,
                str(int(_value(message, "duplicate_count", 1) or 1)),
                _value(message, "summary", "-"),
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if col == 0:
                    item.setData(Qt.ItemDataRole.UserRole, _value(message, "message_id", ""))
                self._table.setItem(row, col, item)
        if self._filtered_messages:
            self._table.selectRow(0)
        high_priority = sum(
            1 for item in self._messages
            if int(_value(item, "priority", 5) or 5) <= 2 and _value(item, "status", "") == "待办"
        )
        pending = sum(1 for item in self._messages if _value(item, "status", "") == "待办")
        self._summary_lbl.setText(
            f"收件箱消息 {len(self._messages)} 条，当前筛选 {len(self._filtered_messages)} 条，待办 {pending} 条，高优先级 {high_priority} 条。"
        )
        if not self._apply_navigation_context():
            self._refresh_detail()

    def _refresh_detail(self) -> None:
        message = self._selected_message()
        lines = [
            "运维消息收件箱说明：",
            "- 待办用于提醒需要跟进的消息。",
            "- 已读表示已查看但尚未转工单。",
            "- 已转工单表示已经映射进处置流程，可继续跳转来源页面复核。",
            "",
        ]
        if message is not None:
            lines.extend(
                [
                    "当前消息：",
                    f"- 标题：{_value(message, 'title', '-')}",
                    f"- 来源：{_value(message, 'source_type', '-')}",
                    f"- 优先级：{_value(message, 'priority_label', '-')}",
                    f"- 状态：{_value(message, 'status', '-')}",
                    f"- 时间：{_value(message, 'created_at', '-')}",
                    f"- 站点：{_value(message, 'site_name', '-') or '-'}",
                    f"- 工单：{_value(message, 'converted_ticket_id', '') or _value(message, 'ticket_id', '-') or '-'}",
                    f"- 重复合并：{int(_value(message, 'duplicate_count', 1) or 1)} 条",
                    f"- 催办次数：{int(_value(message, 'reminder_count', 0) or 0)}",
                    f"- 推送状态：{_value(message, 'push_status', '-')}",
                    f"- 跳转页：{_value(message, 'target_page', '-') or '-'}",
                    f"- 关联文件：{_value(message, 'reference_path', '-') or '-'}",
                    f"- 摘要：{_value(message, 'summary', '-')}",
                ]
            )
            suggestions = list(_value(message, "suggestions", []) or [])
            if suggestions:
                lines.extend(["", "建议：", *[f"- {item}" for item in suggestions]])
        else:
            lines.extend(["当前消息：", "- 当前筛选下暂无消息。"])
        self._detail_text.setPlainText("\n".join(lines))

    def _refresh_page(self) -> None:
        self._messages = list(sync_ops_message_inbox(project_root=self._project_root))
        self._apply_filters()
        pending = sum(1 for item in self._messages if _value(item, "status", "") == "待办")
        converted = sum(1 for item in self._messages if _value(item, "status", "") == "已转工单")
        delivered = sum(
            1
            for item in self._messages
            if _value(item, "push_status", "") in {"已推送", "已送达"}
        )
        sending = sum(
            1
            for item in self._messages
            if _value(item, "push_status", "") == "发送中"
        )
        self._status_lbl.setText(
            f"收件箱已同步：待办 {pending} 条，已转工单 {converted} 条，"
            f"已送达 {delivered} 条，发送中 {sending} 条。"
        )
        ToastNotification.show_message("运维消息收件箱已同步。", level="OK")

    def _mark_read(self) -> None:
        message_ids = self._selected_message_ids()
        if not message_ids:
            ToastNotification.show_message("请先选择一条或多条消息。", level="WARN")
            return
        bulk_update_ops_inbox_messages(message_ids, project_root=self._project_root, status="已读")
        self._messages = list(list_ops_inbox_messages(project_root=self._project_root, auto_sync=False))
        self._apply_filters()
        ToastNotification.show_message(f"已标记 {len(message_ids)} 条消息为已读。", level="OK")

    def _mark_pending(self) -> None:
        message_ids = self._selected_message_ids()
        if not message_ids:
            ToastNotification.show_message("请先选择一条或多条消息。", level="WARN")
            return
        bulk_update_ops_inbox_messages(message_ids, project_root=self._project_root, status="待办")
        self._messages = list(list_ops_inbox_messages(project_root=self._project_root, auto_sync=False))
        self._apply_filters()
        ToastNotification.show_message(f"已恢复 {len(message_ids)} 条消息为待办。", level="OK")

    def _convert_ticket(self) -> None:
        message_ids = self._selected_message_ids()
        if not message_ids:
            ToastNotification.show_message("请先选择一条或多条消息。", level="WARN")
            return
        converted_ids: list[str] = []
        for message_id in message_ids:
            updated = convert_ops_inbox_message_to_ticket(message_id, project_root=self._project_root)
            converted_ids.append(str(_value(updated, "converted_ticket_id", "") or _value(updated, "ticket_id", "") or "-"))
        self._messages = list(list_ops_inbox_messages(project_root=self._project_root, auto_sync=False))
        self._apply_filters()
        ToastNotification.show_message(f"已转工单 {len(converted_ids)} 条。", level="OK")

    def _remind_selected(self) -> None:
        message_ids = self._selected_message_ids()
        if not message_ids:
            ToastNotification.show_message("请先选择一条或多条消息。", level="WARN")
            return
        remind_ops_inbox_messages(message_ids, project_root=self._project_root, note="来自运维消息收件箱的批量催办")
        self._messages = list(list_ops_inbox_messages(project_root=self._project_root, auto_sync=False))
        self._apply_filters()
        ToastNotification.show_message(f"已催办 {len(message_ids)} 条消息。", level="OK")

    def _merge_duplicates(self) -> None:
        self._messages = list(merge_duplicate_ops_inbox_messages(project_root=self._project_root))
        self._apply_filters()
        ToastNotification.show_message("重复消息已合并。", level="OK")

    def _find_navigation_host(self):
        for widget in QApplication.topLevelWidgets():
            layout_manager = getattr(widget, "_layout_manager", None)
            if layout_manager and hasattr(layout_manager, "switch_page"):
                return widget, layout_manager
        return None, None

    def _jump_target(self) -> None:
        message = self._selected_message()
        if message is None:
            ToastNotification.show_message("请先选择一条消息。", level="WARN")
            return
        page_id = str(_value(message, "target_page", "") or "")
        if not page_id:
            ToastNotification.show_message("该消息暂未配置来源页跳转。", level="WARN")
            return
        host, layout_manager = self._find_navigation_host()
        context = {
            "source_page": "ops_inbox",
            "message_id": _value(message, "message_id", ""),
            "ticket_id": _value(message, "converted_ticket_id", "") or _value(message, "ticket_id", ""),
            "site_id": _value(message, "site_id", ""),
            "site_name": _value(message, "site_name", ""),
            "camera_id": _value(message, "camera_id", ""),
            "camera_label": _value(message, "camera_label", ""),
            "source_label": _value(message, "title", ""),
            "reference_path": _value(message, "reference_path", ""),
        }
        if layout_manager is None:
            ToastNotification.show_message("未找到来源页跳转入口。", level="WARN")
            return
        if hasattr(layout_manager, "switch_page_with_context"):
            layout_manager.switch_page_with_context(page_id, context)
        else:
            layout_manager.switch_page(page_id)
        if host is not None and hasattr(host, "nav_bar"):
            host.nav_bar.set_page(page_id)
        ToastNotification.show_message("已跳转到来源页。", level="OK")

    def _open_reference(self) -> None:
        message = self._selected_message()
        if message is None:
            ToastNotification.show_message("请先选择一条消息。", level="WARN")
            return
        path_text = str(_value(message, "reference_path", "") or "")
        if not path_text:
            ToastNotification.show_message("该消息暂无可打开的关联文件。", level="WARN")
            return
        path = Path(path_text)
        if not path.exists():
            ToastNotification.show_message("关联文件不存在，请先重新生成。", level="WARN")
            return
        self._last_open_path = str(path)
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            ToastNotification.show_message("已打开关联文件。", level="OK")
        else:
            ToastNotification.show_message("打开关联文件失败，请检查系统权限。", level="WARN")


__all__ = ["OpsInboxPage"]
