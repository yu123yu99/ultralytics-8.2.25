#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""配置变更审批详情页。"""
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
from yolov8.utils.ops_feature_hub import (
    export_ops_config_change_approvals,
    generate_ops_config_approval_sla_reminders,
    query_ops_config_change_approvals,
)


def _value(obj, key: str, default=""):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class OpsConfigApprovalPage(QWidget):
    """配置变更审批单台账，支持筛选、查看执行复盘和导出。"""

    def __init__(self, parent=None, project_root: Path | None = None) -> None:
        super().__init__(parent)
        self._project_root = Path(project_root).resolve() if project_root else None
        self._records = []
        self._last_open_path = ""
        self._build_ui()
        self._refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("配置变更审批详情")
        title.setObjectName("PageTitle")
        title_box.addWidget(title)
        subtitle = QLabel("集中查看模型切换、摄像头策略、告警规则和同步策略的审批预演、审批状态与执行复盘。")
        subtitle.setObjectName("MutedText")
        subtitle.setWordWrap(True)
        title_box.addWidget(subtitle)
        header.addLayout(title_box, 1)
        refresh_btn = QPushButton("刷新台账")
        refresh_btn.setObjectName("BtnPrimary")
        refresh_btn.clicked.connect(self._refresh)
        header.addWidget(refresh_btn)
        export_btn = QPushButton("导出筛选结果")
        export_btn.setObjectName("BtnSecondary")
        export_btn.clicked.connect(self._export)
        header.addWidget(export_btn)
        sla_btn = QPushButton("刷新SLA提醒")
        sla_btn.setObjectName("BtnSecondary")
        sla_btn.clicked.connect(self._refresh_sla)
        header.addWidget(sla_btn)
        open_btn = QPushButton("打开最近导出")
        open_btn.setObjectName("BtnSecondary")
        open_btn.clicked.connect(self._open_last)
        header.addWidget(open_btn)
        root.addLayout(header)

        controls = QFrame()
        controls.setObjectName("Card")
        grid = QGridLayout(controls)
        grid.setContentsMargins(10, 10, 10, 10)
        grid.addWidget(QLabel("关键字"), 0, 0)
        self._query_edit = QLineEdit()
        self._query_edit.setPlaceholderText("审批编号、目标、摘要、复盘结论")
        self._query_edit.returnPressed.connect(self._refresh)
        grid.addWidget(self._query_edit, 0, 1)
        grid.addWidget(QLabel("状态"), 0, 2)
        self._status_combo = QComboBox()
        for label in ("全部", "待审批", "已批准", "已执行并复盘", "已驳回"):
            self._status_combo.addItem(label, "" if label == "全部" else label)
        grid.addWidget(self._status_combo, 0, 3)
        grid.addWidget(QLabel("风险"), 1, 0)
        self._risk_combo = QComboBox()
        for label in ("全部", "高", "中", "提醒", "低"):
            self._risk_combo.addItem(label, "" if label == "全部" else label)
        grid.addWidget(self._risk_combo, 1, 1)
        grid.addWidget(QLabel("变更类型"), 1, 2)
        self._type_combo = QComboBox()
        self._type_combo.addItem("全部", "")
        for label, value in (
            ("默认模型切换", "model_default_switch"),
            ("模型发布", "model_publish"),
            ("摄像头策略", "camera_policy"),
            ("告警规则", "alert_rule"),
            ("同步策略", "sync_policy"),
        ):
            self._type_combo.addItem(label, value)
        grid.addWidget(self._type_combo, 1, 3)
        root.addWidget(controls)

        table_card = QFrame()
        table_card.setObjectName("Card")
        table_layout = QVBoxLayout(table_card)
        table_layout.setContentsMargins(10, 10, 10, 10)
        label = QLabel("审批台账")
        label.setObjectName("SectionTitle")
        table_layout.addWidget(label)
        self._table = QTableWidget(0, 9)
        self._table.setObjectName("DataTable")
        self._table.setHorizontalHeaderLabels(["更新时间", "变更类型", "目标", "风险", "状态", "SLA截止", "提醒次数", "预演摘要", "执行复盘"])
        self._table.verticalHeader().setVisible(False)
        self._table.setAlternatingRowColors(True)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._table.itemSelectionChanged.connect(self._show_detail)
        table_layout.addWidget(self._table)
        root.addWidget(table_card, 3)

        self._detail_text = QTextEdit()
        self._detail_text.setObjectName("CodeDisplay")
        self._detail_text.setReadOnly(True)
        self._detail_text.setPlaceholderText("选择审批单后，这里显示审批留痕和执行复盘。")
        root.addWidget(self._detail_text, 1)

        self._status_lbl = QLabel("等待刷新。")
        self._status_lbl.setObjectName("MutedText")
        root.addWidget(self._status_lbl)

    def _filters(self) -> dict:
        return {
            "query": self._query_edit.text().strip(),
            "status": str(self._status_combo.currentData() or ""),
            "risk_level": str(self._risk_combo.currentData() or ""),
            "change_type": str(self._type_combo.currentData() or ""),
        }

    def _set_item(self, row: int, col: int, text: str, data=None) -> None:
        item = QTableWidgetItem(str(text))
        item.setToolTip(str(text))
        if data is not None:
            item.setData(Qt.ItemDataRole.UserRole, data)
        self._table.setItem(row, col, item)

    def _refresh(self) -> None:
        filters = self._filters()
        self._records = query_ops_config_change_approvals(project_root=self._project_root, **filters)
        self._table.setRowCount(0)
        for row, item in enumerate(self._records):
            self._table.insertRow(row)
            self._set_item(row, 0, _value(item, "updated_at"), _value(item, "approval_id"))
            self._set_item(row, 1, _value(item, "change_type"))
            self._set_item(row, 2, _value(item, "target") or "-")
            self._set_item(row, 3, _value(item, "risk_level"))
            self._set_item(row, 4, _value(item, "status"))
            self._set_item(row, 5, _value(item, "due_at") or "-")
            self._set_item(row, 6, _value(item, "reminder_count", 0))
            self._set_item(row, 7, _value(item, "preview_summary"))
            self._set_item(row, 8, _value(item, "execution_summary") or "-")
        self._status_lbl.setText(f"审批台账已刷新：{len(self._records)} 条。")

    def _selected(self):
        selected = self._table.selectedItems()
        if not selected:
            return None
        row = selected[0].row()
        item = self._table.item(row, 0)
        wanted = str(item.data(Qt.ItemDataRole.UserRole) if item else "")
        return next((record for record in self._records if str(_value(record, "approval_id")) == wanted), None)

    def _show_detail(self) -> None:
        item = self._selected()
        if item is None:
            return
        self._last_open_path = _value(item, "markdown_path")
        lines = [
            "配置变更审批详情",
            f"审批编号：{_value(item, 'approval_id')}",
            f"影响预估：{_value(item, 'impact_report_id')}",
            f"变更类型：{_value(item, 'change_type')}",
            f"目标：{_value(item, 'target') or '-'}",
            f"风险：{_value(item, 'risk_level')}",
            f"状态：{_value(item, 'status')}",
            f"SLA截止：{_value(item, 'due_at') or '-'}",
            f"是否超时：{'是' if _value(item, 'overdue', False) else '否'}",
            f"提醒次数：{_value(item, 'reminder_count', 0)}",
            f"预演摘要：{_value(item, 'preview_summary')}",
            f"执行复盘：{_value(item, 'execution_summary') or '-'}",
            "审批留痕：",
            *[f"- {line}" for line in (_value(item, "decision_log", []) or [])],
        ]
        self._detail_text.setPlainText("\n".join(lines))

    def _export(self) -> None:
        try:
            record = export_ops_config_change_approvals(project_root=self._project_root, **self._filters())
            self._last_open_path = record.get("markdown_path", "")
            ToastNotification.show_message(f"审批台账已导出：{record.get('record_count', 0)} 条。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"审批台账导出失败：{exc}", level="ERROR", parent=self)

    def _refresh_sla(self) -> None:
        try:
            reminders = generate_ops_config_approval_sla_reminders(project_root=self._project_root)
            self._refresh()
            ToastNotification.show_message(f"审批 SLA 提醒已刷新：{len(reminders)} 条。", level="OK", parent=self)
        except Exception as exc:
            ToastNotification.show_message(f"审批 SLA 提醒刷新失败：{exc}", level="ERROR", parent=self)

    def _open_last(self) -> None:
        if not self._last_open_path:
            ToastNotification.show_message("暂无可打开的报告。", level="WARN", parent=self)
            return
        path = Path(self._last_open_path)
        if not path.exists():
            ToastNotification.show_message("报告路径不存在。", level="WARN", parent=self)
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def apply_navigation_context(self, context: dict | None = None) -> None:
        context = dict(context or {})
        keyword = str(context.get("approval_id") or context.get("keyword") or context.get("query") or "")
        if keyword:
            self._query_edit.setText(keyword)
            self._refresh()


__all__ = ["OpsConfigApprovalPage"]
