"""Flow-template helpers for the ops policy orchestration page."""

from __future__ import annotations

import sys
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QTableWidgetItem

from yolov8.gui.widgets.ops_policy_orchestration_details import value as _value
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.utils.ops_policy_visual import (
    build_ops_policy_flow_snapshot,
    delete_ops_policy_flow_template,
    list_ops_policy_flow_templates,
    save_ops_policy_flow_template,
)


class OpsPolicyFlowMixin:
    """Flow preview and flow-template behavior for the policy orchestration page."""

    def _flow_callable(self, name: str, fallback: Callable) -> Callable:
        module = sys.modules.get(self.__class__.__module__)
        return getattr(module, name, fallback)

    def _flow_build_snapshot(self) -> Callable:
        return self._flow_callable("build_ops_policy_flow_snapshot", build_ops_policy_flow_snapshot)

    def _flow_list_templates(self) -> Callable:
        return self._flow_callable("list_ops_policy_flow_templates", list_ops_policy_flow_templates)

    def _flow_save_template(self) -> Callable:
        return self._flow_callable("save_ops_policy_flow_template", save_ops_policy_flow_template)

    def _flow_delete_template(self) -> Callable:
        return self._flow_callable("delete_ops_policy_flow_template", delete_ops_policy_flow_template)

    def _selected_flow_template_id(self) -> str:
        widget = getattr(self, "_flow_template_combo", None)
        if widget is None:
            return ""
        return str(widget.currentData() or "").strip()

    def _refresh_flow_template_combo(self) -> None:
        widget = getattr(self, "_flow_template_combo", None)
        if widget is None:
            return
        selected_rule = self._selected_rule()
        rule_id = str(_value(selected_rule, "rule_id", "") or "")
        keep_id = self._current_flow_template_id or self._selected_flow_template_id()
        self._flow_templates = list(
            self._flow_list_templates()(
                project_root=self._project_root,
                rule_id=rule_id,
                limit=100,
            )
        )
        self._loading_flow_editor = True
        widget.blockSignals(True)
        try:
            widget.clear()
            widget.addItem("不使用模板", "")
            for template in self._flow_templates:
                widget.addItem(str(_value(template, "name", "") or "未命名模板"), _value(template, "template_id", ""))
            index = widget.findData(keep_id)
            widget.setCurrentIndex(index if index >= 0 else 0)
        finally:
            widget.blockSignals(False)
            self._loading_flow_editor = False
        if hasattr(self, "_flow_template_name_edit") and not keep_id:
            self._flow_template_name_edit.clear()
        self._current_flow_template_id = self._selected_flow_template_id()

    def _on_flow_template_changed(self, _index: int = 0) -> None:
        if self._loading_flow_editor:
            return
        self._current_flow_template_id = self._selected_flow_template_id()
        template = next(
            (item for item in self._flow_templates if _value(item, "template_id", "") == self._current_flow_template_id),
            None,
        )
        if template is not None and hasattr(self, "_flow_template_name_edit"):
            self._flow_template_name_edit.setText(str(_value(template, "name", "") or ""))
        self._refresh_flow_snapshot()

    def _collect_flow_template_nodes(self) -> list[dict]:
        nodes = []
        if not hasattr(self, "_flow_table"):
            return nodes
        for row in range(self._flow_table.rowCount()):
            enabled_item = self._flow_table.item(row, 0)
            node_item = self._flow_table.item(row, 2)
            if enabled_item is None or node_item is None:
                continue
            node_id = str(node_item.data(Qt.ItemDataRole.UserRole) or "").strip()
            if not node_id:
                continue
            nodes.append(
                {
                    "node_id": node_id,
                    "order": row,
                    "enabled": enabled_item.checkState() == Qt.CheckState.Checked,
                }
            )
        return nodes

    def _save_flow_template(self) -> None:
        rule = self._selected_rule()
        if rule is None:
            ToastNotification.show_message("请先选择一条策略，再保存流程模板", level="INFO")
            return
        name = self._flow_template_name_edit.text().strip() if hasattr(self, "_flow_template_name_edit") else ""
        if not name:
            ToastNotification.show_message("请先填写流程模板名称", level="WARN")
            return
        try:
            template = self._flow_save_template()(
                project_root=self._project_root,
                rule_id=str(_value(rule, "rule_id", "") or ""),
                rule_name=str(_value(rule, "name", "") or ""),
                template_id=self._selected_flow_template_id(),
                name=name,
                node_states=self._collect_flow_template_nodes(),
                note="由策略流程编辑器保存",
            )
        except Exception as exc:
            ToastNotification.show_message(f"保存流程模板失败：{exc}", level="ERROR")
            return
        self._current_flow_template_id = str(_value(template, "template_id", "") or "")
        self._refresh_flow_template_combo()
        index = self._flow_template_combo.findData(self._current_flow_template_id)
        if index >= 0:
            self._flow_template_combo.setCurrentIndex(index)
        self._status_lbl.setText(f"流程模板已保存：{_value(template, 'name', '未命名模板')}")
        ToastNotification.show_message(f"已保存流程模板：{_value(template, 'name', '未命名模板')}", level="OK")

    def _delete_flow_template(self) -> None:
        template_id = self._selected_flow_template_id()
        if not template_id:
            ToastNotification.show_message("当前没有选中的流程模板", level="INFO")
            return
        try:
            deleted = self._flow_delete_template()(template_id, project_root=self._project_root)
        except Exception as exc:
            ToastNotification.show_message(f"删除流程模板失败：{exc}", level="ERROR")
            return
        if not deleted:
            ToastNotification.show_message("流程模板不存在或已被删除", level="WARN")
            return
        self._current_flow_template_id = ""
        self._refresh_flow_template_combo()
        if hasattr(self, "_flow_template_name_edit"):
            self._flow_template_name_edit.clear()
        self._refresh_flow_snapshot()
        ToastNotification.show_message("流程模板已删除", level="OK")

    def _reset_flow_template_view(self) -> None:
        self._current_flow_template_id = ""
        if hasattr(self, "_flow_template_combo"):
            self._flow_template_combo.setCurrentIndex(0)
        if hasattr(self, "_flow_template_name_edit"):
            self._flow_template_name_edit.clear()
        self._refresh_flow_snapshot()

    def _refresh_flow_snapshot(self) -> None:
        rule = self._selected_rule()
        rule_id = str(_value(rule, "rule_id", "") or "")
        if not rule_id:
            self._flow_snapshot = None
            self._refresh_flow_table()
            return
        try:
            self._flow_snapshot = self._flow_build_snapshot()(
                project_root=self._project_root,
                rule_id=rule_id,
                include_preview=True,
                template_id=self._selected_flow_template_id(),
            )
        except Exception as exc:
            self._flow_snapshot = None
            self._flow_summary_lbl.setText(f"流程预演生成失败：{exc}")
            self._flow_table.setRowCount(0)
            return
        self._refresh_flow_table()
        self._refresh_detail()

    def _refresh_flow_table(self) -> None:
        if not hasattr(self, "_flow_table"):
            return
        snapshot = self._flow_snapshot
        nodes = list(_value(snapshot, "nodes", []) or []) if snapshot is not None else []
        self._loading_flow_editor = True
        self._flow_table.setRowCount(len(nodes))
        for row, node in enumerate(nodes):
            enabled_item = QTableWidgetItem("启用")
            enabled_item.setFlags(
                enabled_item.flags()
                | Qt.ItemFlag.ItemIsUserCheckable
                | Qt.ItemFlag.ItemIsDragEnabled
                | Qt.ItemFlag.ItemIsDropEnabled
            )
            enabled_item.setCheckState(Qt.CheckState.Checked if bool(_value(node, "enabled", True)) else Qt.CheckState.Unchecked)
            self._flow_table.setItem(row, 0, enabled_item)

            stage_item = QTableWidgetItem(str(_value(node, "stage", "-")))
            stage_item.setFlags(stage_item.flags() | Qt.ItemFlag.ItemIsDragEnabled | Qt.ItemFlag.ItemIsDropEnabled)
            self._flow_table.setItem(row, 1, stage_item)

            node_item = QTableWidgetItem(str(_value(node, "title", "-")))
            node_item.setData(Qt.ItemDataRole.UserRole, _value(node, "node_id", ""))
            node_item.setFlags(node_item.flags() | Qt.ItemFlag.ItemIsDragEnabled | Qt.ItemFlag.ItemIsDropEnabled)
            self._flow_table.setItem(row, 2, node_item)

            status_item = QTableWidgetItem(str(_value(node, "status", "-")))
            status_item.setFlags(status_item.flags() | Qt.ItemFlag.ItemIsDragEnabled | Qt.ItemFlag.ItemIsDropEnabled)
            self._flow_table.setItem(row, 3, status_item)

            desc_item = QTableWidgetItem(str(_value(node, "description", "-")))
            desc_item.setFlags(desc_item.flags() | Qt.ItemFlag.ItemIsDragEnabled | Qt.ItemFlag.ItemIsDropEnabled)
            self._flow_table.setItem(row, 4, desc_item)
        self._loading_flow_editor = False
        if snapshot is None:
            self._flow_summary_lbl.setText("请选择策略后生成流程预演。")
            return
        self._flow_summary_lbl.setText(str(_value(snapshot, "summary", "") or "流程预演已刷新。"))


__all__ = ["OpsPolicyFlowMixin"]
