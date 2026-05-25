"""GUI localization fix helpers for the project health page."""

from __future__ import annotations

import logging
import sys
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QTableWidgetItem

from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.utils.ops_feature_hub import (
    apply_gui_localization_fix_candidates,
    build_gui_localization_fix_candidates,
    list_gui_localization_fix_candidates,
    run_gui_localization_audit,
)

logger = logging.getLogger(__name__)


def _gui_fix_callable(page, name: str, fallback: Callable) -> Callable:
    module = sys.modules.get(page.__class__.__module__)
    return getattr(module, name, fallback)


def _run_gui_localization_audit(self) -> None:
    try:
        report = _gui_fix_callable(self, "run_gui_localization_audit", run_gui_localization_audit)(project_root=self._project_root)
    except Exception as exc:
        logger.exception("GUI 中文化巡检失败")
        ToastNotification.show_message(f"GUI 中文化巡检失败: {exc}", level="ERROR")
        return
    text = self._read_markdown_report(report.markdown_path, "GUI 中文化巡检报告")
    if text is None:
        return
    self._detail_text.setPlainText(text)
    self._status_lbl.setText(f"GUI 中文化巡检完成，疑似问题 {report.issue_count} 项")
    self._refresh_gui_fix_candidates()
    level = "WARN" if report.issue_count else "OK"
    ToastNotification.show_message(f"GUI 中文化巡检完成：{report.issue_count} 项需复核", level=level)

def _refresh_gui_fix_candidates(self, *_, select_id: str | None = None) -> None:
    if not hasattr(self, "_gui_fix_combo"):
        return
    self._gui_fix_candidates = _gui_fix_callable(self, "list_gui_localization_fix_candidates", list_gui_localization_fix_candidates)(project_root=self._project_root)
    current_id = select_id or self._gui_fix_combo.currentData()
    self._gui_fix_combo.blockSignals(True)
    self._gui_fix_combo.clear()
    for item in self._gui_fix_candidates:
        status = "已应用" if item.applied else f"待确认 {item.confidence:.0%}"
        label = f"{item.file_path}:{item.line_no} | {status}"
        self._gui_fix_combo.addItem(label, userData=item.candidate_id)
    self._gui_fix_combo.blockSignals(False)
    index = self._gui_fix_combo.findData(current_id)
    if index >= 0:
        self._gui_fix_combo.setCurrentIndex(index)
    elif self._gui_fix_combo.count():
        self._gui_fix_combo.setCurrentIndex(0)
    if hasattr(self, "_gui_fix_table"):
        self._gui_fix_table.setRowCount(len(self._gui_fix_candidates))
        for row, item in enumerate(self._gui_fix_candidates):
            check_item = QTableWidgetItem()
            check_item.setCheckState(
                Qt.CheckState.Checked if getattr(item, "selected", False) and not item.applied else Qt.CheckState.Unchecked
            )
            check_item.setData(Qt.ItemDataRole.UserRole, item.candidate_id)
            self._gui_fix_table.setItem(row, 0, check_item)
            values = [
                item.file_path,
                str(item.line_no),
                item.source_text,
                item.suggested_text,
                f"{item.confidence:.0%}",
                "已应用" if item.applied else "待确认",
            ]
            for col, value in enumerate(values, start=1):
                cell = QTableWidgetItem(value)
                if col == 1:
                    cell.setData(Qt.ItemDataRole.UserRole, item.candidate_id)
                self._gui_fix_table.setItem(row, col, cell)
        for row in range(self._gui_fix_table.rowCount()):
            item = self._gui_fix_table.item(row, 1)
            if item and item.data(Qt.ItemDataRole.UserRole) == self._gui_fix_combo.currentData():
                self._gui_fix_table.selectRow(row)
                break

def _selected_gui_fix_candidate(self):
    if hasattr(self, "_gui_fix_table") and self._gui_fix_table.selectedItems():
        row = self._gui_fix_table.selectedItems()[0].row()
        table_item = self._gui_fix_table.item(row, 1)
        candidate_id = table_item.data(Qt.ItemDataRole.UserRole) if table_item else None
    else:
        candidate_id = None
    if candidate_id is None:
        candidate_id = self._gui_fix_combo.currentData() if hasattr(self, "_gui_fix_combo") else None
    for item in self._gui_fix_candidates:
        if item.candidate_id == candidate_id:
            return item
    return None

def _checked_gui_fix_candidate_ids(self) -> list[str]:
    if not hasattr(self, "_gui_fix_table"):
        return []
    checked: list[str] = []
    for row in range(self._gui_fix_table.rowCount()):
        item = self._gui_fix_table.item(row, 0)
        if item and item.checkState() == Qt.CheckState.Checked:
            checked.append(str(item.data(Qt.ItemDataRole.UserRole) or ""))
    return [item for item in checked if item]

def _select_all_pending_gui_fixes(self) -> None:
    if not hasattr(self, "_gui_fix_table"):
        return
    for row in range(self._gui_fix_table.rowCount()):
        status_item = self._gui_fix_table.item(row, 6)
        check_item = self._gui_fix_table.item(row, 0)
        if not status_item or not check_item:
            continue
        check_item.setCheckState(
            Qt.CheckState.Unchecked if status_item.text() == "已应用" else Qt.CheckState.Checked
        )
    ToastNotification.show_message("已勾选全部未应用候选", level="OK")

def _apply_checked_gui_fixes(self) -> None:
    candidate_ids = self._checked_gui_fix_candidate_ids()
    if not candidate_ids:
        ToastNotification.show_message("请先勾选需要应用的候选项", level="INFO")
        return
    updated = _gui_fix_callable(self, "apply_gui_localization_fix_candidates", apply_gui_localization_fix_candidates)(
        project_root=self._project_root,
        candidate_ids=candidate_ids,
    )
    self._refresh_gui_fix_candidates(select_id=updated[0].candidate_id if updated else None)
    self._refresh_health(show_toast=False)
    if not updated:
        ToastNotification.show_message("勾选候选未被应用，可能已经处理过", level="WARN")
        return
    self._preview_selected_gui_fix()
    ToastNotification.show_message(f"已应用 {len(updated)} 条勾选的中文化修复候选", level="OK")

def _build_gui_fix_candidates(self) -> None:
    try:
        candidates = _gui_fix_callable(self, "build_gui_localization_fix_candidates", build_gui_localization_fix_candidates)(
            project_root=self._project_root,
            new_files_only=bool(getattr(self, "_gui_fix_new_only_chk", None) and self._gui_fix_new_only_chk.isChecked()),
        )
    except Exception as exc:
        logger.exception("生成中文化修复候选失败")
        ToastNotification.show_message(f"生成中文化修复候选失败: {exc}", level="ERROR")
        return
    self._refresh_gui_fix_candidates(select_id=candidates[0].candidate_id if candidates else None)
    if candidates:
        self._preview_selected_gui_fix()
    self._status_lbl.setText(f"中文化自动修复候选已生成：{len(candidates)} 项")
    ToastNotification.show_message(f"中文化修复候选已生成：{len(candidates)} 项", level="OK")

def _preview_selected_gui_fix(self) -> None:
    item = self._selected_gui_fix_candidate()
    if item is None:
        ToastNotification.show_message("暂无中文化修复候选", level="INFO")
        return
    self._detail_text.setPlainText(
        "\n".join(
            [
                "中文化自动修复候选预览",
                "",
                f"位置：{item.file_path}:{item.line_no}",
                f"置信度：{item.confidence:.0%}",
                f"疑似英文：{', '.join(item.english_terms) or '-'}",
                "",
                "原文：",
                item.source_text,
                "",
                "建议：",
                item.suggested_text,
            ]
        )
    )
    self._status_lbl.setText(f"已预览中文化修复候选：{item.file_path}:{item.line_no}")

def _apply_selected_gui_fix(self) -> None:
    item = self._selected_gui_fix_candidate()
    if item is None:
        ToastNotification.show_message("请先选择一个中文化修复候选", level="INFO")
        return
    updated = _gui_fix_callable(self, "apply_gui_localization_fix_candidates", apply_gui_localization_fix_candidates)(
        project_root=self._project_root,
        candidate_ids=[item.candidate_id],
    )
    self._refresh_gui_fix_candidates(select_id=item.candidate_id)
    self._refresh_health(show_toast=False)
    if not updated:
        ToastNotification.show_message("当前候选未应用，可能已被处理", level="WARN")
        return
    self._preview_selected_gui_fix()
    ToastNotification.show_message("中文化修复已写回源码", level="OK")

def _apply_all_gui_fixes(self) -> None:
    updated = _gui_fix_callable(self, "apply_gui_localization_fix_candidates", apply_gui_localization_fix_candidates)(project_root=self._project_root)
    self._refresh_gui_fix_candidates()
    self._refresh_health(show_toast=False)
    if not updated:
        ToastNotification.show_message("暂无可应用的中文化修复候选", level="INFO")
        return
    self._status_lbl.setText(f"已应用 {len(updated)} 项中文化修复候选")
    ToastNotification.show_message(f"已应用 {len(updated)} 项中文化修复候选", level="OK")


_GUI_FIX_METHODS = (
    "_run_gui_localization_audit",
    "_refresh_gui_fix_candidates",
    "_selected_gui_fix_candidate",
    "_checked_gui_fix_candidate_ids",
    "_select_all_pending_gui_fixes",
    "_apply_checked_gui_fixes",
    "_build_gui_fix_candidates",
    "_preview_selected_gui_fix",
    "_apply_selected_gui_fix",
    "_apply_all_gui_fixes",
)


def install_project_health_page_gui_fixes(page_cls) -> None:
    for name in _GUI_FIX_METHODS:
        setattr(page_cls, name, globals()[name])


__all__ = ["install_project_health_page_gui_fixes"]
