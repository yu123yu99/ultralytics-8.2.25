"""GUI localization fix helpers for the project health page."""

from __future__ import annotations

import logging
import math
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


def _set_status_label(self, text: str, object_name: str = "MutedText") -> None:
    self._status_lbl.setText(text)
    self._status_lbl.setStyleSheet("")
    self._status_lbl.setObjectName(object_name)
    self._status_lbl.style().unpolish(self._status_lbl)
    self._status_lbl.style().polish(self._status_lbl)


def _show_gui_fix_warning(self, message: str, *, level: str = "INFO") -> None:
    self._detail_text.setPlainText(message)
    _set_status_label(self, message, "StatusWarningLabel")
    ToastNotification.show_message(message, level=level)


def _show_gui_fix_error(self, message: str) -> None:
    self._detail_text.setPlainText(message)
    _set_status_label(self, message, "StatusErrorLabel")
    ToastNotification.show_message(message, level="ERROR")


def _has_gui_fix_refresh_error(self) -> bool:
    detail_text = (
        self._detail_text.toPlainText() if hasattr(self, "_detail_text") else ""
    )
    return detail_text.startswith(
        (
            "GUI 中文化修复候选刷新失败:",
            "GUI 中文化修复候选渲染失败:",
        )
    )


def _gui_fix_callable(page, name: str, fallback: Callable) -> Callable:
    module = sys.modules.get(page.__class__.__module__)
    return getattr(module, name, fallback)


def _format_gui_fix_confidence(value) -> str:
    if isinstance(value, bool):
        return "未知"
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return "未知"
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        return "未知"
    return f"{confidence:.0%}"


def _format_gui_fix_terms(value) -> str:
    if value is None:
        return "-"
    values = [value] if isinstance(value, str) else value
    try:
        terms = [str(item).strip() for item in values if str(item).strip()]
    except TypeError:
        return "-"
    return ", ".join(terms) or "-"


def _run_gui_localization_audit(self) -> None:
    try:
        report = _gui_fix_callable(
            self, "run_gui_localization_audit", run_gui_localization_audit
        )(project_root=self._project_root)
    except Exception as exc:
        logger.exception("GUI 中文化巡检失败")
        message = f"GUI 中文化巡检失败: {exc}"
        self._detail_text.setPlainText(message)
        _set_status_label(self, message, "StatusErrorLabel")
        ToastNotification.show_message(message, level="ERROR")
        return
    text = self._read_markdown_report(report.markdown_path, "GUI 中文化巡检报告")
    if text is None:
        return
    self._detail_text.setPlainText(text)
    _set_status_label(self, f"GUI 中文化巡检完成，疑似问题 {report.issue_count} 项")
    if not self._refresh_gui_fix_candidates():
        return
    level = "WARN" if report.issue_count else "OK"
    ToastNotification.show_message(
        f"GUI 中文化巡检完成：{report.issue_count} 项需复核", level=level
    )


def _refresh_gui_fix_candidates(self, *_, select_id: str | None = None) -> bool:
    if not hasattr(self, "_gui_fix_combo"):
        return False
    recovering_from_error = _has_gui_fix_refresh_error(self)
    try:
        self._gui_fix_candidates = _gui_fix_callable(
            self,
            "list_gui_localization_fix_candidates",
            list_gui_localization_fix_candidates,
        )(project_root=self._project_root)
    except Exception as exc:
        logger.exception("刷新 GUI 中文化修复候选失败")
        self._gui_fix_candidates = []
        self._gui_fix_combo.blockSignals(True)
        try:
            self._gui_fix_combo.clear()
        finally:
            self._gui_fix_combo.blockSignals(False)
        if hasattr(self, "_gui_fix_table"):
            self._gui_fix_table.setRowCount(0)
        message = f"GUI 中文化修复候选刷新失败: {exc}"
        self._detail_text.setPlainText(message)
        _set_status_label(self, message, "StatusErrorLabel")
        ToastNotification.show_message(message, level="ERROR")
        return False
    current_id = select_id or self._gui_fix_combo.currentData()
    try:
        self._gui_fix_combo.blockSignals(True)
        try:
            self._gui_fix_combo.clear()
            for item in self._gui_fix_candidates:
                confidence_text = _format_gui_fix_confidence(item.confidence)
                status = "已应用" if item.applied else f"待确认 {confidence_text}"
                label = f"{item.file_path}:{item.line_no} | {status}"
                self._gui_fix_combo.addItem(label, userData=item.candidate_id)
        finally:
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
                    Qt.CheckState.Checked
                    if getattr(item, "selected", False) and not item.applied
                    else Qt.CheckState.Unchecked
                )
                check_item.setData(Qt.ItemDataRole.UserRole, item.candidate_id)
                self._gui_fix_table.setItem(row, 0, check_item)
                values = [
                    item.file_path,
                    str(item.line_no),
                    item.source_text,
                    item.suggested_text,
                    _format_gui_fix_confidence(item.confidence),
                    "已应用" if item.applied else "待确认",
                ]
                for col, value in enumerate(values, start=1):
                    cell = QTableWidgetItem(value)
                    if col == 1:
                        cell.setData(Qt.ItemDataRole.UserRole, item.candidate_id)
                    self._gui_fix_table.setItem(row, col, cell)
            for row in range(self._gui_fix_table.rowCount()):
                item = self._gui_fix_table.item(row, 1)
                if (
                    item
                    and item.data(Qt.ItemDataRole.UserRole)
                    == self._gui_fix_combo.currentData()
                ):
                    self._gui_fix_table.selectRow(row)
                    break
        if recovering_from_error and not self._gui_fix_candidates:
            self._detail_text.setPlainText(
                "暂无中文化修复候选，请先运行 GUI 中文化巡检或生成修复建议。"
            )
            _set_status_label(
                self, "GUI 中文化修复候选已刷新：0 项", "StatusWarningLabel"
            )
    except Exception as exc:
        logger.exception("渲染 GUI 中文化修复候选失败")
        self._gui_fix_candidates = []
        self._gui_fix_combo.blockSignals(True)
        try:
            self._gui_fix_combo.clear()
        finally:
            self._gui_fix_combo.blockSignals(False)
        if hasattr(self, "_gui_fix_table"):
            self._gui_fix_table.setRowCount(0)
        message = f"GUI 中文化修复候选渲染失败: {exc}"
        self._detail_text.setPlainText(message)
        _set_status_label(self, message, "StatusErrorLabel")
        ToastNotification.show_message(message, level="ERROR")
        return False
    return True


def _selected_gui_fix_candidate(self):
    if hasattr(self, "_gui_fix_table") and self._gui_fix_table.selectedItems():
        row = self._gui_fix_table.selectedItems()[0].row()
        table_item = self._gui_fix_table.item(row, 1)
        candidate_id = table_item.data(Qt.ItemDataRole.UserRole) if table_item else None
    else:
        candidate_id = None
    if candidate_id is None:
        candidate_id = (
            self._gui_fix_combo.currentData()
            if hasattr(self, "_gui_fix_combo")
            else None
        )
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
            Qt.CheckState.Unchecked
            if status_item.text() == "已应用"
            else Qt.CheckState.Checked
        )
    ToastNotification.show_message("已勾选全部未应用候选", level="OK")


def _apply_checked_gui_fixes(self) -> None:
    candidate_ids = self._checked_gui_fix_candidate_ids()
    if not candidate_ids:
        _show_gui_fix_warning(self, "请先勾选需要应用的候选项")
        return
    try:
        updated = _gui_fix_callable(
            self,
            "apply_gui_localization_fix_candidates",
            apply_gui_localization_fix_candidates,
        )(
            project_root=self._project_root,
            candidate_ids=candidate_ids,
        )
    except Exception as exc:
        logger.exception("应用勾选中文化修复候选失败")
        message = f"应用中文化修复候选失败: {exc}"
        _show_gui_fix_error(self, message)
        return
    if not self._refresh_gui_fix_candidates(
        select_id=updated[0].candidate_id if updated else None
    ):
        return
    self._refresh_health(show_toast=False)
    if not updated:
        _show_gui_fix_warning(self, "勾选候选未被应用，可能已经处理过", level="WARN")
        return
    if not self._preview_selected_gui_fix():
        return
    ToastNotification.show_message(
        f"已应用 {len(updated)} 条勾选的中文化修复候选", level="OK"
    )


def _build_gui_fix_candidates(self) -> None:
    try:
        candidates = _gui_fix_callable(
            self,
            "build_gui_localization_fix_candidates",
            build_gui_localization_fix_candidates,
        )(
            project_root=self._project_root,
            new_files_only=bool(
                getattr(self, "_gui_fix_new_only_chk", None)
                and self._gui_fix_new_only_chk.isChecked()
            ),
        )
    except Exception as exc:
        logger.exception("生成中文化修复候选失败")
        message = f"生成中文化修复候选失败: {exc}"
        self._detail_text.setPlainText(message)
        _set_status_label(self, message, "StatusErrorLabel")
        ToastNotification.show_message(message, level="ERROR")
        return
    if not self._refresh_gui_fix_candidates(
        select_id=candidates[0].candidate_id if candidates else None
    ):
        return
    if candidates and not self._preview_selected_gui_fix():
        return
    message = f"中文化自动修复候选已生成：{len(candidates)} 项"
    if not candidates:
        self._detail_text.setPlainText(f"{message}。")
    _set_status_label(self, message)
    ToastNotification.show_message(
        f"中文化修复候选已生成：{len(candidates)} 项", level="OK"
    )


def _preview_selected_gui_fix(self) -> bool:
    item = self._selected_gui_fix_candidate()
    if item is None:
        _show_gui_fix_warning(self, "暂无中文化修复候选")
        return False
    try:
        preview = "\n".join(
            [
                "中文化自动修复候选预览",
                "",
                f"位置：{item.file_path}:{item.line_no}",
                f"置信度：{_format_gui_fix_confidence(item.confidence)}",
                f"疑似英文：{_format_gui_fix_terms(getattr(item, 'english_terms', None))}",
                "",
                "原文：",
                item.source_text,
                "",
                "建议：",
                item.suggested_text,
            ]
        )
        status_text = f"已预览中文化修复候选：{item.file_path}:{item.line_no}"
        self._detail_text.setPlainText(preview)
        _set_status_label(self, status_text)
    except Exception as exc:
        logger.exception("预览中文化修复候选失败")
        message = f"预览中文化修复候选失败: {exc}"
        self._detail_text.setPlainText(message)
        _set_status_label(self, message, "StatusErrorLabel")
        ToastNotification.show_message(message, level="ERROR")
        return False
    return True


def _apply_selected_gui_fix(self) -> None:
    item = self._selected_gui_fix_candidate()
    if item is None:
        _show_gui_fix_warning(self, "请先选择一个中文化修复候选")
        return
    try:
        updated = _gui_fix_callable(
            self,
            "apply_gui_localization_fix_candidates",
            apply_gui_localization_fix_candidates,
        )(
            project_root=self._project_root,
            candidate_ids=[item.candidate_id],
        )
    except Exception as exc:
        logger.exception("应用中文化修复候选失败")
        message = f"应用中文化修复候选失败: {exc}"
        _show_gui_fix_error(self, message)
        return
    if not self._refresh_gui_fix_candidates(select_id=item.candidate_id):
        return
    self._refresh_health(show_toast=False)
    if not updated:
        _show_gui_fix_warning(self, "当前候选未应用，可能已被处理", level="WARN")
        return
    if not self._preview_selected_gui_fix():
        return
    ToastNotification.show_message("中文化修复已写回源码", level="OK")


def _apply_all_gui_fixes(self) -> None:
    try:
        updated = _gui_fix_callable(
            self,
            "apply_gui_localization_fix_candidates",
            apply_gui_localization_fix_candidates,
        )(project_root=self._project_root)
    except Exception as exc:
        logger.exception("应用全部中文化修复候选失败")
        message = f"应用中文化修复候选失败: {exc}"
        _show_gui_fix_error(self, message)
        return
    if not self._refresh_gui_fix_candidates():
        return
    self._refresh_health(show_toast=False)
    if not updated:
        _show_gui_fix_warning(self, "暂无可应用的中文化修复候选")
        return
    message = f"已应用 {len(updated)} 项中文化修复候选"
    self._detail_text.setPlainText(f"{message}。")
    _set_status_label(self, message)
    ToastNotification.show_message(message, level="OK")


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
