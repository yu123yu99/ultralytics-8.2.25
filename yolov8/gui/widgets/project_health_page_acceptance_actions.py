#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Field acceptance report actions for ProjectHealthPage."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from PySide6.QtCore import QUrl

from yolov8.gui.widgets.acceptance_report_lifecycle_worker import (
    AcceptanceReportLifecycleThread,
)
from yolov8.utils.ops_feature_hub import (
    archive_field_acceptance_report,
    build_field_acceptance_report_preview,
    export_field_acceptance_report,
    list_field_acceptance_reports,
    update_field_acceptance_report,
)


logger = logging.getLogger(__name__)

_LIFECYCLE_ACTIONS = {
    "generate": ("导出现场交付验收报告", "一页验收报告", "取消验收报告生成"),
    "update": ("保存验收报告", "保存签字/备注", "取消保存"),
    "archive": ("归档验收报告", "归档报告", "取消归档"),
}


def _project_health_facade():
    module = sys.modules.get("yolov8.gui.widgets.project_health_page")
    if module is None:
        from yolov8.gui.widgets import project_health_page as module
    return module


def _project_health_callable(name: str, fallback):
    return getattr(_project_health_facade(), name, fallback)


def _set_status_label(self, text: str, object_name: str = "MutedText") -> None:
        self._status_lbl.setText(text)
        self._status_lbl.setStyleSheet("")
        self._status_lbl.setObjectName(object_name)
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)


def _show_acceptance_warning(self, message: str, *, level: str = "INFO") -> None:
        self._detail_text.setPlainText(message)
        _set_status_label(self, message, "StatusWarningLabel")
        _project_health_facade().ToastNotification.show_message(message, level=level)


def _show_acceptance_error(self, message: str) -> None:
        self._detail_text.setPlainText(message)
        _set_status_label(self, message, "StatusErrorLabel")
        _project_health_facade().ToastNotification.show_message(message, level="ERROR")


def _has_acceptance_refresh_error(self) -> bool:
        detail_text = self._detail_text.toPlainText() if hasattr(self, "_detail_text") else ""
        return detail_text.startswith(
            (
                "验收报告台账刷新失败:",
                "验收报告台账渲染失败:",
            )
        )


def _acceptance_thread_running(self) -> bool:
        thread = getattr(self, "_acceptance_lifecycle_thread", None)
        if thread is None:
            return False
        try:
            return bool(thread.isRunning())
        except RuntimeError:
            return False


def _acceptance_action_button(self, action: str):
        return {
            "generate": getattr(self, "_acceptance_btn", None),
            "update": getattr(self, "_acceptance_save_btn", None),
            "archive": getattr(self, "_acceptance_archive_btn", None),
        }.get(action)


def _acceptance_menu_action(self):
        return getattr(self, "_more_action_entries", {}).get("一页验收报告")


def _set_acceptance_controls_busy(self, *, action: str = "", cancelling: bool = False) -> None:
        busy = bool(action)
        active_button = _acceptance_action_button(self, action)
        controls = (
            getattr(self, "_acceptance_btn", None),
            getattr(self, "_acceptance_reload_btn", None),
            getattr(self, "_acceptance_load_btn", None),
            getattr(self, "_acceptance_save_btn", None),
            getattr(self, "_acceptance_pdf_btn", None),
            getattr(self, "_acceptance_archive_btn", None),
            getattr(self, "_acceptance_center_combo", None),
            getattr(self, "_acceptance_signature_combo", None),
            getattr(self, "_acceptance_signer_edit", None),
            getattr(self, "_acceptance_note_edit", None),
        )
        for control in controls:
            if control is not None:
                control.setEnabled(not busy)
        if active_button is not None:
            active_button.setEnabled(not cancelling)
        menu_action = _acceptance_menu_action(self)
        if menu_action is not None:
            menu_action.setEnabled(not busy or (action == "generate" and not cancelling))
            menu_action.setText(
                _LIFECYCLE_ACTIONS[action][2]
                if action == "generate"
                else _LIFECYCLE_ACTIONS["generate"][1]
            )


def _start_acceptance_lifecycle(self, action: str, operation, *, args=(), kwargs=None) -> None:
        thread = getattr(self, "_acceptance_lifecycle_thread", None)
        if _acceptance_thread_running(self):
            if action == self._acceptance_lifecycle_action:
                thread.cancel()
                _set_acceptance_controls_busy(self, action=action, cancelling=True)
                _set_status_label(self, f"正在取消{_LIFECYCLE_ACTIONS[action][0]}...")
            else:
                _show_acceptance_warning(self, "另一项验收报告任务正在执行，请等待其完成", level="WARN")
            return
        worker_class = getattr(
            _project_health_facade(),
            "AcceptanceReportLifecycleThread",
            AcceptanceReportLifecycleThread,
        )
        thread = worker_class(
            operation,
            args=args,
            kwargs=kwargs,
            parent=self,
        )
        thread.progress_changed.connect(self._on_acceptance_lifecycle_progress)
        thread.completed.connect(self._on_acceptance_lifecycle_completed)
        thread.failed.connect(self._on_acceptance_lifecycle_failed)
        thread.cancelled.connect(self._on_acceptance_lifecycle_cancelled)
        thread.finished.connect(self._on_acceptance_lifecycle_finished)
        self._acceptance_lifecycle_thread = thread
        self._acceptance_lifecycle_action = action
        active_button = _acceptance_action_button(self, action)
        if active_button is not None:
            active_button.setText(_LIFECYCLE_ACTIONS[action][2])
        _set_acceptance_controls_busy(self, action=action)
        _set_status_label(self, f"正在{_LIFECYCLE_ACTIONS[action][0]}...")
        thread.start()


def _on_acceptance_lifecycle_progress(self, _percent: int, message: str) -> None:
        _set_status_label(self, message)


def _on_acceptance_lifecycle_completed(self, record) -> None:
        action = self._acceptance_lifecycle_action
        if action == "generate":
            text = self._read_markdown_report(record.markdown_path, "现场交付验收报告")
            if text is None:
                return
            self._detail_text.setPlainText(text)
            _set_status_label(self, f"现场交付验收报告已导出: {record.markdown_path}")
            if not self._refresh_acceptance_reports(select_report_id=record.report_id):
                return
            _project_health_facade().ToastNotification.show_message(
                "现场运行一页交付验收报告已导出",
                level="OK",
            )
            return
        if not self._refresh_acceptance_reports(select_report_id=record.report_id):
            return
        if not self._load_selected_acceptance_report():
            return
        message = "验收报告签字与备注已保存" if action == "update" else "验收报告已归档"
        _project_health_facade().ToastNotification.show_message(message, level="OK")


def _on_acceptance_lifecycle_failed(self, exc: Exception) -> None:
        action_label = _LIFECYCLE_ACTIONS.get(
            self._acceptance_lifecycle_action,
            ("执行验收报告任务", "", ""),
        )[0]
        logger.error(
            "%s失败",
            action_label,
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        _show_acceptance_error(self, f"{action_label}失败: {exc}")


def _on_acceptance_lifecycle_cancelled(self) -> None:
        action_label = _LIFECYCLE_ACTIONS.get(
            self._acceptance_lifecycle_action,
            ("验收报告任务", "", ""),
        )[0]
        _show_acceptance_warning(self, f"{action_label}已取消", level="WARN")


def _on_acceptance_lifecycle_finished(self) -> None:
        thread = self._acceptance_lifecycle_thread
        action = self._acceptance_lifecycle_action
        self._acceptance_lifecycle_thread = None
        self._acceptance_lifecycle_action = ""
        active_button = _acceptance_action_button(self, action)
        if active_button is not None and action in _LIFECYCLE_ACTIONS:
            active_button.setText(_LIFECYCLE_ACTIONS[action][1])
        _set_acceptance_controls_busy(self)
        if thread is not None:
            thread.deleteLater()


def _export_field_acceptance_report(self) -> None:
        _start_acceptance_lifecycle(
            self,
            "generate",
            _project_health_callable("export_field_acceptance_report", export_field_acceptance_report),
            kwargs={"project_root": self._project_root},
        )


def _refresh_acceptance_reports(self, *_, select_report_id: str | None = None) -> bool:
        if not hasattr(self, "_acceptance_center_combo"):
            return False
        recovering_from_error = _has_acceptance_refresh_error(self)
        try:
            self._acceptance_reports = _project_health_callable(
                'list_field_acceptance_reports',
                list_field_acceptance_reports,
            )(project_root=self._project_root)
        except Exception as exc:
            logger.exception("刷新验收报告台账失败")
            self._acceptance_reports = []
            self._acceptance_center_combo.blockSignals(True)
            try:
                self._acceptance_center_combo.clear()
            finally:
                self._acceptance_center_combo.blockSignals(False)
            message = f"验收报告台账刷新失败: {exc}"
            self._detail_text.setPlainText(message)
            _set_status_label(self, message, "StatusErrorLabel")
            _project_health_facade().ToastNotification.show_message(message, level="ERROR")
            return False
        current_id = select_report_id or self._acceptance_center_combo.currentData()
        try:
            self._acceptance_center_combo.blockSignals(True)
            try:
                self._acceptance_center_combo.clear()
                for record in self._acceptance_reports:
                    label = f"{record.generated_at} | {record.signature_status} | {Path(record.markdown_path).name}"
                    self._acceptance_center_combo.addItem(label, userData=record.report_id)
            finally:
                self._acceptance_center_combo.blockSignals(False)
            index = self._acceptance_center_combo.findData(current_id)
            if index >= 0:
                self._acceptance_center_combo.setCurrentIndex(index)
            elif self._acceptance_center_combo.count():
                self._acceptance_center_combo.setCurrentIndex(0)
            if recovering_from_error:
                report_count = len(self._acceptance_reports)
                if report_count:
                    self._detail_text.setPlainText(f"验收报告台账已刷新：{report_count} 份。请选择一份报告加载详情。")
                    _set_status_label(self, f"验收报告台账已刷新：{report_count} 份")
                else:
                    self._detail_text.setPlainText("暂无验收报告，请先导出现场运行一页交付验收报告。")
                    _set_status_label(self, "验收报告台账已刷新：0 份", "StatusWarningLabel")
        except Exception as exc:
            logger.exception("渲染验收报告台账失败")
            self._acceptance_reports = []
            self._acceptance_center_combo.blockSignals(True)
            try:
                self._acceptance_center_combo.clear()
            finally:
                self._acceptance_center_combo.blockSignals(False)
            message = f"验收报告台账渲染失败: {exc}"
            self._detail_text.setPlainText(message)
            _set_status_label(self, message, "StatusErrorLabel")
            _project_health_facade().ToastNotification.show_message(message, level="ERROR")
            return False
        return True


def _selected_acceptance_report(self):
        report_id = self._acceptance_center_combo.currentData() if hasattr(self, "_acceptance_center_combo") else None
        for record in self._acceptance_reports:
            if record.report_id == report_id:
                return record
        return None


def _render_acceptance_report_detail(self, record) -> str:
        signature_status = record.signature_status
        signed_by = record.signed_by or ""
        note = record.note or ""
        preview = _project_health_callable(
            'build_field_acceptance_report_preview',
            build_field_acceptance_report_preview,
        )(record)
        report_name = Path(record.markdown_path).name
        if hasattr(self, "_acceptance_signature_combo"):
            index = self._acceptance_signature_combo.findData(signature_status)
            self._acceptance_signature_combo.setCurrentIndex(index if index >= 0 else 0)
        if hasattr(self, "_acceptance_signer_edit"):
            self._acceptance_signer_edit.setText(signed_by)
        if hasattr(self, "_acceptance_note_edit"):
            self._acceptance_note_edit.setText(note)
        self._detail_text.setPlainText(preview)
        return report_name


def _load_selected_acceptance_report(self) -> bool:
        record = self._selected_acceptance_report()
        if record is None:
            _show_acceptance_warning(self, "暂无可加载的验收报告")
            return False
        try:
            report_name = _render_acceptance_report_detail(self, record)
            _set_status_label(self, f"已加载验收报告：{report_name}")
        except Exception as exc:
            logger.exception("加载验收报告详情失败")
            message = f"加载验收报告详情失败: {exc}"
            self._detail_text.setPlainText(message)
            _set_status_label(self, message, "StatusErrorLabel")
            _project_health_facade().ToastNotification.show_message(message, level="ERROR")
            return False
        return True


def _save_acceptance_report_meta(self) -> None:
        record = self._selected_acceptance_report()
        if record is None:
            _show_acceptance_warning(self, "请先选择一份验收报告")
            return
        _start_acceptance_lifecycle(
            self,
            "update",
            _project_health_callable("update_field_acceptance_report", update_field_acceptance_report),
            args=(record.report_id,),
            kwargs={
                "project_root": self._project_root,
                "signature_status": self._acceptance_signature_combo.currentData()
                or self._acceptance_signature_combo.currentText(),
                "signed_by": self._acceptance_signer_edit.text().strip(),
                "note": self._acceptance_note_edit.text().strip(),
            },
        )


def _export_selected_acceptance_pdf(self) -> None:
        record = self._selected_acceptance_report()
        if record is None:
            _show_acceptance_warning(self, "请先选择一份验收报告")
            return
        pdf_path = Path(record.pdf_path) if record.pdf_path else None
        if not pdf_path or not pdf_path.is_file():
            _show_acceptance_warning(self, "当前验收报告尚未生成 PDF", level="WARN")
            return
        opened = _project_health_facade().QDesktopServices.openUrl(QUrl.fromLocalFile(str(pdf_path.parent)))
        if not opened:
            message = f"无法打开验收报告 PDF 所在目录: {pdf_path.parent}"
            _show_acceptance_error(self, message)
            return
        try:
            _render_acceptance_report_detail(self, record)
        except Exception as exc:
            logger.exception("恢复验收报告详情失败")
            message = f"恢复验收报告详情失败: {exc}"
            _show_acceptance_error(self, message)
            return
        _set_status_label(self, f"验收报告 PDF 所在目录：{pdf_path.parent}")
        _project_health_facade().ToastNotification.show_message("已打开验收报告 PDF 所在目录", level="OK")


def _archive_selected_acceptance_report(self) -> None:
        record = self._selected_acceptance_report()
        if record is None:
            _show_acceptance_warning(self, "请先选择一份验收报告")
            return
        _start_acceptance_lifecycle(
            self,
            "archive",
            _project_health_callable("archive_field_acceptance_report", archive_field_acceptance_report),
            args=(record.report_id,),
            kwargs={"project_root": self._project_root},
        )


_ACCEPTANCE_METHODS = (
    "_export_field_acceptance_report",
    "_refresh_acceptance_reports",
    "_selected_acceptance_report",
    "_load_selected_acceptance_report",
    "_save_acceptance_report_meta",
    "_export_selected_acceptance_pdf",
    "_archive_selected_acceptance_report",
    "_on_acceptance_lifecycle_progress",
    "_on_acceptance_lifecycle_completed",
    "_on_acceptance_lifecycle_failed",
    "_on_acceptance_lifecycle_cancelled",
    "_on_acceptance_lifecycle_finished",
)


def install_project_health_page_acceptance_actions(page_cls) -> None:
    for name in _ACCEPTANCE_METHODS:
        setattr(page_cls, name, globals()[name])
