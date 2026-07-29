#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立验收报告中心页面。"""
from __future__ import annotations

import logging
import math
import time
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.acceptance_bundle_export_worker import (
    AcceptanceBundleExportThread,
)
from yolov8.gui.widgets.acceptance_report_lifecycle_worker import (
    AcceptanceReportLifecycleThread,
)
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.ui_components import set_table_empty_state
from yolov8.utils.ops_feature_hub import (
    archive_field_acceptance_report,
    build_field_acceptance_report_preview,
    export_field_acceptance_report,
    export_field_acceptance_report_bundle,
    query_field_acceptance_reports,
    update_field_acceptance_report,
)


logger = logging.getLogger(__name__)

_LIFECYCLE_ACTIONS = {
    "generate": ("生成验收报告", "生成新验收报告", "取消生成"),
    "update": ("保存验收报告签字信息", "保存签字信息", "取消保存"),
    "archive": ("归档验收报告", "归档当前报告", "取消归档"),
}


class AcceptanceReportCenterPage(QWidget):
    """独立验收报告中心。"""

    def __init__(self, parent=None, project_root: Path | None = None) -> None:
        super().__init__(parent)
        self._project_root = project_root
        self._reports = []
        self._navigation_context: dict = {}
        self._bundle_thread: AcceptanceBundleExportThread | None = None
        self._lifecycle_thread: AcceptanceReportLifecycleThread | None = None
        self._lifecycle_action = ""
        self._bundle_shutdown_timeout_ms = get_gui_int_default(
            "acceptance_report_center.background_thread_shutdown_timeout_ms"
        )
        self._build_ui()
        self._refresh_reports()

    def _set_status(self, text: str, object_name: str = "MutedText") -> None:
        self._status_lbl.setText(text)
        self._status_lbl.setStyleSheet("")
        self._status_lbl.setObjectName(object_name)
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)

    def _set_empty_report_view(self, message: str) -> None:
        self._reports = []
        self._table.setRowCount(0)
        set_table_empty_state(self._table, True, title="验收报告加载失败", message=message)
        self._detail_text.setPlainText(f"验收报告台账刷新失败：{message}")

    def _report_action_error(self, action_label: str, exc: Exception, *, reset_view: bool = False) -> None:
        logger.error(
            "[AcceptanceReportCenter] %s failed",
            action_label,
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        message = f"{action_label}失败：{exc}"
        if reset_view:
            self._set_empty_report_view(str(exc))
        self._set_status(message, "StatusErrorLabel")
        ToastNotification.show_message(message, level="ERROR")

    def _report_action_warning(self, message: str) -> None:
        self._set_status(message, "StatusWarningLabel")
        ToastNotification.show_message(message, level="WARN")

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("验收报告中心")
        title.setObjectName("PageTitle")
        title_box.addWidget(title)
        subtitle = QLabel("集中管理验收报告台账，支持检索、签字流转、归档查看与批量导出。")
        subtitle.setObjectName("MutedText")
        title_box.addWidget(subtitle)
        header.addLayout(title_box, 1)

        self._generate_btn = QPushButton("生成新验收报告")
        self._generate_btn.setObjectName("BtnSecondary")
        self._generate_btn.clicked.connect(self._on_generate_report)
        header.addWidget(self._generate_btn)

        self._refresh_btn = QPushButton("刷新台账")
        self._refresh_btn.setObjectName("BtnSecondary")
        self._refresh_btn.clicked.connect(self._refresh_reports)
        header.addWidget(self._refresh_btn)

        self._bundle_btn = QPushButton("批量导出")
        self._bundle_btn.setObjectName("BtnPrimary")
        self._bundle_btn.clicked.connect(self._on_export_bundle)
        self._bundle_btn.setMinimumWidth(self._bundle_btn.sizeHint().width())
        header.addWidget(self._bundle_btn)
        root.addLayout(header)

        filter_card = QFrame()
        filter_card.setObjectName("Card")
        filter_layout = QHBoxLayout(filter_card)
        filter_layout.setContentsMargins(10, 10, 10, 10)
        filter_layout.setSpacing(8)
        filter_layout.addWidget(QLabel("关键词"))
        self._keyword_edit = QLineEdit()
        self._keyword_edit.setPlaceholderText("报告编号、摘要、签字人、备注")
        self._keyword_edit.returnPressed.connect(self._refresh_reports)
        filter_layout.addWidget(self._keyword_edit, 2)

        filter_layout.addWidget(QLabel("签字状态"))
        self._signature_filter_combo = QComboBox()
        self._signature_filter_combo.addItem("全部状态", userData="")
        self._signature_filter_combo.addItem("待签字", userData="待签字")
        self._signature_filter_combo.addItem("已签字", userData="已签字")
        self._signature_filter_combo.addItem("已退回", userData="已退回")
        self._signature_filter_combo.currentIndexChanged.connect(self._refresh_reports)
        filter_layout.addWidget(self._signature_filter_combo)

        filter_layout.addWidget(QLabel("归档状态"))
        self._archive_filter_combo = QComboBox()
        self._archive_filter_combo.addItem("全部", userData="all")
        self._archive_filter_combo.addItem("仅未归档", userData="active")
        self._archive_filter_combo.addItem("仅已归档", userData="archived")
        self._archive_filter_combo.currentIndexChanged.connect(self._refresh_reports)
        filter_layout.addWidget(self._archive_filter_combo)
        root.addWidget(filter_card)

        table_card = QFrame()
        table_card.setObjectName("Card")
        table_layout = QVBoxLayout(table_card)
        table_layout.setContentsMargins(10, 10, 10, 10)
        table_layout.setSpacing(8)
        table_title = QLabel("报告台账")
        table_title.setObjectName("SectionTitle")
        table_layout.addWidget(table_title)
        self._table = QTableWidget(0, 8)
        self._table.setObjectName("DataTable")
        self._table.setHorizontalHeaderLabels(
            ["选择", "报告编号", "生成时间", "摘要", "签字状态", "签字人", "归档", "PDF"]
        )
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        for column in (0, 1, 2, 4, 5, 6, 7):
            self._table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self._table.itemSelectionChanged.connect(self._load_selected_report)
        table_layout.addWidget(self._table, 1)
        root.addWidget(table_card, 2)

        meta_card = QFrame()
        meta_card.setObjectName("Card")
        meta_layout = QVBoxLayout(meta_card)
        meta_layout.setContentsMargins(10, 10, 10, 10)
        meta_layout.setSpacing(8)
        meta_title = QLabel("签字与归档")
        meta_title.setObjectName("SectionTitle")
        meta_layout.addWidget(meta_title)

        row = QHBoxLayout()
        self._signature_combo = QComboBox()
        self._signature_combo.addItem("待签字", userData="待签字")
        self._signature_combo.addItem("已签字", userData="已签字")
        self._signature_combo.addItem("已退回", userData="已退回")
        row.addWidget(self._signature_combo)

        self._signer_edit = QLineEdit()
        self._signer_edit.setPlaceholderText("签字人")
        row.addWidget(self._signer_edit)

        self._note_edit = QLineEdit()
        self._note_edit.setPlaceholderText("备注")
        row.addWidget(self._note_edit, 1)
        meta_layout.addLayout(row)

        action_row = QHBoxLayout()
        self._save_btn = QPushButton("保存签字信息")
        self._save_btn.setObjectName("BtnPrimary")
        self._save_btn.clicked.connect(self._on_save_meta)
        action_row.addWidget(self._save_btn)

        self._pdf_btn = QPushButton("打开 PDF 目录")
        self._pdf_btn.setObjectName("BtnSecondary")
        self._pdf_btn.clicked.connect(self._on_open_pdf_dir)
        action_row.addWidget(self._pdf_btn)

        self._archive_btn = QPushButton("归档当前报告")
        self._archive_btn.setObjectName("BtnSecondary")
        self._archive_btn.clicked.connect(self._on_archive_report)
        action_row.addWidget(self._archive_btn)

        self._open_archive_btn = QPushButton("打开归档目录")
        self._open_archive_btn.setObjectName("BtnSecondary")
        self._open_archive_btn.clicked.connect(self._on_open_archive_dir)
        action_row.addWidget(self._open_archive_btn)
        action_row.addStretch()
        meta_layout.addLayout(action_row)
        root.addWidget(meta_card)

        detail_card = QFrame()
        detail_card.setObjectName("Card")
        detail_layout = QVBoxLayout(detail_card)
        detail_layout.setContentsMargins(10, 10, 10, 10)
        detail_layout.setSpacing(8)
        detail_title = QLabel("报告预览")
        detail_title.setObjectName("SectionTitle")
        detail_layout.addWidget(detail_title)
        self._detail_text = QTextEdit()
        self._detail_text.setObjectName("CodeDisplay")
        self._detail_text.setReadOnly(True)
        detail_layout.addWidget(self._detail_text, 1)
        root.addWidget(detail_card, 1)

        self._bundle_progress = QProgressBar()
        self._bundle_progress.setRange(0, 100)
        self._bundle_progress.setValue(0)
        self._bundle_progress.setTextVisible(False)
        root.addWidget(self._bundle_progress)

        self._status_lbl = QLabel("等待刷新验收报告台账")
        self._status_lbl.setObjectName("MutedText")
        root.addWidget(self._status_lbl)

    def _archived_filter(self) -> bool | None:
        value = self._archive_filter_combo.currentData()
        if value == "active":
            return False
        if value == "archived":
            return True
        return None

    def apply_navigation_context(self, context: dict | None) -> None:
        self._navigation_context = dict(context or {})
        report_id = str(self._navigation_context.get("report_id", "") or "")
        keyword = str(self._navigation_context.get("source_label", "") or self._navigation_context.get("site_name", "") or "")
        if keyword:
            self._keyword_edit.setText(keyword)
        self._refresh_reports(select_report_id=report_id)
        if self._navigation_context and not self._apply_navigation_context():
            self._report_action_warning("未找到深链上下文对应的验收报告。")

    def _apply_navigation_context(self) -> bool:
        context = self._navigation_context
        if not context or not self._reports:
            return False
        target_report_id = str(context.get("report_id", "") or "")
        target_keyword = str(context.get("source_label", "") or context.get("site_name", "") or "")
        if target_report_id:
            return self._select_report(target_report_id)
        if target_keyword:
            for record in self._reports:
                haystack = "\n".join([record.report_id, record.summary, record.note or "", record.signed_by or ""])
                if target_keyword in haystack:
                    return self._select_report(record.report_id)
        return False

    def _refresh_reports(self, *_args, select_report_id: str | None = None) -> None:
        try:
            self._reports = query_field_acceptance_reports(
                project_root=self._project_root,
                keyword=self._keyword_edit.text().strip(),
                signature_status=self._signature_filter_combo.currentData() or "",
                archived=self._archived_filter(),
            )
            self._table.setRowCount(len(self._reports))
            target_id = select_report_id
            for row_index, record in enumerate(self._reports):
                check_item = QTableWidgetItem()
                check_item.setCheckState(Qt.CheckState.Unchecked)
                check_item.setData(Qt.ItemDataRole.UserRole, record.report_id)
                self._table.setItem(row_index, 0, check_item)
                values = [
                    record.report_id,
                    record.generated_at,
                    record.summary,
                    record.signature_status,
                    record.signed_by or "-",
                    "已归档" if record.archived else "未归档",
                    "已生成" if record.pdf_path else "未生成",
                ]
                for col, value in enumerate(values, start=1):
                    item = QTableWidgetItem(value)
                    if col == 1:
                        item.setData(Qt.ItemDataRole.UserRole, record.report_id)
                    self._table.setItem(row_index, col, item)
            if self._reports:
                set_table_empty_state(self._table, False)
                target_id = target_id or self._reports[0].report_id
                if not self._select_report(target_id):
                    self._select_report(self._reports[0].report_id)
                self._apply_navigation_context()
            else:
                empty_message = "暂无符合筛选条件的验收报告。"
                set_table_empty_state(self._table, True, title="暂无验收报告", message=empty_message)
                self._detail_text.setPlainText(empty_message)
            self._set_status(f"验收报告台账已刷新：{len(self._reports)} 条记录")
        except Exception as exc:
            self._report_action_error("刷新验收报告台账", exc, reset_view=True)

    def _select_report(self, report_id: str) -> bool:
        for row in range(self._table.rowCount()):
            item = self._table.item(row, 1)
            if item and item.data(Qt.ItemDataRole.UserRole) == report_id:
                self._table.selectRow(row)
                self._load_selected_report()
                return True
        self._load_selected_report()
        return False

    def _selected_report(self):
        items = self._table.selectedItems()
        if not items:
            return None
        row = items[0].row()
        item = self._table.item(row, 1)
        report_id = item.data(Qt.ItemDataRole.UserRole) if item else ""
        for record in self._reports:
            if record.report_id == report_id:
                return record
        return None

    def _checked_report_ids(self) -> list[str]:
        checked: list[str] = []
        for row in range(self._table.rowCount()):
            item = self._table.item(row, 0)
            if item and item.checkState() == Qt.CheckState.Checked:
                checked.append(str(item.data(Qt.ItemDataRole.UserRole) or ""))
        return [item for item in checked if item]

    def _load_selected_report(self) -> None:
        record = self._selected_report()
        if record is None:
            return
        index = self._signature_combo.findData(record.signature_status)
        self._signature_combo.setCurrentIndex(index if index >= 0 else 0)
        self._signer_edit.setText(record.signed_by or "")
        self._note_edit.setText(record.note or "")
        self._detail_text.setPlainText(build_field_acceptance_report_preview(record))
        self._set_status(f"已加载验收报告：{Path(record.markdown_path).name}")

    def _on_generate_report(self) -> None:
        self._start_lifecycle_action(
            "generate",
            export_field_acceptance_report,
            kwargs={"project_root": self._project_root},
        )

    def _on_save_meta(self) -> None:
        record = self._selected_report()
        if record is None:
            self._report_action_warning("请先选择一份验收报告")
            return
        self._start_lifecycle_action(
            "update",
            update_field_acceptance_report,
            args=(record.report_id,),
            kwargs={
                "project_root": self._project_root,
                "signature_status": self._signature_combo.currentData() or self._signature_combo.currentText(),
                "signed_by": self._signer_edit.text().strip(),
                "note": self._note_edit.text().strip(),
            },
        )

    def _on_archive_report(self) -> None:
        record = self._selected_report()
        if record is None:
            self._report_action_warning("请先选择一份验收报告")
            return
        self._start_lifecycle_action(
            "archive",
            archive_field_acceptance_report,
            args=(record.report_id,),
            kwargs={"project_root": self._project_root},
        )

    def _lifecycle_button(self, action: str):
        return {
            "generate": self._generate_btn,
            "update": self._save_btn,
            "archive": self._archive_btn,
        }.get(action)

    @staticmethod
    def _thread_running(thread) -> bool:
        if thread is None:
            return False
        try:
            return bool(thread.isRunning())
        except RuntimeError:
            return False

    def _set_mutation_controls(self, *, active_button=None, cancelling: bool = False) -> None:
        busy = active_button is not None
        for button in (self._generate_btn, self._save_btn, self._archive_btn, self._bundle_btn):
            button.setEnabled(not busy)
        for control in (
            self._refresh_btn,
            self._keyword_edit,
            self._signature_filter_combo,
            self._archive_filter_combo,
            self._table,
            self._signature_combo,
            self._signer_edit,
            self._note_edit,
            self._pdf_btn,
            self._open_archive_btn,
        ):
            control.setEnabled(not busy)
        if active_button is not None:
            active_button.setEnabled(not cancelling)

    def _start_lifecycle_action(self, action: str, operation, *, args=(), kwargs=None) -> None:
        thread = self._lifecycle_thread
        if self._thread_running(thread):
            if action == self._lifecycle_action:
                thread.cancel()
                button = self._lifecycle_button(action)
                self._set_mutation_controls(active_button=button, cancelling=True)
                self._set_status(f"正在取消{_LIFECYCLE_ACTIONS[action][0]}...")
            else:
                self._report_action_warning("另一项验收报告任务正在执行，请等待其完成")
            return
        if self._thread_running(self._bundle_thread):
            self._report_action_warning("验收报告批量导出正在执行，请等待其完成")
            return
        thread = AcceptanceReportLifecycleThread(
            operation,
            args=args,
            kwargs=kwargs,
            parent=self,
        )
        thread.progress_changed.connect(self._on_lifecycle_progress)
        thread.completed.connect(self._on_lifecycle_completed)
        thread.failed.connect(self._on_lifecycle_failed)
        thread.cancelled.connect(self._on_lifecycle_cancelled)
        thread.finished.connect(self._on_lifecycle_finished)
        self._lifecycle_thread = thread
        self._lifecycle_action = action
        button = self._lifecycle_button(action)
        button.setText(_LIFECYCLE_ACTIONS[action][2])
        self._set_mutation_controls(active_button=button)
        self._bundle_progress.setValue(0)
        self._set_status(f"正在{_LIFECYCLE_ACTIONS[action][0]}...")
        thread.start()

    def _on_lifecycle_progress(self, percent: int, message: str) -> None:
        self._bundle_progress.setValue(percent)
        self._set_status(message)

    def _on_lifecycle_completed(self, record) -> None:
        action = self._lifecycle_action
        self._bundle_progress.setValue(100)
        self._refresh_reports(select_report_id=record.report_id)
        messages = {
            "generate": "新的验收报告已生成",
            "update": "验收报告签字信息已保存",
            "archive": "验收报告已归档",
        }
        message = messages.get(action, "验收报告任务已完成")
        self._set_status(message)
        ToastNotification.show_message(message, level="OK")

    def _on_lifecycle_failed(self, exc: Exception) -> None:
        action_label = _LIFECYCLE_ACTIONS.get(self._lifecycle_action, ("执行验收报告任务", "", ""))[0]
        self._report_action_error(action_label, exc)

    def _on_lifecycle_cancelled(self) -> None:
        action_label = _LIFECYCLE_ACTIONS.get(self._lifecycle_action, ("验收报告任务", "", ""))[0]
        message = f"{action_label}已取消"
        self._set_status(message, "StatusWarningLabel")
        ToastNotification.show_message(message, level="WARN")

    def _on_lifecycle_finished(self) -> None:
        thread = self._lifecycle_thread
        action = self._lifecycle_action
        self._lifecycle_thread = None
        self._lifecycle_action = ""
        if action in _LIFECYCLE_ACTIONS:
            self._lifecycle_button(action).setText(_LIFECYCLE_ACTIONS[action][1])
        self._set_mutation_controls()
        if thread is not None:
            thread.deleteLater()

    def _on_open_pdf_dir(self) -> None:
        record = self._selected_report()
        if record is None:
            self._report_action_warning("请先选择一份验收报告")
            return
        pdf_path = Path(record.pdf_path) if record.pdf_path else None
        if not pdf_path or not pdf_path.exists():
            message = "当前报告尚未生成 PDF"
            self._set_status(message, "StatusErrorLabel")
            ToastNotification.show_message(message, level="ERROR")
            return
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(pdf_path.parent))):
            self._set_status(f"已打开 PDF 目录：{pdf_path.parent}")
        else:
            message = "打开 PDF 目录失败，请检查系统权限"
            self._set_status(message, "StatusErrorLabel")
            ToastNotification.show_message(message, level="ERROR")

    def _on_open_archive_dir(self) -> None:
        record = self._selected_report()
        if record is None:
            self._report_action_warning("请先选择一份验收报告")
            return
        archive_dir = Path(record.archive_dir) if record.archive_dir else None
        if not archive_dir or not archive_dir.exists():
            message = "当前报告尚未归档"
            self._set_status(message, "StatusErrorLabel")
            ToastNotification.show_message(message, level="ERROR")
            return
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(archive_dir))):
            self._set_status(f"已打开归档目录：{archive_dir}")
        else:
            message = "打开归档目录失败，请检查系统权限"
            self._set_status(message, "StatusErrorLabel")
            ToastNotification.show_message(message, level="ERROR")

    def _on_export_bundle(self) -> None:
        if self._thread_running(self._lifecycle_thread):
            self._report_action_warning("验收报告生命周期任务正在执行，请等待其完成")
            return
        thread = self._bundle_thread
        if thread is not None and thread.isRunning():
            thread.cancel()
            self._set_mutation_controls(active_button=self._bundle_btn, cancelling=True)
            self._set_status("正在取消验收报告批量导出...")
            return
        report_ids = self._checked_report_ids()
        if not report_ids:
            self._report_action_warning("请先勾选需要批量导出的报告")
            return
        thread = AcceptanceBundleExportThread(
            report_ids,
            project_root=self._project_root,
            exporter=export_field_acceptance_report_bundle,
            parent=self,
        )
        thread.progress_changed.connect(self._on_bundle_export_progress)
        thread.completed.connect(self._on_bundle_export_completed)
        thread.failed.connect(self._on_bundle_export_failed)
        thread.cancelled.connect(self._on_bundle_export_cancelled)
        thread.finished.connect(self._on_bundle_export_finished)
        self._bundle_thread = thread
        self._bundle_btn.setText("取消导出")
        self._set_mutation_controls(active_button=self._bundle_btn)
        self._bundle_progress.setValue(0)
        self._set_status("正在批量导出验收报告...")
        thread.start()

    def _on_bundle_export_progress(self, percent: int, message: str) -> None:
        self._bundle_progress.setValue(percent)
        self._set_status(message)

    def _on_bundle_export_completed(self, bundle) -> None:
        self._bundle_progress.setValue(100)
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(bundle.bundle_dir)))):
            self._set_status(f"验收报告批量导出目录：{bundle.bundle_dir}")
        else:
            self._set_status("打开验收报告批量导出目录失败，请检查系统权限", "StatusErrorLabel")
        ToastNotification.show_message(f"已批量导出 {bundle.report_count} 份验收报告", level="OK")

    def _on_bundle_export_failed(self, exc: Exception) -> None:
        self._report_action_error("批量导出验收报告", exc)

    def _on_bundle_export_cancelled(self) -> None:
        self._set_status("验收报告批量导出已取消", "StatusWarningLabel")
        ToastNotification.show_message("验收报告批量导出已取消", level="WARN")

    def _on_bundle_export_finished(self) -> None:
        thread = self._bundle_thread
        self._bundle_thread = None
        self._bundle_btn.setText("批量导出")
        self._set_mutation_controls()
        if thread is not None:
            thread.deleteLater()

    def shutdown_background_tasks(self) -> bool:
        entries = (
            ("_bundle_thread", self._bundle_thread),
            ("_lifecycle_thread", self._lifecycle_thread),
        )
        running = [(name, thread) for name, thread in entries if self._thread_running(thread)]
        for _name, thread in running:
            thread.cancel()
        deadline = time.monotonic() + self._bundle_shutdown_timeout_ms / 1000.0
        all_stopped = True
        for attr_name, thread in running:
            remaining_ms = max(
                0,
                min(
                    self._bundle_shutdown_timeout_ms,
                    math.ceil((deadline - time.monotonic()) * 1000),
                ),
            )
            if not thread.wait(remaining_ms):
                all_stopped = False
                continue
            setattr(self, attr_name, None)
            thread.deleteLater()
        return all_stopped

    def closeEvent(self, event) -> None:
        if not self.shutdown_background_tasks():
            self._set_status("验收报告后台任务仍在停止，请稍后再次关闭。", "StatusWarningLabel")
            event.ignore()
            return
        super().closeEvent(event)


__all__ = ["AcceptanceReportCenterPage"]
