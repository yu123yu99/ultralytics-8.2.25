"""Managed backup inspection and recovery dialog for Runtime Guard delivery data."""

from __future__ import annotations

from typing import Any, Mapping

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStyle,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.operation_status import (
    STATUS_ERROR,
    STATUS_SUCCESS,
    STATUS_WARNING,
    set_status_label,
)
from yolov8.gui.widgets.runtime_guard_delivery_recovery_worker import (
    RuntimeGuardDeliveryBackupListThread,
    RuntimeGuardDeliveryBackupPreviewThread,
    RuntimeGuardDeliveryRestoreThread,
)


class RuntimeGuardDeliveryRecoveryDialog(QDialog):
    """Inspect validated backups, preview impact, and restore with confirmation."""

    restore_completed = Signal(dict)

    def __init__(self, parent=None, *, project_root=None, config: Any = None) -> None:
        super().__init__(parent)
        self.setObjectName("RuntimeGuardDeliveryRecoveryDialog")
        self.setWindowTitle("投递库备份与恢复")
        self._project_root = project_root
        self._config = config
        self._backups: list[dict[str, Any]] = []
        self._audits: list[dict[str, Any]] = []
        self._preview: dict[str, Any] = {}
        self._list_thread: RuntimeGuardDeliveryBackupListThread | None = None
        self._preview_thread: RuntimeGuardDeliveryBackupPreviewThread | None = None
        self._restore_thread: RuntimeGuardDeliveryRestoreThread | None = None
        self._refresh_after_restore = False
        self._post_refresh_status = ""
        self._post_refresh_status_object = STATUS_SUCCESS
        self._build_ui()
        self.resize(
            get_gui_int_default("runtime_guard.delivery_recovery_dialog_width"),
            get_gui_int_default("runtime_guard.delivery_recovery_dialog_height"),
        )
        self._refresh_backups()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("投递库备份与恢复")
        title.setObjectName("RuntimeGuardRecoveryTitle")
        header.addWidget(title)
        header.addStretch(1)
        self._backup_count_label = QLabel("0 个备份")
        self._backup_count_label.setObjectName("RuntimeGuardRecoveryCount")
        header.addWidget(self._backup_count_label)
        self._refresh_button = QPushButton("刷新备份")
        self._refresh_button.setObjectName("BtnSecondary")
        self._refresh_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload)
        )
        self._refresh_button.clicked.connect(self._refresh_backups)
        header.addWidget(self._refresh_button)
        root.addLayout(header)

        self._backup_table = QTableWidget(0, 7)
        self._backup_table.setObjectName("RuntimeGuardRecoveryTable")
        self._backup_table.setHorizontalHeaderLabels(
            ["创建时间", "类型", "投递记录", "大小", "Schema", "完整性", "校验和"]
        )
        self._backup_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._backup_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self._backup_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._backup_table.setAlternatingRowColors(True)
        self._backup_table.verticalHeader().setVisible(False)
        self._backup_table.verticalHeader().setDefaultSectionSize(28)
        self._backup_table.setMinimumHeight(
            get_gui_int_default("runtime_guard.delivery_recovery_table_min_height")
        )
        table_header = self._backup_table.horizontalHeader()
        table_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in range(1, 7):
            table_header.setSectionResizeMode(
                column,
                QHeaderView.ResizeMode.ResizeToContents,
            )
        self._backup_table.itemSelectionChanged.connect(self._on_selection_changed)
        self._audit_table = QTableWidget(0, 7)
        self._audit_table.setObjectName("RuntimeGuardRecoveryAuditTable")
        self._audit_table.setHorizontalHeaderLabels(
            ["完成时间", "操作人", "结果", "记录变化", "备份", "耗时", "错误"]
        )
        self._audit_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._audit_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self._audit_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._audit_table.setAlternatingRowColors(True)
        self._audit_table.verticalHeader().setVisible(False)
        self._audit_table.verticalHeader().setDefaultSectionSize(28)
        self._audit_table.setMinimumHeight(
            get_gui_int_default("runtime_guard.delivery_recovery_table_min_height")
        )
        audit_header = self._audit_table.horizontalHeader()
        audit_header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        audit_header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        audit_header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        audit_header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        audit_header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        audit_header.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        audit_header.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)

        self._content_tabs = QTabWidget()
        self._content_tabs.setObjectName("RuntimeGuardRecoveryTabs")
        self._content_tabs.addTab(self._backup_table, "备份")
        self._content_tabs.addTab(self._audit_table, "恢复历史")
        self._content_tabs.currentChanged.connect(self._on_content_tab_changed)
        root.addWidget(self._content_tabs, 1)

        self._impact_panel = QWidget()
        impact_root = QVBoxLayout(self._impact_panel)
        impact_root.setContentsMargins(0, 0, 0, 0)
        impact_root.setSpacing(6)
        preview_title = QLabel("恢复影响")
        preview_title.setObjectName("RuntimeGuardRecoverySectionTitle")
        impact_root.addWidget(preview_title)

        impact_grid = QGridLayout()
        impact_grid.setHorizontalSpacing(14)
        impact_grid.setVerticalSpacing(4)
        impact_definitions = (
            ("当前记录", "current_count"),
            ("备份记录", "backup_count"),
            ("保留", "retained_count"),
            ("恢复新增", "restored_count"),
            ("恢复移除", "removed_count"),
        )
        self._impact_values: dict[str, QLabel] = {}
        for column, (label_text, key) in enumerate(impact_definitions):
            label = QLabel(label_text)
            label.setObjectName("MutedText")
            value = QLabel("--")
            value.setObjectName("RuntimeGuardRecoveryMetric")
            value.setAlignment(Qt.AlignmentFlag.AlignLeft)
            self._impact_values[key] = value
            impact_grid.addWidget(label, 0, column)
            impact_grid.addWidget(value, 1, column)
            impact_grid.setColumnStretch(column, 1)
        impact_root.addLayout(impact_grid)

        self._selection_detail = QLabel("尚未选择备份")
        self._selection_detail.setObjectName("MutedText")
        self._selection_detail.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._selection_detail.setWordWrap(True)
        self._selection_detail.setMinimumWidth(0)
        self._selection_detail.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        impact_root.addWidget(self._selection_detail)

        self._warning_label = QLabel("")
        self._warning_label.setObjectName("StatusWarningLabel")
        self._warning_label.setWordWrap(True)
        self._warning_label.setMinimumWidth(0)
        self._warning_label.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        self._warning_label.hide()
        impact_root.addWidget(self._warning_label)
        root.addWidget(self._impact_panel)

        self._status_label = QLabel("正在读取备份...")
        self._status_label.setObjectName("MutedText")
        root.addWidget(self._status_label)

        actions = QHBoxLayout()
        self._close_button = QPushButton("关闭")
        self._close_button.setObjectName("BtnSecondary")
        self._close_button.clicked.connect(self.reject)
        actions.addWidget(self._close_button)
        actions.addStretch(1)
        self._preview_button = QPushButton("验证并预览")
        self._preview_button.setObjectName("BtnSecondary")
        self._preview_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogDetailedView)
        )
        self._preview_button.setEnabled(False)
        self._preview_button.clicked.connect(self._preview_selected_backup)
        actions.addWidget(self._preview_button)
        self._restore_button = QPushButton("恢复所选备份")
        self._restore_button.setObjectName("BtnDanger")
        self._restore_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DialogApplyButton)
        )
        self._restore_button.setEnabled(False)
        self._restore_button.clicked.connect(self._restore_selected_backup)
        actions.addWidget(self._restore_button)
        root.addLayout(actions)

    @staticmethod
    def _format_bytes(value: object) -> str:
        try:
            size = max(float(value or 0), 0.0)
        except (TypeError, ValueError, OverflowError):
            size = 0.0
        if size >= 1024.0 * 1024.0:
            return f"{size / (1024.0 * 1024.0):.1f} MB"
        if size >= 1024.0:
            return f"{size / 1024.0:.1f} KB"
        return f"{size:.0f} B"

    @staticmethod
    def _backup_kind_text(value: object) -> str:
        return {
            "scheduled": "常规备份",
            "safety": "恢复前安全备份",
        }.get(str(value or ""), str(value or "常规备份"))

    @staticmethod
    def _checksum_text(value: object) -> str:
        return {
            "verified": "已验证",
            "missing": "缺失",
            "mismatch": "不匹配",
            "unreadable": "不可读",
        }.get(str(value or ""), "未知")

    def _set_status(self, message: str, object_name: str = "MutedText") -> None:
        set_status_label(self._status_label, message, object_name)

    def _refresh_backups(self) -> None:
        if self._worker_running():
            return
        self._set_busy(True)
        if not self._post_refresh_status:
            self._set_status("正在校验受管备份...", STATUS_WARNING)
        thread = RuntimeGuardDeliveryBackupListThread(
            self._config,
            project_root=self._project_root,
            parent=self,
        )
        self._list_thread = thread
        thread.result_ready.connect(self._on_backup_list_ready)
        thread.finished.connect(lambda: self._release_thread("_list_thread", thread))
        thread.start()

    def _on_backup_list_ready(self, result: Mapping[str, Any]) -> None:
        self._set_busy(False)
        if str(result.get("status", "error")) != "ok":
            self._backups = []
            self._audits = []
            self._populate_backups()
            self._populate_audits()
            self._set_status(
                f"备份读取失败：{result.get('error', '')}",
                STATUS_ERROR,
            )
            return
        self._backups = [dict(item) for item in result.get("backups", [])]
        self._audits = [dict(item) for item in result.get("audits", [])]
        self._populate_backups()
        self._populate_audits()
        valid_count = sum(bool(item.get("restorable")) for item in self._backups)
        self._backup_count_label.setText(f"{len(self._backups)} 个备份")
        if not self._backups:
            if self._post_refresh_status:
                self._set_status(
                    self._post_refresh_status,
                    self._post_refresh_status_object,
                )
                self._post_refresh_status = ""
            else:
                self._set_status("暂无可用备份", STATUS_WARNING)
            return
        self._backup_table.selectRow(0)
        if self._post_refresh_status:
            self._set_status(
                self._post_refresh_status,
                self._post_refresh_status_object,
            )
            self._post_refresh_status = ""
        else:
            self._set_status(
                f"已校验 {len(self._backups)} 个备份，{valid_count} 个可恢复",
                STATUS_SUCCESS if valid_count else STATUS_WARNING,
            )

    def _populate_backups(self) -> None:
        self._backup_table.setRowCount(0)
        status_icons = {
            "valid": QStyle.StandardPixmap.SP_DialogApplyButton,
            "warning": QStyle.StandardPixmap.SP_MessageBoxWarning,
            "invalid": QStyle.StandardPixmap.SP_MessageBoxCritical,
        }
        for backup in self._backups:
            row = self._backup_table.rowCount()
            self._backup_table.insertRow(row)
            values = (
                backup.get("created_at", ""),
                self._backup_kind_text(backup.get("backup_kind")),
                str(int(backup.get("delivery_count", 0) or 0)),
                self._format_bytes(backup.get("size_bytes", 0)),
                f"{int(backup.get('schema_version', 0) or 0)}/"
                f"{int(backup.get('supported_schema_version', 0) or 0)}",
                "通过" if backup.get("integrity") == "ok" else "失败",
                self._checksum_text(backup.get("checksum_status")),
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setToolTip(
                    str(backup.get("error", "") or backup.get("backup_path", ""))
                )
                if column == 0:
                    item.setData(
                        Qt.ItemDataRole.UserRole, backup.get("backup_path", "")
                    )
                    icon_key = str(backup.get("validation_status", "invalid"))
                    item.setIcon(
                        self.style().standardIcon(
                            status_icons.get(
                                icon_key,
                                QStyle.StandardPixmap.SP_MessageBoxCritical,
                            )
                        )
                    )
                self._backup_table.setItem(row, column, item)

    def _populate_audits(self) -> None:
        self._audit_table.setRowCount(0)
        status_text = {
            "success": "成功",
            "blocked": "已阻止",
            "failed": "失败",
        }
        status_icons = {
            "success": QStyle.StandardPixmap.SP_DialogApplyButton,
            "blocked": QStyle.StandardPixmap.SP_MessageBoxWarning,
            "failed": QStyle.StandardPixmap.SP_MessageBoxCritical,
        }
        for audit in self._audits:
            row = self._audit_table.rowCount()
            self._audit_table.insertRow(row)
            status = str(audit.get("status", "failed") or "failed")
            before_count = int(audit.get("before_count", 0) or 0)
            after_count = int(audit.get("after_count", 0) or 0)
            values = (
                audit.get("completed_at", ""),
                audit.get("operator", ""),
                status_text.get(status, status),
                f"{before_count} → {after_count}",
                audit.get("backup_filename", ""),
                f"{float(audit.get('duration_ms', 0.0) or 0.0):.1f} ms",
                audit.get("error", ""),
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setToolTip(
                    str(
                        audit.get("error", "")
                        or audit.get("safety_backup_path", "")
                        or audit.get("backup_path", "")
                    )
                )
                if column == 2:
                    item.setIcon(
                        self.style().standardIcon(
                            status_icons.get(
                                status,
                                QStyle.StandardPixmap.SP_MessageBoxCritical,
                            )
                        )
                    )
                self._audit_table.setItem(row, column, item)

    def _selected_backup(self) -> dict[str, Any] | None:
        row = self._backup_table.currentRow()
        if row < 0 or row >= len(self._backups):
            return None
        return self._backups[row]

    def _on_selection_changed(self) -> None:
        backup = self._selected_backup()
        self._preview = {}
        self._restore_button.setEnabled(False)
        self._warning_label.hide()
        for label in self._impact_values.values():
            label.setText("--")
        if not backup:
            self._selection_detail.setText("尚未选择备份")
            self._preview_button.setEnabled(False)
            return
        self._selection_detail.setText(
            f"{backup.get('filename', '')} · "
            f"{self._format_bytes(backup.get('size_bytes', 0))} · "
            f"{self._checksum_text(backup.get('checksum_status'))}"
        )
        self._selection_detail.setToolTip(str(backup.get("backup_path", "")))
        self._preview_button.setEnabled(True)
        if not backup.get("restorable"):
            self._set_status(
                f"所选备份不可恢复：{backup.get('error', '')}",
                STATUS_ERROR,
            )

    def _preview_selected_backup(self) -> None:
        backup = self._selected_backup()
        if not backup or self._worker_running():
            return
        self._set_busy(True)
        self._set_status("正在计算恢复影响...", STATUS_WARNING)
        thread = RuntimeGuardDeliveryBackupPreviewThread(
            str(backup.get("backup_path", "")),
            self._config,
            project_root=self._project_root,
            parent=self,
        )
        self._preview_thread = thread
        thread.result_ready.connect(self._on_preview_ready)
        thread.finished.connect(lambda: self._release_thread("_preview_thread", thread))
        thread.start()

    def _on_preview_ready(self, result: Mapping[str, Any]) -> None:
        self._set_busy(False)
        self._preview = dict(result)
        impact = dict(result.get("impact", {}) or {})
        for key, label in self._impact_values.items():
            label.setText(str(int(impact.get(key, 0) or 0)))
        warnings = [str(item) for item in result.get("warnings", []) if str(item)]
        self._warning_label.setText("\n".join(warnings))
        self._warning_label.setVisible(bool(warnings))
        restorable = bool(result.get("restorable"))
        self._restore_button.setEnabled(restorable)
        if restorable:
            self._set_status("恢复影响已确认，可执行恢复", STATUS_SUCCESS)
        else:
            self._set_status(
                f"恢复预览未通过：{result.get('error', '')}",
                STATUS_ERROR,
            )

    def _confirm_restore(self, preview: Mapping[str, Any]) -> bool:
        backup = dict(preview.get("backup", {}) or {})
        impact = dict(preview.get("impact", {}) or {})
        current_count = impact.get("current_count", 0)
        backup_count = impact.get("backup_count", 0)
        message_box = QMessageBox(self)
        message_box.setIcon(QMessageBox.Icon.Warning)
        message_box.setWindowTitle("确认恢复投递库")
        message_box.setText("恢复将替换当前投递库")
        message_box.setInformativeText(
            f"备份时间：{backup.get('created_at', '-')}\n"
            f"记录：{current_count} → {backup_count}\n"
            f"恢复后移除 {impact.get('removed_count', 0)} 条，"
            f"新增 {impact.get('restored_count', 0)} 条"
        )
        restore_button = message_box.addButton(
            "恢复备份",
            QMessageBox.ButtonRole.AcceptRole,
        )
        restore_button.setObjectName("BtnDanger")
        message_box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        message_box.exec()
        return message_box.clickedButton() is restore_button

    def _restore_selected_backup(self) -> None:
        backup = self._selected_backup()
        preview_backup = dict(self._preview.get("backup", {}) or {})
        if (
            not backup
            or not self._preview.get("restorable")
            or preview_backup.get("backup_path") != backup.get("backup_path")
            or self._worker_running()
        ):
            return
        if not self._confirm_restore(self._preview):
            return
        self._set_busy(True, restoring=True)
        self._set_status("正在创建安全备份并恢复投递库...", STATUS_WARNING)
        thread = RuntimeGuardDeliveryRestoreThread(
            str(backup.get("backup_path", "")),
            str(self._preview.get("preview_token", "") or ""),
            self._config,
            project_root=self._project_root,
            parent=self,
        )
        self._restore_thread = thread
        thread.result_ready.connect(self._on_restore_ready)
        thread.finished.connect(lambda: self._on_restore_thread_finished(thread))
        thread.start()

    def _on_restore_ready(self, result: Mapping[str, Any]) -> None:
        self._set_busy(False)
        restored = str(result.get("status", "error")) in {"healthy", "recovered"}
        restored = restored and str(result.get("integrity", "")) == "ok"
        if not restored:
            stale = str(result.get("status", "")) == "stale"
            self._preview = {}
            self._restore_button.setEnabled(False)
            self._post_refresh_status = (
                f"恢复预览已过期：{result.get('error', '')}"
                if stale
                else f"投递库恢复失败：{result.get('error', '')}"
            )
            self._post_refresh_status_object = STATUS_WARNING if stale else STATUS_ERROR
            self._set_status(
                self._post_refresh_status,
                self._post_refresh_status_object,
            )
            self._refresh_after_restore = True
            return
        self._preview = {}
        self._restore_button.setEnabled(False)
        self._post_refresh_status = "投递库恢复完成，完整性检查通过"
        self._post_refresh_status_object = STATUS_SUCCESS
        self._set_status(self._post_refresh_status, STATUS_SUCCESS)
        payload = dict(result)
        self.restore_completed.emit(payload)
        self._refresh_after_restore = True

    def _on_restore_thread_finished(self, thread) -> None:
        self._release_thread("_restore_thread", thread)
        if self._refresh_after_restore:
            self._refresh_after_restore = False
            self._refresh_backups()

    def _set_busy(self, busy: bool, *, restoring: bool = False) -> None:
        backup_tab_active = self._content_tabs.currentIndex() == 0
        self._refresh_button.setEnabled(not busy)
        self._backup_table.setEnabled(not busy)
        self._preview_button.setEnabled(
            backup_tab_active and not busy and self._selected_backup() is not None
        )
        if busy or not self._preview.get("restorable"):
            self._restore_button.setEnabled(False)
        elif backup_tab_active:
            self._restore_button.setEnabled(True)
        self._close_button.setEnabled(not restoring)

    def _on_content_tab_changed(self, index: int) -> None:
        backup_tab_active = int(index) == 0
        self._impact_panel.setVisible(backup_tab_active)
        self._preview_button.setVisible(backup_tab_active)
        self._restore_button.setVisible(backup_tab_active)
        self._set_busy(self._worker_running())

    def _worker_running(self) -> bool:
        return any(
            thread is not None and thread.isRunning()
            for thread in (
                self._list_thread,
                self._preview_thread,
                self._restore_thread,
            )
        )

    def _release_thread(self, attribute: str, thread) -> None:
        if getattr(self, attribute) is thread:
            setattr(self, attribute, None)
        thread.deleteLater()

    def wait_for_workers(self) -> None:
        for thread in (
            self._list_thread,
            self._preview_thread,
            self._restore_thread,
        ):
            if thread is not None and thread.isRunning():
                thread.requestInterruption()
                thread.wait()

    def closeEvent(self, event) -> None:
        if self._restore_thread is not None and self._restore_thread.isRunning():
            self._set_status("投递库恢复进行中，完成后才能关闭", STATUS_WARNING)
            event.ignore()
            return
        for thread in (self._list_thread, self._preview_thread):
            if thread is not None and thread.isRunning():
                thread.requestInterruption()
                thread.wait()
        super().closeEvent(event)


__all__ = ["RuntimeGuardDeliveryRecoveryDialog"]
