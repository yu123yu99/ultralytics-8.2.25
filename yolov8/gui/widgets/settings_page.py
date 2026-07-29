#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SettingsPage：系统设置与定时备份界面。"""
from __future__ import annotations

import logging
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QBrush
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QMessageBox,
    QTableWidgetItem,
    QWidget,
)

from yolov8.config.config_utils import GUIConfigManager
from yolov8.core.train import build_training_params
from yolov8.utils.common.path import get_path_helper
from yolov8.gui.widgets.background_thread_lifecycle import shutdown_thread
from yolov8.gui.widgets.settings_page_helpers import (
    _BackupThread,
    _EcosystemRuntimeInstallThread,
    _LegacyRuntimeInstallThread,
    _RestoreThread,
)
from yolov8.gui.widgets.settings_page_sections import install_settings_page_sections
from yolov8.utils.yolo_ecosystem_runtime import EXTERNAL_YOLO_FAMILIES, discover_ecosystem_runtime
from yolov8.utils.ppyoloe_runtime import inspect_ppyoloe_runtime
from yolov8.utils.ppyoloe_runtime_models import PPYOLOERuntimeState, load_ppyoloe_prepare_settings
from yolov8.utils.yolo_family_adapter import build_yolo_support_matrix
from yolov8.utils.yolo_legacy_runtime import LEGACY_YOLO_FAMILIES, discover_legacy_runtime


logger = logging.getLogger(__name__)

class SettingsPage(QWidget):
    """包含基础设置与定时备份的系统设置页面。"""

    settings_saved = Signal()

    def _set_label_status(self, label, status: str) -> None:
        if label is None:
            return
        label.setObjectName("SettingsStatusLabel")
        label.setProperty("status", status)
        label.style().unpolish(label)
        label.style().polish(label)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._backup_thread: Optional[_BackupThread] = None
        self._ecosystem_install_thread: Optional[_EcosystemRuntimeInstallThread] = None
        self._legacy_install_thread: Optional[_LegacyRuntimeInstallThread] = None
        self._restore_thread: Optional[_RestoreThread] = None
        self._build_ui()
        self._load_values()

    def _load_values(self) -> None:
        config = self._config
        prediction = config.get_prediction_params()
        training = build_training_params(
            config,
            get_path_helper(),
            data_config="",
            device=config.get("training.device", "auto"),
        )
        self._model_path_edit.setText(config.get_model_path())
        self._set_combo(self._device_combo, str(prediction["device"]))
        self._imgsz_spin.setValue(int(prediction["imgsz"]))
        self._half_check.setChecked(bool(prediction["half"]))
        self._conf_box.setValue(float(prediction["conf"]))
        self._iou_box.setValue(float(prediction["iou"]))
        self._maxdet_spin.setValue(config.get_prediction_max_det(1000))
        self._epochs_spin.setValue(int(training["epochs"]))
        self._batch_spin.setValue(int(training["batch"]))
        self._train_imgsz_spin.setValue(int(training["imgsz"]))
        self._lr_box.setValue(float(training["lr0"]))
        self._set_combo(self._optimizer_combo, str(training["optimizer"]))
        self._set_combo(self._train_cache_combo, str(config.get("training.cache", "disk")))
        self._set_combo(self._device_train, config.get("training.device", "auto"))
        self._amp_check.setChecked(bool(training["amp"]))
        self._set_combo(self._log_level_combo, config.get("logging.level", "INFO"))
        self._log_file_edit.setText(config.get("logging.file_path", "logs/yolov8.log"))
        self._console_check.setChecked(config.get("logging.console_output", True))
        if hasattr(self, "_theme_combo"):
            self._set_combo(self._theme_combo, config.get("gui.theme", "dark"))
        for family, edit in getattr(self, "_legacy_runtime_edits", {}).items():
            edit.setText(str(config.get(f"legacy_runtime.{family}.root", "")))
        for family, edit in getattr(self, "_ecosystem_runtime_edits", {}).items():
            edit.setText(str(config.get(f"ecosystem_runtime.{family}.root", "")))
        if hasattr(self, "_ppyoloe_export_python_edit"):
            self._ppyoloe_export_python_edit.setText(
                str(config.get("ecosystem_runtime.ppyoloe.export_python", ""))
            )
        self._refresh_legacy_runtime_status()
        self._refresh_ecosystem_runtime_status()
        self._refresh_yolo_support_matrix()

    def _save_values(self) -> None:
        config = self._config
        config.set_model_path(self._model_path_edit.text().strip())
        config.set("prediction.device", self._device_combo.currentData() or self._device_combo.currentText())
        config.set("prediction.imgsz", self._imgsz_spin.value())
        config.set("prediction.half_precision", self._half_check.isChecked())
        config.set("prediction.conf", self._conf_box.value())
        config.set("prediction.iou", self._iou_box.value())
        config.set("prediction.max_det", self._maxdet_spin.value())
        config.set("training.epochs", self._epochs_spin.value())
        config.set("training.batch_size", self._batch_spin.value())
        config.set("training.batch", self._batch_spin.value())
        config.set("training.imgsz", self._train_imgsz_spin.value())
        config.set("training.learning_rate", self._lr_box.value())
        config.set("training.lr0", self._lr_box.value())
        config.set("training.optimizer", self._optimizer_combo.currentText())
        config.set("training.cache", self._train_cache_combo.currentData() or self._train_cache_combo.currentText())
        config.set("training.device", self._device_train.currentData() or self._device_train.currentText())
        config.set("training.amp", self._amp_check.isChecked())
        config.set("logging.level", self._log_level_combo.currentText())
        config.set("logging.file_path", self._log_file_edit.text().strip())
        config.set("logging.console_output", self._console_check.isChecked())
        if hasattr(self, "_theme_combo"):
            config.set("gui.theme", self._theme_combo.currentData() or self._theme_combo.currentText())
        for family, edit in getattr(self, "_legacy_runtime_edits", {}).items():
            config.set(f"legacy_runtime.{family}.root", edit.text().strip())
        for family, edit in getattr(self, "_ecosystem_runtime_edits", {}).items():
            config.set(f"ecosystem_runtime.{family}.root", edit.text().strip())
        if hasattr(self, "_ppyoloe_export_python_edit"):
            config.set(
                "ecosystem_runtime.ppyoloe.export_python",
                self._ppyoloe_export_python_edit.text().strip(),
            )
        config.save()
        self._refresh_yolo_support_matrix()
        self.settings_saved.emit()

    @staticmethod
    def _set_combo(combo: QComboBox, value: str) -> None:
        idx = combo.findData(str(value))
        if idx < 0:
            idx = combo.findText(str(value))
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _load_backup_cfg(self) -> None:
        try:
            config = self._config
            self._bak_dir.setText(str(config.get("backup.dir", "data/backups")))
            self._bak_time.setText(str(config.get("backup.time_hhmm", "02:00")))
            self._bak_max.setValue(int(config.get("backup.max_count", 7)))
        except Exception as exc:
            logger.warning("Failed to load backup settings: %s", exc)

    def _browse_legacy_runtime_dir(self, family: str) -> None:
        current = ""
        edit = getattr(self, "_legacy_runtime_edits", {}).get(family)
        if edit is not None:
            current = edit.text().strip()
        path = QFileDialog.getExistingDirectory(
            self,
            f"选择 {family.upper()} 源码目录",
            current or ".",
        )
        if path and edit is not None:
            edit.setText(path)
            self._refresh_legacy_runtime_status()

    def _browse_ecosystem_runtime_dir(self, family: str) -> None:
        current = ""
        edit = getattr(self, "_ecosystem_runtime_edits", {}).get(family)
        if edit is not None:
            current = edit.text().strip()
        path = QFileDialog.getExistingDirectory(
            self,
            f"选择 {family.upper()} 外部生态目录",
            current or ".",
        )
        if path and edit is not None:
            edit.setText(path)
            self._refresh_ecosystem_runtime_status()

    def _browse_ppyoloe_export_python(self) -> None:
        edit = getattr(self, "_ppyoloe_export_python_edit", None)
        current = edit.text().strip() if edit is not None else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 PP-YOLOE 导出 Python",
            current or ".",
            "Python (*.exe);;All Files (*)",
        )
        if path and edit is not None:
            edit.setText(path)
            self._refresh_ecosystem_runtime_status()

    def _refresh_legacy_runtime_status(self) -> None:
        labels = getattr(self, "_legacy_runtime_status_labels", {})
        edits = getattr(self, "_legacy_runtime_edits", {})
        for family in LEGACY_YOLO_FAMILIES:
            info = discover_legacy_runtime(family, config=self._config)
            if family in edits and info.root_dir and not edits[family].text().strip():
                edits[family].setText(info.root_dir)
            label = labels.get(family)
            if label is None:
                continue
            if info.available:
                status = f"已就绪：{info.root_dir}"
                if info.discovery_notes:
                    status += f"（{'；'.join(info.discovery_notes)}）"
                label.setText(status)
                self._set_label_status(label, "ok")
            else:
                label.setText(info.describe())
                self._set_label_status(label, "warn")

    def _refresh_ecosystem_runtime_status(self) -> None:
        labels = getattr(self, "_ecosystem_runtime_status_labels", {})
        edits = getattr(self, "_ecosystem_runtime_edits", {})
        for family in EXTERNAL_YOLO_FAMILIES:
            if family == "ppyoloe":
                label = labels.get(family)
                try:
                    status = inspect_ppyoloe_runtime(
                        config=self._config,
                        run_probe=False,
                    )
                except Exception as exc:
                    if label is not None:
                        label.setText(f"PP-YOLOE 状态探测失败：{exc}")
                        self._set_label_status(label, "danger")
                    continue
                if family in edits and status.root_dir and not edits[family].text().strip():
                    edits[family].setText(status.root_dir)
                if label is not None:
                    label.setText(status.message)
                    if status.state in {PPYOLOERuntimeState.READY, PPYOLOERuntimeState.REGISTERED}:
                        label_state = "ok"
                    elif status.state is PPYOLOERuntimeState.IMPORT_FAILED:
                        label_state = "danger"
                    else:
                        label_state = "warn"
                    self._set_label_status(label, label_state)
                continue
            info = discover_ecosystem_runtime(family, config=self._config)
            if family in edits and info.root_dir and not edits[family].text().strip():
                edits[family].setText(info.root_dir)
            label = labels.get(family)
            if label is None:
                continue
            if info.available:
                status = f"已登记：{info.root_dir}"
                if family == "ppyoloe" and getattr(info, "export_python", ""):
                    status += f" | 导出 Python：{info.export_python}"
                if info.discovery_notes:
                    status += f"（{'；'.join(info.discovery_notes)}）"
                label.setText(status)
                self._set_label_status(label, "ok")
            else:
                label.setText(info.describe())
                self._set_label_status(label, "warn")

    def _refresh_yolo_support_matrix(self) -> None:
        table = getattr(self, "_yolo_support_table", None)
        summary = getattr(self, "_yolo_support_summary", None)
        if table is None:
            return

        profiles = build_yolo_support_matrix(config=self._config)
        capability_names = [
            "train",
            "validate",
            "predict",
            "track",
            "export",
            "report",
            "leaderboard",
            "ab_test",
            "release",
        ]
        table.setRowCount(len(profiles))
        for row, profile in enumerate(profiles):
            values = [
                profile.version,
                profile.task_label,
            ]
            values.extend("支持" if profile.capability_enabled(name) else "灰置" for name in capability_names)
            primary_reason = ""
            for name in capability_names:
                if not profile.capability_enabled(name):
                    primary_reason = profile.capability_reason(name)
                    if primary_reason:
                        break
            if not primary_reason and profile.notes:
                primary_reason = profile.notes[0]
            values.append(primary_reason)
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if 2 <= col <= 10:
                    enabled = value == "支持"
                    color_green = self._config.get("gui.theme_colors.status_ok", "#3FB950")
                    color_yellow = self._config.get("gui.theme_colors.status_warn", "#D29922")
                    item.setForeground(QBrush(QColor(color_green if enabled else color_yellow)))
                table.setItem(row, col, item)
        if summary is not None:
            enabled_count = sum(
                1
                for profile in profiles
                for name in capability_names
                if profile.capability_enabled(name)
            )
            total_count = len(profiles) * len(capability_names)
            summary.setText(f"当前已纳入 {len(profiles)} 个家族/任务条目，已开放能力 {enabled_count}/{total_count}")
            self._set_label_status(summary, "muted")

    def _start_legacy_runtime_install(self, family: str = "") -> None:
        if self._legacy_install_thread and self._legacy_install_thread.isRunning():
            return
        self._legacy_install_thread = _LegacyRuntimeInstallThread(family, self)
        self._legacy_install_thread.progress.connect(self._on_legacy_runtime_install_progress)
        self._legacy_install_thread.done.connect(self._on_legacy_runtime_install_done)
        if hasattr(self, "_legacy_install_status"):
            target = "全部旧版 runtime" if not family else family.upper()
            self._legacy_install_status.setText(f"正在安装 {target} ...")
            self._set_label_status(self._legacy_install_status, "warn")
        self._legacy_install_thread.start()

    def _start_ecosystem_runtime_install(self, family: str = "") -> None:
        if self._ecosystem_install_thread and self._ecosystem_install_thread.isRunning():
            return
        self._ecosystem_install_thread = _EcosystemRuntimeInstallThread(family, self)
        self._ecosystem_install_thread.progress.connect(self._on_ecosystem_runtime_install_progress)
        self._ecosystem_install_thread.done.connect(self._on_ecosystem_runtime_install_done)
        self._set_ecosystem_runtime_install_state(True, family)
        if hasattr(self, "_ecosystem_install_status"):
            target = "全部外部生态 runtime" if not family else family.upper()
            self._ecosystem_install_status.setText(f"正在安装 {target} ...")
            self._set_label_status(self._ecosystem_install_status, "warn")
        self._ecosystem_install_thread.start()

    def _set_ecosystem_runtime_install_state(self, running: bool, family: str = "") -> None:
        for button in getattr(self, "_ecosystem_install_buttons", {}).values():
            button.setEnabled(not running)
        if hasattr(self, "_ecosystem_install_all_btn"):
            self._ecosystem_install_all_btn.setEnabled(not running)
        if hasattr(self, "_ppyoloe_cancel_btn"):
            self._ppyoloe_cancel_btn.setEnabled(running and family in {"", "ppyoloe"})

    def _cancel_ppyoloe_runtime_prepare(self) -> None:
        thread = self._ecosystem_install_thread
        if thread is None or not thread.isRunning():
            return
        thread.request_stop()
        if hasattr(self, "_ecosystem_install_status"):
            self._ecosystem_install_status.setText("正在取消 PP-YOLOE 准备并清理本次临时改动...")
            self._set_label_status(self._ecosystem_install_status, "warn")

    def _on_legacy_runtime_install_progress(self, message: str) -> None:
        if hasattr(self, "_legacy_install_status"):
            self._legacy_install_status.setText(message)
            self._set_label_status(self._legacy_install_status, "warn")

    def _on_ecosystem_runtime_install_progress(self, message: str) -> None:
        if hasattr(self, "_ecosystem_install_status"):
            self._ecosystem_install_status.setText(message)
            self._set_label_status(self._ecosystem_install_status, "warn")

    def _on_legacy_runtime_install_done(self, payload) -> None:
        if isinstance(payload, Exception):
            if hasattr(self, "_legacy_install_status"):
                self._legacy_install_status.setText(f"旧版 runtime 安装失败：{payload}")
                self._set_label_status(self._legacy_install_status, "danger")
            return
        results = payload if isinstance(payload, list) else [payload]
        for result in results:
            edit = getattr(self, "_legacy_runtime_edits", {}).get(result.family)
            if edit is not None and result.root_dir:
                edit.setText(result.root_dir)
        self._refresh_legacy_runtime_status()
        ok_count = sum(1 for item in results if getattr(item, "success", False))
        total = len(results)
        if hasattr(self, "_legacy_install_status"):
            self._legacy_install_status.setText(f"旧版 runtime 安装完成：{ok_count}/{total} 成功")
            self._set_label_status(
                self._legacy_install_status,
                "ok" if ok_count == total else "warn"
            )

    def _on_ecosystem_runtime_install_done(self, payload) -> None:
        self._set_ecosystem_runtime_install_state(False)
        if isinstance(payload, Exception):
            if hasattr(self, "_ecosystem_install_status"):
                self._ecosystem_install_status.setText(f"外部生态 runtime 安装失败：{payload}")
                self._set_label_status(self._ecosystem_install_status, "danger")
            return
        results = payload if isinstance(payload, list) else [payload]
        for result in results:
            edit = getattr(self, "_ecosystem_runtime_edits", {}).get(result.family)
            if edit is not None and result.root_dir:
                edit.setText(result.root_dir)
        self._refresh_ecosystem_runtime_status()
        ok_count = sum(1 for item in results if getattr(item, "success", False))
        total = len(results)
        if hasattr(self, "_ecosystem_install_status"):
            cancelled = any(bool(getattr(item, "cancelled", False)) for item in results)
            if not results:
                message = "外部生态 runtime 准备已停止，未执行任何安装项。"
            elif cancelled:
                message = "PP-YOLOE 准备已取消，本次受控文件改动已回滚。"
            else:
                message = f"外部生态 runtime 准备完成：{ok_count}/{total} 成功"
            self._ecosystem_install_status.setText(message)
            self._set_label_status(
                self._ecosystem_install_status,
                "ok" if total > 0 and ok_count == total and not cancelled else "warn"
            )

    def shutdown_background_tasks(self, timeout_ms: int | None = None) -> bool:
        if timeout_ms is None:
            timeout_ms = load_ppyoloe_prepare_settings(self._config).gui_shutdown_timeout_ms
        stopped = shutdown_thread(self._ecosystem_install_thread, timeout_ms)
        if stopped:
            self._ecosystem_install_thread = None
        return stopped

    def closeEvent(self, event) -> None:
        if not self.shutdown_background_tasks():
            event.ignore()
            return
        super().closeEvent(event)

    def _on_backup_save_cfg(self) -> None:
        try:
            config = self._config
            config.set("backup.dir", self._bak_dir.text().strip() or "data/backups")
            config.set("backup.time_hhmm", self._bak_time.text().strip() or "02:00")
            config.set("backup.max_count", self._bak_max.value())
            config.save()
            self._bak_status.setText("备份策略已保存。")
            self._set_label_status(self._bak_status, "ok")
        except Exception as exc:
            self._bak_status.setText(f"保存备份策略失败: {exc}")
            self._set_label_status(self._bak_status, "danger")

    def _on_backup_now(self) -> None:
        self._bak_now_btn.setEnabled(False)
        self._bak_status.setText("正在执行备份...")
        self._set_label_status(self._bak_status, "warn")
        self._backup_thread = _BackupThread(self)
        self._backup_thread.done.connect(self._on_backup_done)
        self._backup_thread.start()

    def _on_backup_done(self, path: str) -> None:
        self._bak_now_btn.setEnabled(True)
        if path:
            self._bak_status.setText(f"备份完成: {path}")
            self._set_label_status(self._bak_status, "ok")
            self._refresh_backup_list()
        else:
            self._bak_status.setText("备份失败，请查看日志获取详情。")
            self._set_label_status(self._bak_status, "danger")

    def _on_restore(self) -> None:
        rows = self._bak_table.selectedItems()
        if not rows:
            QMessageBox.warning(
                self,
                "选择备份",
                "请先从表格中选择一个备份文件。",
            )
            return

        row_idx = self._bak_table.currentRow()
        zip_path = self._bak_table.item(row_idx, 0).data(Qt.ItemDataRole.UserRole)
        ret = QMessageBox.question(
            self,
            "确认恢复",
            "所选备份将覆盖当前设置。\n\n"
            f"{zip_path}\n\n"
            "恢复后请重启应用，以完整应用变更。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ret != QMessageBox.StandardButton.Yes:
            return

        self._bak_restore_btn.setEnabled(False)
        self._bak_status.setText("正在恢复备份...")
        self._set_label_status(self._bak_status, "warn")
        self._restore_thread = _RestoreThread(zip_path, self)
        self._restore_thread.done.connect(self._on_restore_done)
        self._restore_thread.start()

    def _on_restore_done(self, ok: bool) -> None:
        self._bak_restore_btn.setEnabled(True)
        if ok:
            self._bak_status.setText("恢复完成，请重启应用。")
            self._set_label_status(self._bak_status, "ok")
            QMessageBox.information(
                self,
                "恢复完成",
                "备份已恢复，请重启应用以完整应用恢复后的设置。",
            )
        else:
            self._bak_status.setText("恢复失败，请查看日志获取详情。")
            self._set_label_status(self._bak_status, "danger")

    def _refresh_backup_list(self) -> None:
        try:
            from yolov8.core.backup_scheduler import BackupScheduler

            items = BackupScheduler.instance().list_backups()
            self._bak_table.setRowCount(len(items))
            for idx, item in enumerate(items):
                name_cell = QTableWidgetItem(item["name"])
                name_cell.setData(Qt.ItemDataRole.UserRole, item["path"])
                self._bak_table.setItem(idx, 0, name_cell)
                self._bak_table.setItem(idx, 1, QTableWidgetItem(str(item["size_mb"])))
                self._bak_table.setItem(idx, 2, QTableWidgetItem(item["created_at"]))
            self._bak_status.setText(
                f"找到 {len(items)} 个备份 | 存储目录: {self._bak_dir.text() or 'data/backups'}"
            )
            self._set_label_status(self._bak_status, "muted")
        except Exception as exc:
            self._bak_status.setText(f"刷新备份列表失败: {exc}")
            self._set_label_status(self._bak_status, "danger")


install_settings_page_sections(SettingsPage)


__all__ = ["SettingsPage"]
