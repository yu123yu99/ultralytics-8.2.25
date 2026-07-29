#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模型导出页面。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.utils.open_path import open_path
from yolov8.gui.widgets.background_thread_lifecycle import (
    delete_thread_later,
    request_thread_stop,
    shutdown_thread_attributes,
    thread_is_running,
)
from yolov8.gui.widgets.export_page_helpers import _ExportThread
from yolov8.gui.widgets.export_runtime import export_artifact_size_bytes
from yolov8.gui.widgets.export_page_sections import install_export_page_sections
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.operation_status import (
    STATUS_ERROR,
    STATUS_RUNNING,
    STATUS_SUCCESS,
    STATUS_WARNING,
    set_status_label,
)
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.yolo_support_panel import populate_yolo_support_panel
from yolov8.utils.openvino_availability import (
    build_openvino_unavailable_hint,
    is_openvino_available,
)
from yolov8.utils.yolo_legacy_runtime import (
    build_legacy_export_reason,
    discover_legacy_runtime,
    legacy_export_bridge_ready,
)
from yolov8.adapters.yolo_ecosystem_bridge import (
    build_ecosystem_export_reason,
    ecosystem_export_bridge_ready,
    preferred_ecosystem_export_format,
)
from yolov8.utils.yolo_ecosystem_runtime import discover_ecosystem_runtime
from yolov8.utils.yolo_family_adapter import (
    build_capability_hint,
    build_model_profile,
    is_legacy_yolo_family,
    is_external_yolo_family,
)

logger = logging.getLogger(__name__)


def _export_page_default_int(key: str) -> int:
    return get_gui_int_default(f"export_page.{key}")


def _export_page_preview(text: object, max_chars_key: str) -> str:
    value = str(text)
    max_chars = max(1, _export_page_default_int(max_chars_key))
    if len(value) <= max_chars:
        return value
    return f"{value[:max_chars]}..."


class ExportPage(QWidget):
    """用于模型导出与部署格式转换的页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._thread: Optional[_ExportThread] = None
        self._model_path = ""
        self._build_ui()
        if hasattr(self, "_fmt_combo"):
            self._fmt_combo.currentTextChanged.connect(lambda *_: self._refresh_model_capability_state())
        self._refresh_model_capability_state()

    def _show_export_toast(self, message: str, level: str, duration_name: str) -> None:
        ToastNotification.show_message(
            message,
            level=level,
            duration_ms=_export_page_default_int(f"toast_{duration_name}_duration_ms"),
        )

    def _set_result_status(self, message: str, object_name: str) -> None:
        if hasattr(self, "_result_status_lbl"):
            set_status_label(self._result_status_lbl, message, object_name)

    def _show_result_warning(self, message: str) -> None:
        self._set_result_status(message, STATUS_WARNING)
        self._show_export_toast(message, "WARN", "warning")

    def _show_result_error(self, action_label: str, exc: Exception) -> None:
        logger.exception("[ExportPage] %s failed", action_label)
        message = f"{action_label}失败：{exc}"
        self._set_result_status(message, STATUS_ERROR)
        self._show_export_toast(message, "ERROR", "error")

    def _format_support_state(
        self,
        profile,
        model_path: str,
        export_format: str,
    ) -> tuple[bool, str]:
        export_format = str(export_format or "onnx").strip().lower()
        can_export = profile.capability_enabled("export")
        hint = build_capability_hint(profile, "export")
        if is_legacy_yolo_family(profile.family):
            runtime = discover_legacy_runtime(profile.family, config=self._config)
            can_export = legacy_export_bridge_ready(
                profile.family,
                task_type=profile.task_type,
                runtime=runtime,
                model_path=model_path,
                export_format=export_format,
            )
            hint = (
                ""
                if can_export
                else build_legacy_export_reason(
                    runtime,
                    task_type=profile.task_type,
                    model_path=model_path,
                    export_format=export_format,
                )
            )
        elif is_external_yolo_family(profile.family):
            runtime = discover_ecosystem_runtime(profile.family, config=self._config)
            can_export = ecosystem_export_bridge_ready(
                profile.family,
                task_type=profile.task_type,
                runtime=runtime,
                model_path=model_path,
                export_format=export_format,
            )
            hint = (
                ""
                if can_export
                else build_ecosystem_export_reason(
                    runtime,
                    task_type=profile.task_type,
                    model_path=model_path,
                    export_format=export_format,
                )
            )
        if export_format == "openvino" and can_export and not is_openvino_available():
            return False, build_openvino_unavailable_hint()
        return can_export, hint

    def _preferred_export_format_for_model(self, profile, model_path: str) -> Optional[str]:
        if is_external_yolo_family(profile.family):
            runtime = discover_ecosystem_runtime(profile.family, config=self._config)
            return preferred_ecosystem_export_format(
                profile.family,
                task_type=profile.task_type,
                runtime=runtime,
                model_path=model_path,
            )
        if is_legacy_yolo_family(profile.family):
            runtime = discover_legacy_runtime(profile.family, config=self._config)
            for index in range(self._fmt_combo.count()):
                candidate = self._fmt_combo.itemText(index).strip().lower()
                if legacy_export_bridge_ready(
                    profile.family,
                    task_type=profile.task_type,
                    runtime=runtime,
                    model_path=model_path,
                    export_format=candidate,
                ):
                    return candidate
        return None

    def _sync_preferred_export_format(self, profile, model_path: str) -> None:
        if not hasattr(self, "_fmt_combo"):
            return
        current_format = self._fmt_combo.currentText().strip().lower()
        current_ready, _ = self._format_support_state(profile, model_path, current_format)
        if current_ready:
            return
        preferred_format = self._preferred_export_format_for_model(profile, model_path)
        if not preferred_format or preferred_format == current_format:
            return
        self._fmt_combo.blockSignals(True)
        self._fmt_combo.setCurrentText(preferred_format)
        self._fmt_combo.blockSignals(False)

    def _refresh_format_option_states(self, profile, model_path: str) -> None:
        if not hasattr(self, "_fmt_combo"):
            return
        model = self._fmt_combo.model()
        for index in range(self._fmt_combo.count()):
            item = model.item(index)
            if item is None:
                continue
            export_format = self._fmt_combo.itemText(index).strip().lower()
            can_export, hint = self._format_support_state(profile, model_path, export_format)
            item.setEnabled(can_export)
            item.setToolTip("" if can_export else hint)
            item.setData("" if can_export else hint, Qt.ItemDataRole.ToolTipRole)

    def _resolve_export_capability_state(
        self,
        model_path: str,
    ) -> tuple[object, bool, str]:
        profile = build_model_profile(model_path, config=self._config)
        self._refresh_support_panel(profile)
        self._sync_preferred_export_format(profile, model_path)
        self._refresh_format_option_states(profile, model_path)
        export_format = self._fmt_combo.currentText().strip().lower() if hasattr(self, "_fmt_combo") else "onnx"
        can_export, hint = self._format_support_state(profile, model_path, export_format)
        return profile, can_export, hint

    def _refresh_support_panel(self, profile=None) -> None:
        populate_yolo_support_panel(
            getattr(self, "_support_table", None),
            getattr(self, "_support_summary_lbl", None),
            config=self._config,
            current_profile=profile,
            summary_prefix="当前导出链已纳入",
        )

    def _refresh_model_capability_state(self) -> None:
        model_path = self._model_path or self._config.get_model_path()
        profile, can_export, hint = self._resolve_export_capability_state(model_path)
        if hasattr(self, "_btn_export"):
            self._btn_export.setEnabled(can_export)
            self._btn_export.setToolTip("" if can_export else hint)
        if hasattr(self, "_status_lbl") and not (self._thread and self._thread.isRunning()):
            self._status_lbl.setText(
                f"当前模型：{profile.version} / {profile.task_label} / {self._fmt_combo.currentText().upper()}"
                if can_export
                else hint
            )

    def _on_choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型权重文件",
            "",
            "权重文件 (*.pt *.pth *.weights *.pdparams)",
        )
        if path:
            self._model_path = path
            self._model_lbl.setText(Path(path).name)
            self._refresh_model_capability_state()

    def _resolve_default_model_path(self) -> Optional[str]:
        try:
            from yolov8.utils.common.path import get_path_helper

            model_path = get_path_helper()._resolve_path(
                self._config.get_model_path(),
                create=False,
            )
            self._model_lbl.setText(Path(model_path).name)
            return str(model_path)
        except Exception:
            self._show_export_toast(
                "请先选择模型权重文件。",
                "WARN",
                "warning",
            )
            return None

    def _on_export(self) -> None:
        if self._thread and self._thread.isRunning():
            request_thread_stop(self._thread)
            self._btn_export.setEnabled(False)
            self._btn_export.setText("正在取消...")
            self._status_lbl.setText("正在终止导出进程并清理临时产物...")
            return

        model_path = self._model_path or self._resolve_default_model_path()
        if not model_path:
            return
        _profile, can_export, hint = self._resolve_export_capability_state(model_path)
        if not can_export:
            self._show_export_toast(hint, "WARN", "warning")
            self._refresh_model_capability_state()
            return

        fmt = self._fmt_combo.currentText()
        imgsz = int(self._imgsz_combo.currentText())
        half = self._half_cb.isChecked()

        self._progress.setValue(0)
        self._result_path_lbl.setText("—")
        self._result_size_lbl.setText("文件大小: —")
        set_status_label(
            self._result_status_lbl,
            f"Running: exporting {fmt.upper()}...",
            STATUS_RUNNING,
        )
        self._btn_open.setEnabled(False)
        self._btn_export.setEnabled(False)
        self._btn_export.setText("导出中...")

        self._thread = _ExportThread(
            model_path=model_path,
            fmt=fmt,
            imgsz=imgsz,
            half=half,
            parent=self,
        )
        self._thread.progress_changed.connect(self._on_progress)
        self._thread.result_ready.connect(self._on_result)
        self._thread.cancelled.connect(self._on_cancelled)
        self._thread.error_occurred.connect(self._on_error)
        self._thread.finished.connect(self._on_finished)
        self._thread.start()
        self._btn_export.setEnabled(True)
        self._btn_export.setText("取消导出")
        self._show_export_toast(f"已开始导出 {fmt.upper()}。", "INFO", "start")

    def _on_progress(self, pct: int, msg: str) -> None:
        self._progress.setValue(pct)
        self._status_lbl.setText(msg)

    def _on_result(self, path: str) -> None:
        self._set_exported_artifact(path)
        set_status_label(
            self._result_status_lbl,
            f"Ready: exported {Path(path).name}",
            STATUS_SUCCESS,
        )
        self._show_export_toast(f"导出完成: {Path(path).name}", "OK", "success")

    def _set_exported_artifact(self, path: str) -> None:
        self._exported_path = path
        self._result_path_lbl.setText(path)
        self._btn_open.setEnabled(True)
        try:
            size_mb = export_artifact_size_bytes(path) / 1024 / 1024
            self._result_size_lbl.setText(f"产物大小: {size_mb:.2f} MB")
        except OSError as exc:
            self._result_size_lbl.setText("产物大小: 无法读取")
            logger.warning("Unable to read exported artifact size for %s: %s", path, exc)

    def _on_error(self, msg: str) -> None:
        self._status_lbl.setText(
            f"[错误] {_export_page_preview(msg, 'status_error_preview_max_chars')}"
        )
        self._exported_path = ""
        self._btn_open.setEnabled(False)
        set_status_label(
            self._result_status_lbl,
            f"Failed: {msg}",
            STATUS_ERROR,
        )
        self._show_export_toast(
            f"导出失败: {_export_page_preview(msg, 'toast_error_message_max_chars')}",
            "ERROR",
            "error",
        )

    def _on_cancelled(self, artifact_path: str) -> None:
        self._progress.setValue(0)
        self._exported_path = artifact_path
        self._btn_open.setEnabled(bool(artifact_path))
        if artifact_path:
            self._set_exported_artifact(artifact_path)
            message = f"取消请求在导出完成后生效，已保留产物：{Path(artifact_path).name}"
        else:
            self._result_path_lbl.setText("—")
            self._result_size_lbl.setText("产物大小: —")
            message = "模型导出已取消"
        self._status_lbl.setText(message)
        set_status_label(self._result_status_lbl, message, STATUS_WARNING)
        self._show_export_toast(message, "WARN", "warning")

    def _on_finished(self) -> None:
        thread = self.sender()
        if thread is self._thread:
            self._thread = None
            delete_thread_later(thread)
        self._refresh_model_capability_state()
        self._btn_export.setText("开始导出")

    def shutdown_background_tasks(self, timeout_ms: int | None = None) -> bool:
        if not thread_is_running(self._thread):
            return shutdown_thread_attributes(self, ("_thread",), 0)
        if timeout_ms is None:
            timeout_ms = _export_page_default_int(
                "background_thread_shutdown_timeout_ms"
            )
        return shutdown_thread_attributes(self, ("_thread",), timeout_ms)

    def closeEvent(self, event) -> None:
        if not self.shutdown_background_tasks():
            event.ignore()
            return
        super().closeEvent(event)

    def _on_open_dir(self) -> None:
        if not self._exported_path:
            self._show_result_warning("暂无可打开的导出结果，请先完成一次模型导出。")
            return
        try:
            open_path(Path(self._exported_path), select=True)
            self._set_result_status(f"已打开导出目录：{self._exported_path}", STATUS_SUCCESS)
        except Exception as exc:
            self._show_result_error("打开导出目录", exc)


install_export_page_sections(ExportPage)


__all__ = ["ExportPage"]
