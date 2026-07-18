"""YOLO support and ecosystem smoke helpers for the project health page."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Callable

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QTableWidgetItem

from yolov8.gui.widgets.project_health_page_threads import _EcosystemCapabilitySmokeThread
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.utils.yolo_ecosystem_capability_smoke import EcosystemCapabilitySmokeResult
from yolov8.utils.yolo_family_adapter import build_yolo_support_matrix


logger = logging.getLogger(__name__)


_ECOSYSTEM_SMOKE_RESULT_FIELDS = (
    "display_name",
    "predict_enabled",
    "predict_count",
    "predict_reason",
    "track_enabled",
    "track_ids",
    "track_reason",
    "export_enabled",
    "export_format",
    "export_output_path",
    "export_reason",
)


def _project_health_attr(page, name: str, fallback):
    module = sys.modules.get(page.__class__.__module__)
    return getattr(module, name, fallback)


def _project_health_callable(page, name: str, fallback: Callable) -> Callable:
    return _project_health_attr(page, name, fallback)


def _set_status_label(self, text: str, object_name: str = "MutedText") -> None:
    self._status_lbl.setText(text)
    self._status_lbl.setStyleSheet("")
    self._status_lbl.setObjectName(object_name)
    self._status_lbl.style().unpolish(self._status_lbl)
    self._status_lbl.style().polish(self._status_lbl)


def _show_ecosystem_smoke_message(
    self,
    message: str,
    *,
    object_name: str = "MutedText",
    toast_level: str | None = None,
) -> None:
    self._detail_text.setPlainText(message)
    _set_status_label(self, message, object_name)
    if toast_level:
        ToastNotification.show_message(message, level=toast_level)


def _validate_ecosystem_smoke_results(results: list[EcosystemCapabilitySmokeResult]) -> None:
    for index, result in enumerate(results, start=1):
        missing_fields = [
            field_name
            for field_name in _ECOSYSTEM_SMOKE_RESULT_FIELDS
            if not hasattr(result, field_name)
        ]
        if missing_fields:
            display_name = getattr(result, "display_name", f"第 {index} 条结果")
            raise ValueError(f"{display_name} 缺少字段: {', '.join(missing_fields)}")


def _show_ecosystem_smoke_failure(self, message: str) -> None:
    self._ecosystem_smoke_results = []
    self._ecosystem_smoke_completed = True
    self._ecosystem_smoke_error = message
    self._refresh_ecosystem_capability_smoke_panel()
    _show_ecosystem_smoke_message(
        self,
        message,
        object_name="StatusErrorLabel",
        toast_level="ERROR",
    )


def _refresh_yolo_support_panel(self) -> None:
    table = getattr(self, "_support_table", None)
    summary = getattr(self, "_support_summary_lbl", None)
    if table is None:
        return

    profiles = _project_health_callable(self, "build_yolo_support_matrix", build_yolo_support_matrix)()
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
        values = [profile.version, profile.task_label]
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
                enabled = values[col] == "支持"
                item.setForeground(QColor("#10B981" if enabled else "#F59E0B"))
            table.setItem(row, col, item)

    if summary is not None:
        enabled_count = sum(
            1
            for profile in profiles
            for name in capability_names
            if profile.capability_enabled(name)
        )
        total_count = len(profiles) * len(capability_names)
        summary.setText(
            f"当前已纳入 {len(profiles)} 个家族/任务条目，已开放能力 {enabled_count}/{total_count}。"
        )

def _set_ecosystem_capability_smoke_state(self, running: bool) -> None:
    if hasattr(self, "_support_smoke_refresh_btn"):
        self._support_smoke_refresh_btn.setEnabled(not running)
        self._support_smoke_refresh_btn.setText("运行中..." if running else "运行能力 Smoke")

def _request_refresh_ecosystem_capability_smoke_panel(self) -> None:
    if self._ecosystem_smoke_thread and self._ecosystem_smoke_thread.isRunning():
        message = "外部生态能力 Smoke 正在运行，请稍候。"
        _show_ecosystem_smoke_message(
            self,
            message,
            object_name="StatusWarningLabel",
            toast_level="INFO",
        )
        return

    self._set_ecosystem_capability_smoke_state(True)
    self._ecosystem_smoke_completed = False
    _show_ecosystem_smoke_message(self, "正在后台执行外部生态能力 Smoke，请稍候查看真实推理、跟踪、导出证明。")
    try:
        self._ecosystem_smoke_thread = _project_health_attr(
            self,
            "_EcosystemCapabilitySmokeThread",
            _EcosystemCapabilitySmokeThread,
        )(self._project_root, self)
        self._ecosystem_smoke_thread.smoke_done.connect(self._on_ecosystem_capability_smoke_done)
        self._ecosystem_smoke_thread.smoke_failed.connect(self._on_ecosystem_capability_smoke_failed)
        self._ecosystem_smoke_thread.finished.connect(self._on_ecosystem_capability_smoke_finished)
        self._ecosystem_smoke_thread.start()
    except Exception as exc:
        logger.exception("外部生态能力 Smoke 任务启动失败")
        self._on_ecosystem_capability_smoke_finished()
        self._on_ecosystem_capability_smoke_failed(f"任务启动失败: {exc}")

def _refresh_ecosystem_capability_smoke_panel(self) -> None:
    table = getattr(self, "_support_smoke_table", None)
    summary = getattr(self, "_support_smoke_summary_lbl", None)
    if table is None:
        return

    if self._ecosystem_smoke_error:
        table.setRowCount(1)
        values = ["外部生态 Smoke", "失败", "失败", "失败", self._ecosystem_smoke_error]
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            if 1 <= col <= 3:
                item.setForeground(QColor("#EF4444"))
            table.setItem(0, col, item)
        if summary is not None:
            summary.setText(f"外部生态能力 Smoke 执行失败：{self._ecosystem_smoke_error}")
        return

    if not self._ecosystem_smoke_results and self._ecosystem_smoke_completed:
        table.setRowCount(1)
        values = [
            "外部生态 Smoke",
            "未返回",
            "未返回",
            "未返回",
            "Smoke 已完成，但没有返回任何能力结果。",
        ]
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            if 1 <= col <= 3:
                item.setForeground(QColor("#F59E0B"))
            table.setItem(0, col, item)
        if summary is not None:
            summary.setText("外部生态能力 Smoke 已执行，但没有返回任何能力结果。")
        return

    if not self._ecosystem_smoke_results:
        table.setRowCount(0)
        if summary is not None:
            summary.setText("尚未执行外部生态能力 Smoke，可手动运行以查看真实推理、跟踪、导出证明。")
        return

    table.setRowCount(len(self._ecosystem_smoke_results))
    predict_ready = 0
    track_ready = 0
    export_ready = 0
    for row, result in enumerate(self._ecosystem_smoke_results):
        if result.predict_enabled:
            predict_ready += 1
        if result.track_enabled:
            track_ready += 1
        if result.export_enabled:
            export_ready += 1

        predict_text = "通过" if result.predict_enabled else "灰置"
        if result.predict_enabled:
            predict_text = f"{predict_text}({result.predict_count})"
        track_text = "通过" if result.track_enabled else "灰置"
        if result.track_enabled and result.track_ids:
            track_text = f"{track_text}({len(result.track_ids)})"
        export_text = "通过" if result.export_enabled else "灰置"
        if result.export_enabled and result.export_output_path:
            export_text = f"{export_text}({Path(result.export_output_path).suffix or result.export_format})"

        detail_parts: list[str] = []
        if result.predict_enabled:
            detail_parts.append(f"推理检测数 {result.predict_count}")
        elif result.predict_reason:
            detail_parts.append(f"推理：{result.predict_reason}")
        if result.track_enabled:
            if result.track_ids:
                detail_parts.append(f"跟踪 ID {', '.join(str(item) for item in result.track_ids)}")
            else:
                detail_parts.append("跟踪已执行，当前未返回轨迹 ID")
        elif result.track_reason:
            detail_parts.append(f"跟踪：{result.track_reason}")
        if result.export_enabled:
            export_name = Path(result.export_output_path).name if result.export_output_path else result.export_format
            detail_parts.append(f"导出产物 {export_name}")
        elif result.export_reason:
            detail_parts.append(f"导出：{result.export_reason}")

        values = [
            result.display_name,
            predict_text,
            track_text,
            export_text,
            "；".join(detail_parts) or "当前未返回额外说明。",
        ]
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            if 1 <= col <= 3:
                enabled = str(value).startswith("通过")
                item.setForeground(QColor("#10B981" if enabled else "#F59E0B"))
            table.setItem(row, col, item)

    if summary is not None:
        total = len(self._ecosystem_smoke_results)
        summary.setText(
            f"已完成 {total} 个外部生态家族的能力 Smoke："
            f"推理 {predict_ready}/{total}，跟踪 {track_ready}/{total}，导出 {export_ready}/{total}。"
        )

def _on_ecosystem_capability_smoke_done(self, results: list[EcosystemCapabilitySmokeResult]) -> None:
    smoke_results = list(results)
    try:
        _validate_ecosystem_smoke_results(smoke_results)
    except ValueError as exc:
        logger.exception("外部生态能力 Smoke 结果解析失败")
        _show_ecosystem_smoke_failure(self, f"外部生态能力 Smoke 结果解析失败: {exc}")
        return

    self._ecosystem_smoke_results = smoke_results
    self._ecosystem_smoke_completed = True
    self._ecosystem_smoke_error = ""
    self._refresh_ecosystem_capability_smoke_panel()
    if not self._ecosystem_smoke_results:
        message = "外部生态能力 Smoke 已执行，但没有返回任何能力结果。"
        _show_ecosystem_smoke_message(
            self,
            message,
            object_name="StatusWarningLabel",
            toast_level="WARN",
        )
        return
    message = "外部生态能力 Smoke 已完成，健康中心已刷新运行证明。"
    _show_ecosystem_smoke_message(self, message, toast_level="OK")

def _on_ecosystem_capability_smoke_failed(self, message: str) -> None:
    _show_ecosystem_smoke_failure(self, f"外部生态能力 Smoke 执行失败：{message}")

def _on_ecosystem_capability_smoke_finished(self) -> None:
    self._set_ecosystem_capability_smoke_state(False)
    self._ecosystem_smoke_thread = None


_SUPPORT_METHODS = (
    "_refresh_yolo_support_panel",
    "_set_ecosystem_capability_smoke_state",
    "_request_refresh_ecosystem_capability_smoke_panel",
    "_refresh_ecosystem_capability_smoke_panel",
    "_on_ecosystem_capability_smoke_done",
    "_on_ecosystem_capability_smoke_failed",
    "_on_ecosystem_capability_smoke_finished",
)


def install_project_health_page_support(page_cls) -> None:
    for name in _SUPPORT_METHODS:
        setattr(page_cls, name, globals()[name])


__all__ = ["install_project_health_page_support"]
