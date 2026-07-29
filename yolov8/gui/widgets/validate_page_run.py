#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validation execution and result handling for ValidatePage."""
from __future__ import annotations

from yolov8.gui.widgets.background_thread_lifecycle import (
    delete_thread_later,
    request_thread_stop,
)
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.validate_page_common import (
    ToastNotification,
    _page_attr,
    build_capability_hint,
    format_validation_summary,
    logger,
    profile_from_metrics,
    task_prefers_directory_dataset,
)


def _validate_page_default_int(key: str) -> int:
    return get_gui_int_default(f"validate_page.{key}")


def _validate_page_preview(text: object, max_chars_key: str) -> str:
    value = str(text)
    max_chars = max(1, _validate_page_default_int(max_chars_key))
    if len(value) <= max_chars:
        return value
    return f"{value[:max_chars]}..."


def _show_validate_toast(message: str, level: str, duration_name: str) -> None:
    ToastNotification.show_message(
        message,
        level=level,
        duration_ms=_validate_page_default_int(f"toast_{duration_name}_duration_ms"),
    )


def _validate_page_exception_preview(exc: Exception) -> str:
    return _validate_page_preview(exc, "toast_error_message_max_chars")


class ValidatePageRunMixin:
    """Validation execution and result handling for ValidatePage."""

    def _on_start(self) -> None:
        if self._thread and self._thread.isRunning():
            request_thread_stop(self._thread)
            self._btn_val.setEnabled(False)
            self._btn_val.setText("正在停止...")
            self._progress_msg.setText("正在等待当前验证批次结束...")
            return
        if not self._capability_profile.capability_enabled("validate"):
            _show_validate_toast(
                build_capability_hint(self._capability_profile, "validate"),
                "WARN",
                "warning",
            )
            self._refresh_model_capability_state()
            return

        if not self._model_path:
            try:
                from yolov8.utils.common.path import get_path_helper
                mp = get_path_helper()._resolve_path(
                    self._resolve_preferred_model_path(),
                    create=False
                )
                self._apply_model_path(str(mp))
            except Exception:
                _show_validate_toast("请先选择模型权重文件", "WARN", "warning")
                return

        if not self._data_path:
            if task_prefers_directory_dataset(self._current_task_type()):
                _show_validate_toast("请先选择分类数据集目录", "WARN", "warning")
            else:
                _show_validate_toast("请先选择数据集 YAML 配置文件", "WARN", "warning")
            return

        guard = _page_attr("check_training_resource_guard")()
        if not guard.allowed:
            _show_validate_toast(
                "资源保护器已延后本次验证：" + "；".join(guard.issues[:2]),
                "WARN",
                "warning",
            )
            return

        self._reset_results()
        self._btn_val.setEnabled(False)
        self._btn_val.setText("验证中...")

        self._thread = _page_attr("_ValidateThread")(
            model_path=self._model_path,
            data_config=self._data_path,
            parent=self,
        )
        self._thread.progress_changed.connect(self._on_progress)
        self._thread.result_ready.connect(self._on_result)
        self._thread.cancelled.connect(self._on_cancelled)
        self._thread.error_occurred.connect(self._on_error)
        self._thread.finished.connect(self._on_finished)
        self._thread.start()
        self._btn_val.setEnabled(True)
        self._btn_val.setText("停止验证")
        _show_validate_toast("模型验证已开始（后台运行）", "INFO", "start")

    def _on_progress(self, pct: int, msg: str) -> None:
        self._progress.setValue(pct)
        self._progress_msg.setText(msg)

    def _on_result(self, result: dict) -> None:
        metric_profile = profile_from_metrics(result)
        self._apply_result_cards(metric_profile.display_metrics)
        try:
            _page_attr("record_model_validation_result")(
                self._model_path,
                self._data_path,
                result,
            )
        except Exception as exc:
            logger.warning("写入模型验证历史失败: %s", exc)
            _show_validate_toast(
                "验证完成，但写入模型排行榜失败："
                f"{_validate_page_exception_preview(exc)}",
                "WARN",
                "warning",
            )
            return
        try:
            self._last_report_bundle = _page_attr("generate_validation_report_bundle")(
                self._model_path,
                self._data_path,
                result,
            )
        except Exception as exc:
            logger.warning("生成验证报告失败: %s", exc)
            _show_validate_toast(
                "验证完成并已记录排行榜，但生成验证报告失败："
                f"{_validate_page_exception_preview(exc)}",
                "WARN",
                "warning",
            )
            return
        _show_validate_toast(
            f"{metric_profile.task_label}验证完成 {format_validation_summary(result)}，已记录到模型库排行榜并生成中文报告",
            "OK",
            "success",
        )

        if self._report_center_dialog is not None and self._report_center_dialog.isVisible():
            self._refresh_report_center(
                preferred_key=str(getattr(self._last_report_bundle, "json_path", "") or ""),
            )

        # Legacy folder-opener code path is intentionally disabled; the dialog-based report center below is authoritative.
        """
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve()))):
            ToastNotification.show_message("已打开验证报告中心", level="OK")
        else:
            ToastNotification.show_message(f"验证报告中心目录：{path}", level="INFO")

        """

    def _on_error(self, msg: str) -> None:
        self._progress_msg.setText(
            f"[错误] {_validate_page_preview(msg, 'progress_error_preview_max_chars')}"
        )
        _show_validate_toast(
            f"验证失败: {_validate_page_preview(msg, 'toast_error_message_max_chars')}",
            "ERROR",
            "error",
        )

    def _on_cancelled(self) -> None:
        self._progress.setValue(0)
        self._progress_msg.setText("验证已取消")
        _show_validate_toast("模型验证已取消", "WARN", "warning")

    def _on_finished(self) -> None:
        thread = self.sender()
        if thread is self._thread:
            self._thread = None
            delete_thread_later(thread)
        self._btn_val.setEnabled(self._capability_profile.capability_enabled("validate"))
        self._btn_val.setText("开始验证")

    def _reset_results(self) -> None:
        self._reset_metric_schema()
        self._progress.setValue(0)
        self._progress_msg.setText("准备中...")


__all__ = ["ValidatePageRunMixin"]
