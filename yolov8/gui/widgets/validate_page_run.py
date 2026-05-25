#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validation execution and result handling for ValidatePage."""
from __future__ import annotations

from yolov8.gui.widgets.validate_page_common import *  # noqa: F401,F403


class ValidatePageRunMixin:
    """Validation execution and result handling for ValidatePage."""

    def _on_start(self) -> None:
        if self._thread and self._thread.isRunning():
            return
        if not self._capability_profile.capability_enabled("validate"):
            ToastNotification.show_message(build_capability_hint(self._capability_profile, "validate"), level="WARN")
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
                ToastNotification.show_message("请先选择模型权重文件", level="WARN")
                return

        if not self._data_path:
            if task_prefers_directory_dataset(self._current_task_type()):
                ToastNotification.show_message("请先选择分类数据集目录", level="WARN")
            else:
                ToastNotification.show_message("请先选择数据集 YAML 配置文件", level="WARN")
            return

        guard = _page_attr("check_training_resource_guard")()
        if not guard.allowed:
            ToastNotification.show_message(
                "资源保护器已延后本次验证：" + "；".join(guard.issues[:2]),
                level="WARN",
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
        self._thread.error_occurred.connect(self._on_error)
        self._thread.finished.connect(self._on_finished)
        self._thread.start()
        ToastNotification.show_message("模型验证已开始（后台运行）", level="INFO")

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
            ToastNotification.show_message(
                f"验证完成，但写入模型排行榜失败：{exc}",
                level="WARN",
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
            ToastNotification.show_message(
                f"验证完成并已记录排行榜，但生成验证报告失败：{exc}",
                level="WARN",
            )
            return
        ToastNotification.show_message(
            f"{metric_profile.task_label}验证完成 {format_validation_summary(result)}，已记录到模型库排行榜并生成中文报告",
            level="OK",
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
        self._progress_msg.setText(f"[错误] {msg[:80]}")
        ToastNotification.show_message(f"验证失败: {msg[:40]}", level="ERROR")

    def _on_finished(self) -> None:
        self._btn_val.setEnabled(self._capability_profile.capability_enabled("validate"))
        self._btn_val.setText("开始验证")

    def _reset_results(self) -> None:
        self._reset_metric_schema()
        self._progress.setValue(0)
        self._progress_msg.setText("准备中...")


__all__ = ["ValidatePageRunMixin"]
