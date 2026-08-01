#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inference runtime, media, and export actions Mixin for MainWindow."""

from __future__ import annotations

import logging
import warnings
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING
from PySide6.QtWidgets import QFileDialog

from yolov8.gui.core.model_switch_audit import (
    MODEL_SWITCH_STATUS_CONFIGURED,
    MODEL_SWITCH_STATUS_FAILED,
    MODEL_SWITCH_STATUS_INTERRUPTED,
    MODEL_SWITCH_STATUS_REQUESTED,
    MODEL_SWITCH_STATUS_SUCCEEDED,
    MODEL_SWITCH_STATUS_UNCHANGED,
    MODEL_SWITCH_STATUS_VALIDATION_REJECTED,
    ModelSwitchAuditContext,
    new_model_switch_operation_id,
    record_model_switch_audit,
)
from yolov8.gui.widgets.gui_defaults import get_gui_default, get_gui_int_default
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.utils.media_sources import is_image_source
from yolov8.utils.common.path import get_path_helper
from yolov8.utils.model_artifacts import validate_unified_model_path

if TYPE_CHECKING:
    from yolov8.gui.core.video_thread import VideoThread

logger = logging.getLogger(__name__)

_RUNTIME_TOAST_CONFIG_KEYS = {
    "start": "inference_runtime.toast_start_duration_ms",
    "stop": "inference_runtime.toast_stop_duration_ms",
    "error": "inference_runtime.toast_error_duration_ms",
    "warning": "inference_runtime.toast_warning_duration_ms",
    "success": "inference_runtime.toast_success_duration_ms",
}

_RUNTIME_EXPORT_EXTENSION_KEYS = {
    "csv": "export_csv_extension",
    "json": "export_json_extension",
}


class WindowInferenceRuntimeMixin:
    """MainWindow 推理运行时、媒体加载与数据导出 Mixin"""

    def _resolve_alert_threshold(self) -> int:
        value = self._config.get("detection.alert_threshold", None)
        if value in (None, ""):
            value = get_gui_int_default("inference_runtime.alert_threshold")
        return max(1, int(value))

    def _runtime_toast_duration_ms(self, toast_name: str) -> int:
        key = _RUNTIME_TOAST_CONFIG_KEYS[toast_name]
        return get_gui_int_default(key)

    def _runtime_message_preview(self, message: str) -> str:
        limit = max(1, get_gui_int_default("inference_runtime.toast_message_max_chars"))
        return str(message)[:limit]

    def _runtime_string_default(self, key: str) -> str:
        return str(get_gui_default(f"inference_runtime.{key}"))

    def _runtime_screenshot_timestamp(self, moment: datetime | None = None) -> str:
        timestamp = (moment or datetime.now()).strftime(
            self._runtime_string_default("screenshot_timestamp_format")
        )
        max_chars = max(
            0,
            get_gui_int_default("inference_runtime.screenshot_timestamp_max_chars"),
        )
        return timestamp[:max_chars] if max_chars else timestamp

    def _runtime_screenshot_filename(self, moment: datetime | None = None) -> str:
        extension = self._runtime_string_default("screenshot_file_extension")
        if extension and not extension.startswith("."):
            extension = f".{extension}"
        return (
            f"{self._runtime_string_default('screenshot_file_prefix')}"
            f"{self._runtime_screenshot_timestamp(moment)}"
            f"{extension}"
        )

    def _runtime_export_timestamp(self, moment: datetime | None = None) -> str:
        return (moment or datetime.now()).strftime(
            self._runtime_string_default("export_timestamp_format")
        )

    def _runtime_export_default_name(self, moment: datetime | None = None) -> str:
        return (
            f"{self._runtime_string_default('export_file_prefix')}"
            f"{self._runtime_export_timestamp(moment)}"
        )

    def _runtime_export_dialog_title(self) -> str:
        return self._runtime_string_default("export_dialog_title")

    def _runtime_export_filters(self) -> str:
        return self._runtime_string_default("export_filters")

    def _runtime_export_extension(self, export_format: str) -> str:
        extension = self._runtime_string_default(_RUNTIME_EXPORT_EXTENSION_KEYS[export_format])
        if extension and not extension.startswith("."):
            extension = f".{extension}"
        return extension

    def _runtime_export_format(self, path: Path, selected_filter: str) -> str:
        suffix = path.suffix.lower()
        selected_filter = str(selected_filter or "").lower()
        json_extension = self._runtime_export_extension("json").lower()
        csv_extension = self._runtime_export_extension("csv").lower()
        if "json" in selected_filter or suffix == json_extension:
            return "json"
        if "csv" in selected_filter or suffix == csv_extension:
            return "csv"
        return "csv"

    def _runtime_export_path(self, path: str, selected_filter: str) -> tuple[Path, str]:
        out_path = Path(path)
        export_format = self._runtime_export_format(out_path, selected_filter)
        if not out_path.suffix:
            out_path = out_path.with_suffix(self._runtime_export_extension(export_format))
        return out_path, export_format

    def _show_runtime_toast(self, message: str, level: str, toast_name: str) -> None:
        ToastNotification.show_message(
            message,
            level=level,
            duration_ms=self._runtime_toast_duration_ms(toast_name),
        )

    def _cleanup_alert_overlay(self) -> None:
        alert_overlay = getattr(self, "_alert", None)
        if alert_overlay is None:
            return

        clear = getattr(alert_overlay, "_clear", None)
        if callable(clear):
            try:
                clear()
            except Exception as exc:
                logger.warning("清理报警覆盖层失败: %s", exc)

        delete_later = getattr(alert_overlay, "deleteLater", None)
        if callable(delete_later):
            try:
                delete_later()
            except RuntimeError as exc:
                logger.debug("报警覆盖层释放时已失效: %s", exc)

        self._alert = None

    def _runtime_model_label(self, model_path: str) -> str:
        text = str(model_path or "").strip()
        return Path(text).name or text

    def _append_runtime_log(self, message: str, level: str = "INFO") -> None:
        layout_manager = getattr(self, "_layout_manager", None)
        log_card = getattr(layout_manager, "log_card", None)
        append = getattr(log_card, "append", None)
        if callable(append):
            append(message, level)

    def _show_optional_runtime_toast(self, message: str, level: str, toast_name: str) -> None:
        show_toast = getattr(self, "_show_runtime_toast", None)
        if callable(show_toast):
            show_toast(message, level, toast_name)

    def _refresh_runtime_model_widgets(self, preferred_model_path: str) -> None:
        refresh_model_list = getattr(getattr(self, "control_bar", None), "refresh_model_list", None)
        if callable(refresh_model_list):
            refresh_model_list(preferred_model_path=preferred_model_path)
        model_info_card = getattr(getattr(self, "_layout_manager", None), "model_info_card", None)
        load_static_info = getattr(model_info_card, "_load_static_info", None)
        if callable(load_static_info):
            load_static_info()

    def _set_runtime_model_switching(self, active: bool, model_path: str | None = None) -> None:
        set_switching = getattr(getattr(self, "control_bar", None), "set_model_switching", None)
        if callable(set_switching):
            set_switching(active, model_path)

    def _current_runtime_model_path(self) -> str:
        get_model_path = getattr(getattr(self, "_config", None), "get_model_path", None)
        if callable(get_model_path):
            return str(get_model_path() or "").strip()
        return ""

    def _runtime_inference_active(self) -> bool:
        is_running = getattr(getattr(self, "_video_thread", None), "isRunning", None)
        if not callable(is_running):
            return False
        try:
            return bool(is_running())
        except RuntimeError:
            return False

    def _runtime_model_switch_audit_context(self) -> ModelSwitchAuditContext | None:
        context = getattr(self, "_model_switch_audit_context", None)
        return context if isinstance(context, ModelSwitchAuditContext) else None

    def _record_runtime_model_switch_audit(
        self,
        context: ModelSwitchAuditContext,
        status: str,
        *,
        restored_model: str = "",
        error: str = "",
    ) -> None:
        record_model_switch_audit(
            operation_id=context.operation_id,
            status=status,
            requested_model=context.requested_model,
            previous_model=context.previous_model,
            restored_model=restored_model,
            error=error,
            runtime_active=context.runtime_active,
        )

    def _finish_runtime_model_switch_audit(
        self,
        status: str,
        *,
        requested_model: str = "",
        restored_model: str = "",
        error: str = "",
    ) -> None:
        context = WindowInferenceRuntimeMixin._runtime_model_switch_audit_context(self)
        if context is None:
            context = ModelSwitchAuditContext(
                operation_id=new_model_switch_operation_id(),
                requested_model=str(requested_model or "").strip(),
                runtime_active=WindowInferenceRuntimeMixin._runtime_inference_active(self),
            )
        WindowInferenceRuntimeMixin._record_runtime_model_switch_audit(
            self,
            context,
            status,
            restored_model=restored_model,
            error=error,
        )
        self._model_switch_audit_context = None

    def _interrupt_runtime_model_switch_audit(self, error: str) -> None:
        context = WindowInferenceRuntimeMixin._runtime_model_switch_audit_context(self)
        if context is None:
            return
        WindowInferenceRuntimeMixin._record_runtime_model_switch_audit(
            self,
            context,
            MODEL_SWITCH_STATUS_INTERRUPTED,
            error=error,
        )
        self._model_switch_audit_context = None

    def _on_runtime_model_validation_failed(self, model_path: str, error: str) -> None:
        previous_model_path = WindowInferenceRuntimeMixin._current_runtime_model_path(self)
        context = ModelSwitchAuditContext(
            operation_id=new_model_switch_operation_id(),
            requested_model=str(model_path or "").strip(),
            previous_model=previous_model_path,
            runtime_active=WindowInferenceRuntimeMixin._runtime_inference_active(self),
        )
        WindowInferenceRuntimeMixin._record_runtime_model_switch_audit(
            self,
            context,
            MODEL_SWITCH_STATUS_VALIDATION_REJECTED,
            error=error,
        )
        if previous_model_path:
            WindowInferenceRuntimeMixin._refresh_runtime_model_widgets(self, previous_model_path)
        WindowInferenceRuntimeMixin._set_runtime_model_switching(self, False)
        message = (
            "模型切换已取消: "
            f"{WindowInferenceRuntimeMixin._runtime_model_label(self, model_path)} "
            f"({WindowInferenceRuntimeMixin._runtime_message_preview(self, error)})"
        )
        WindowInferenceRuntimeMixin._append_runtime_log(self, message, "WARN")
        WindowInferenceRuntimeMixin._show_optional_runtime_toast(self, message, "WARN", "warning")

    def _connect_runtime_model_reload_feedback(self, thread) -> None:
        success_signal = getattr(thread, "model_reload_succeeded", None)
        success_connect = getattr(success_signal, "connect", None)
        if callable(success_connect):
            success_connect(self._on_runtime_model_reload_succeeded)

        failed_signal = getattr(thread, "model_reload_failed", None)
        failed_connect = getattr(failed_signal, "connect", None)
        if callable(failed_connect):
            failed_connect(self._on_runtime_model_reload_failed)

        backend_signal = getattr(thread, "backend_status_changed", None)
        backend_connect = getattr(backend_signal, "connect", None)
        if callable(backend_connect):
            backend_connect(self._on_runtime_backend_status_changed)

    def _on_runtime_backend_status_changed(self, status: dict) -> None:
        if not isinstance(status, dict):
            return
        backend = str(status.get("backend") or "unknown")
        if status.get("degraded"):
            acceptance = str(status.get("acceptance") or "unknown")
            message = (
                f"推理已降级到应急后端 {backend} "
                f"(验收状态: {acceptance})"
            )
            level = "WARN"
            toast_name = "warning"
        else:
            recovery = status.get("recovery")
            if not isinstance(recovery, dict) or recovery.get("state") != "recovered":
                return
            message = f"推理已自动恢复到正式后端 {backend}"
            level = "INFO"
            toast_name = "success"
        WindowInferenceRuntimeMixin._append_runtime_log(self, message, level)
        WindowInferenceRuntimeMixin._show_optional_runtime_toast(
            self,
            message,
            level,
            toast_name,
        )

    def _on_start_requested(self, source: int | str) -> None:
        """创建并启动 VideoThread，同时重置导出缓冲和报警。"""
        if self._video_thread and self._video_thread.isRunning():
            return

        self._exporter.clear()
        self._cleanup_alert_overlay()

        from yolov8.gui.main_window.window import VideoThread, AlertOverlay
        thread = VideoThread(None)
        thread.set_source(source)

        lm = self._layout_manager
        thread.frame_ready.connect(lm.video_card.update_frame)
        thread.frame_ready.connect(self._recorder.feed_pixmap)
        thread.stats_updated.connect(lm.stats_card.update_stats)
        thread.stats_updated.connect(self.status_bar.update_stats)
        thread.stats_updated.connect(self._exporter.record)
        thread.stats_updated.connect(lm.model_info_card.update_from_stats)  # ← 模型信息卡
        thread.stats_updated.connect(self._on_update_class_filter_names)    # ← 类别名称同步
        thread.status_changed.connect(self.status_bar.set_status)
        thread.status_changed.connect(lm.set_home_runtime_status)
        thread.error_occurred.connect(self._on_thread_error)
        thread.finished.connect(self._on_thread_finished)
        WindowInferenceRuntimeMixin._connect_runtime_model_reload_feedback(self, thread)

        # 初始化报警覆盖层
        threshold = self._resolve_alert_threshold()
        self._alert = AlertOverlay(lm.video_card, lm.log_card, threshold=threshold)
        thread.stats_updated.connect(self._alert.check)

        # BI 大屏：将推理 stats 喂入时序记录器
        try:
            bi_page = self._layout_manager.get_page("bi_dashboard")
            if bi_page is not None:
                thread.stats_updated.connect(
                    lambda s, _bi=bi_page: _bi.feed_stats(s, cam_id=0)
                )
        except Exception as _bi_e:
            logger.debug("BI 接入失败（页面未加载）: %s", _bi_e)

        # 生产驾驶舱：同步实时 FPS 等运行指标，供稳定性巡检生成真实运行报告。
        try:
            production_dashboard = self._layout_manager.get_page("production_dashboard")
            if production_dashboard is not None:
                thread.stats_updated.connect(
                    lambda s, _dashboard=production_dashboard: _dashboard.feed_stats(s, cam_id=0)
                )
        except Exception as _dashboard_e:
            logger.debug("生产驾驶舱接入失败（页面未加载）: %s", _dashboard_e)

        # 长期运行守护中心：同步实时 FPS，用于运行稳定性采样和中文诊断报告。
        try:
            runtime_guard = self._layout_manager.get_page("runtime_guard")
            if runtime_guard is not None:
                thread.stats_updated.connect(
                    lambda s, _guard=runtime_guard: _guard.feed_stats(s, cam_id=0)
                )
        except Exception as _guard_e:
            logger.debug("运行守护中心接入失败（页面未加载）: %s", _guard_e)

        if self._fullscreen_win and self._fullscreen_win.isVisible():
            thread.frame_ready.connect(self._fullscreen_win.update_frame)

        self._video_thread = thread
        thread.start()

        # VLM 当前帧按钮启用
        self._connect_vlm_live_bridge(thread)

        # 3D 全息雷达实景处理联动连接
        try:
            radar_page = None
            get_loaded_tab = getattr(self._layout_manager, "get_loaded_center_tab", None)
            if callable(get_loaded_tab):
                radar_page = get_loaded_tab("industrial_access_center", "radar_3d")
            if radar_page is None:
                pages = getattr(self._layout_manager, "_pages", {})
                if isinstance(pages, dict):
                    radar_page = pages.get("radar_3d")
            if radar_page is not None:
                thread.detections_ready.connect(radar_page.push_frame_and_detections)
        except Exception as exc:
            logger.debug("3D 全息雷达联动连接失败（可能页面未加载）: %s", exc)

        if self._tray:
            self._tray.set_running(True)
        self._show_runtime_toast("推理线程已启动", "OK", "start")
        logger.info("VideoThread 已启动，source=%s", source)

        # [方案F] 推理启动 → 自动切换大视频布局，HUD 目标数实时更新
        self._layout_manager.set_inference_mode(True)
        thread.stats_updated.connect(
            lambda s: lm.video_card.update_hud(s.get("count", 0))
        )

    def _on_stop_requested(self) -> None:
        """安全停止 VideoThread。"""
        if self._video_thread and self._video_thread.isRunning():
            self._video_thread.stop()

    def _on_conf_changed(self, value: float) -> None:
        """置信度变化时更新配置（不重启线程，下帧自动生效）。"""
        self._config.set("prediction.conf", value)

    def _request_runtime_model_reload(
        self,
        model_path: str,
        previous_model_path: str = "",
    ) -> None:
        video_thread = getattr(self, "_video_thread", None)
        request_reload = getattr(video_thread, "request_model_reload", None)
        runtime_active = WindowInferenceRuntimeMixin._runtime_inference_active(self)
        active_model_path = str(getattr(video_thread, "active_model_path", "") or "").strip()
        context = ModelSwitchAuditContext(
            operation_id=new_model_switch_operation_id(),
            requested_model=str(model_path or "").strip(),
            previous_model=active_model_path or str(previous_model_path or "").strip(),
            runtime_active=runtime_active,
        )
        if runtime_active:
            if active_model_path and active_model_path == str(model_path):
                WindowInferenceRuntimeMixin._record_runtime_model_switch_audit(
                    self,
                    context,
                    MODEL_SWITCH_STATUS_UNCHANGED,
                )
                return
            self._model_switch_audit_context = context
            WindowInferenceRuntimeMixin._record_runtime_model_switch_audit(
                self,
                context,
                MODEL_SWITCH_STATUS_REQUESTED,
            )
            if not callable(request_reload):
                WindowInferenceRuntimeMixin._on_runtime_model_reload_failed(
                    self,
                    model_path,
                    context.previous_model,
                    "运行线程不支持模型热切换",
                )
                return
            try:
                request_reload(model_path)
            except Exception as exc:
                WindowInferenceRuntimeMixin._on_runtime_model_reload_failed(
                    self,
                    model_path,
                    context.previous_model,
                    str(exc),
                )
                return
            WindowInferenceRuntimeMixin._set_runtime_model_switching(self, True, model_path)
            message = f"正在切换推理模型: {WindowInferenceRuntimeMixin._runtime_model_label(self, model_path)}"
            WindowInferenceRuntimeMixin._append_runtime_log(self, message, "INFO")
            WindowInferenceRuntimeMixin._show_optional_runtime_toast(self, message, "INFO", "start")
            return
        WindowInferenceRuntimeMixin._record_runtime_model_switch_audit(
            self,
            context,
            MODEL_SWITCH_STATUS_CONFIGURED,
        )

    def _on_runtime_model_reload_succeeded(self, model_path: str) -> None:
        WindowInferenceRuntimeMixin._finish_runtime_model_switch_audit(
            self,
            MODEL_SWITCH_STATUS_SUCCEEDED,
            requested_model=model_path,
        )
        WindowInferenceRuntimeMixin._set_runtime_model_switching(self, False)
        message = f"推理模型已切换: {WindowInferenceRuntimeMixin._runtime_model_label(self, model_path)}"
        WindowInferenceRuntimeMixin._append_runtime_log(self, message, "OK")
        WindowInferenceRuntimeMixin._show_optional_runtime_toast(self, message, "OK", "success")

    def _on_runtime_model_reload_failed(self, model_path: str, restored_path: str, error: str) -> None:
        WindowInferenceRuntimeMixin._finish_runtime_model_switch_audit(
            self,
            MODEL_SWITCH_STATUS_FAILED,
            requested_model=model_path,
            restored_model=restored_path,
            error=error,
        )
        failed_name = WindowInferenceRuntimeMixin._runtime_model_label(self, model_path)
        error_preview = WindowInferenceRuntimeMixin._runtime_message_preview(self, error)
        if restored_path:
            self._config.set_model_path(restored_path)
            self._config.save()
            WindowInferenceRuntimeMixin._refresh_runtime_model_widgets(self, restored_path)
            restored_name = WindowInferenceRuntimeMixin._runtime_model_label(self, restored_path)
            message = f"模型切换失败，已恢复: {restored_name} ({failed_name}: {error_preview})"
            level = "WARN"
            toast_name = "warning"
        else:
            message = f"模型切换失败，未能恢复上一模型: {failed_name} ({error_preview})"
            level = "ERROR"
            toast_name = "error"
        WindowInferenceRuntimeMixin._set_runtime_model_switching(self, False)
        WindowInferenceRuntimeMixin._append_runtime_log(self, message, level)
        WindowInferenceRuntimeMixin._show_optional_runtime_toast(self, message, level, toast_name)

    def _on_model_changed(self, text: str) -> None:
        """模型选择变化时更新配置并通知卡片刷新。"""
        model_path = self.control_bar._model_combo.currentData() or text
        if model_path:
            previous_model_path = WindowInferenceRuntimeMixin._current_runtime_model_path(self)
            validation = validate_unified_model_path(model_path)
            if not validation.ok:
                WindowInferenceRuntimeMixin._on_runtime_model_validation_failed(
                    self,
                    model_path,
                    validation.error,
                )
                return
            model_path = validation.model_path
            self._config.set_model_path(model_path)
            self._config.save()
            # 同步更新右下角模型信息卡片的显示内容
            if hasattr(self._layout_manager, "model_info_card"):
                self._layout_manager.model_info_card._load_static_info()
            WindowInferenceRuntimeMixin._request_runtime_model_reload(
                self,
                model_path,
                previous_model_path,
            )

    def _on_thread_error(self, msg: str) -> None:
        logger.error("VideoThread 错误: %s", msg)
        self._layout_manager.log_card.append(msg, "ERROR")
        WindowInferenceRuntimeMixin._interrupt_runtime_model_switch_audit(self, msg)
        WindowInferenceRuntimeMixin._set_runtime_model_switching(self, False)
        self.control_bar.force_stop_ui()
        self.control_bar.force_stop_record_ui()
        # [方案F] 出错也恢复正常布局
        self._layout_manager.set_inference_mode(False)
        if self._tray:
            self._tray.set_running(False)
        self._cleanup_alert_overlay()
        self._show_runtime_toast(
            f"推理出错: {self._runtime_message_preview(msg)}",
            "ERROR",
            "error",
        )

    def _on_thread_finished(self) -> None:
        thread = self._video_thread
        source = getattr(thread, "source", "")
        if is_image_source(source):
            self._layout_manager.log_card.append(f"图像推理完成: {source}", "OK")
        else:
            self._layout_manager.video_card.clear()
        WindowInferenceRuntimeMixin._interrupt_runtime_model_switch_audit(
            self,
            "推理线程在模型切换完成前结束",
        )
        WindowInferenceRuntimeMixin._set_runtime_model_switching(self, False)
        self.control_bar.force_stop_ui()
        self.control_bar.force_stop_record_ui()
        if self._recorder.is_recording:
            self._recorder.stop_recording()
        if self._tray:
            self._tray.set_running(False)
        # VLM 当前帧按钮禁用
        self._disable_vlm_live_mode()
        # [方案F] 推理停止 → 自动恢复正常仪表盘布局
        self._layout_manager.set_inference_mode(False)
        self._cleanup_alert_overlay()
        self._show_runtime_toast("推理已停止", "INFO", "stop")

        self._cleanup_video_thread(thread)

    def _cleanup_video_thread(self, thread: "VideoThread | None" = None) -> None:
        thread = thread or self._video_thread
        if thread is None:
            return

        if thread is self._video_thread:
            self._video_thread = None

        for signal_name in (
            "frame_ready",
            "stats_updated",
            "error_occurred",
            "status_changed",
            "detections_ready",
            "model_reload_succeeded",
            "model_reload_failed",
            "backend_status_changed",
            "finished",
        ):
            signal = getattr(thread, signal_name, None)
            disconnect = getattr(signal, "disconnect", None)
            if not callable(disconnect):
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    disconnect()
            except (RuntimeError, TypeError):
                pass

        try:
            is_running = bool(thread.isRunning())
        except (RuntimeError, AttributeError):
            return

        delete_later = getattr(thread, "deleteLater", None)
        if not is_running and callable(delete_later):
            try:
                delete_later()
            except RuntimeError:
                pass

    def _loaded_vlm_page(self):
        pages = getattr(self._layout_manager, "_pages", {})
        return pages.get("vlm") if isinstance(pages, dict) else None

    def _connect_vlm_live_bridge(self, thread: VideoThread) -> None:
        vlm = self._loaded_vlm_page()
        if vlm is None:
            logger.debug("VLM 页面尚未加载，跳过实时画面桥接")
            return
        try:
            thread.frame_ready.connect(vlm.feed_pixmap)
            vlm.set_live_mode(True)
        except Exception as exc:
            self._report_optional_bridge_error("VLM 实时画面桥接失败", exc)

    def _disable_vlm_live_mode(self) -> None:
        vlm = self._loaded_vlm_page()
        if vlm is None:
            return
        try:
            vlm.set_live_mode(False)
        except Exception as exc:
            self._report_optional_bridge_error("VLM 实时模式关闭失败", exc)

    def _report_optional_bridge_error(self, title: str, exc: Exception) -> None:
        message = f"{title}: {exc}"
        logger.warning(message)
        self._append_log(message, "WARN")

    def _on_filter_changed(self, class_ids) -> None:
        """类别过滤卡发出变刻时，动态更新 VideoThread 的推理类别过滤列表。"""
        if self._video_thread and self._video_thread.isRunning():
            self._video_thread.set_filter_classes(class_ids)

    def _on_update_class_filter_names(self, stats: dict) -> None:
        """从推理 stats 中提取 model_names 并将中文类别名称同步到 ClassFilterCard。"""
        names = stats.get("model_names", {})
        if names:
            self._layout_manager.class_filter_card.load_names(names)

    def _on_record_toggle(self) -> None:
        """切换录制状态（Ctrl+W 或录制按钮触发）。"""
        if not (self._video_thread and self._video_thread.isRunning()):
            self._show_runtime_toast("请先开始推理再进行录制", "WARN", "warning")
            self.control_bar.force_stop_record_ui()
            return
        if self._recorder.is_recording:
            self._recorder.stop_recording()
        else:
            started = self._recorder.start_recording()
            if started is False or not self._recorder.is_recording:
                self.control_bar.force_stop_record_ui()
                self._show_runtime_toast("录制启动失败", "ERROR", "error")

    def _on_fullscreen_requested(self) -> None:
        """弹出全屏视频窗口并同步最新帧。"""
        from yolov8.gui.main_window.window import FullscreenVideo
        if self._fullscreen_win is None:
            self._fullscreen_win = FullscreenVideo()
            self._fullscreen_win.closed.connect(self._on_fullscreen_closed)

        # 立即显示最新帧（如果有）
        pix = self._layout_manager.video_card.current_pixmap()
        if pix:
            self._fullscreen_win.update_frame(pix)

        # 若推理线程运行中，接入实时帧
        if self._video_thread and self._video_thread.isRunning():
            try:
                self._video_thread.frame_ready.connect(self._fullscreen_win.update_frame)
            except RuntimeError:
                pass

        self._fullscreen_win.open_fullscreen()

    def _on_fullscreen_closed(self) -> None:
        """全屏关闭后断开帧信号。"""
        if self._video_thread and self._fullscreen_win:
            try:
                self._video_thread.frame_ready.disconnect(self._fullscreen_win.update_frame)
            except RuntimeError:
                pass

    def _on_screenshot(self) -> None:
        """将当前视频帧保存到 screenshots/ 目录。"""
        pix = self._layout_manager.video_card.current_pixmap()
        if pix is None or pix.isNull():
            self._show_runtime_toast("暂无画面可截图", "WARN", "warning")
            return

        from yolov8.gui.main_window.window import get_path_helper
        shot_dir = get_path_helper().get_webcam_screenshot_dir(create=True)
        path = shot_dir / self._runtime_screenshot_filename()
        if pix.save(str(path)):
            self._show_runtime_toast(f"截图已保存: {path.name}", "OK", "success")
            self._layout_manager.log_card.append(f"截图保存: {path}", "OK")
        else:
            self._show_runtime_toast("截图保存失败", "ERROR", "error")

    def take_screenshot(self) -> None:
        """Public screenshot command used by plugin and shortcut dispatchers."""
        self._on_screenshot()

    def _on_export_results(self) -> None:
        """弹出保存对话框，将已录制数据导出为 CSV 或 JSON。"""
        if getattr(self._exporter, "record_count", None) == 0:
            message = "导出失败: 没有可导出的推理记录"
            self._show_runtime_toast(message, "WARN", "warning")
            self._layout_manager.log_card.append(message, "WARN")
            return

        default_path = (
            get_path_helper().get_report_dir(create=True)
            / self._runtime_export_default_name()
        )
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            self._runtime_export_dialog_title(),
            str(default_path),
            self._runtime_export_filters(),
        )
        if not path:
            return

        out_path, export_format = self._runtime_export_path(path, selected_filter)
        try:
            if export_format == "json":
                saved = self._exporter.save_json(out_path)
            else:
                saved = self._exporter.save_csv(out_path)
            saved = Path(saved)
            if not saved.is_file() or saved.stat().st_size <= 0:
                raise OSError(f"未生成有效导出文件: {saved}")
        except Exception as exc:
            message = f"导出失败: {exc}"
            logger.exception("导出推理结果失败: %s", exc)
            self._show_runtime_toast(message, "ERROR", "error")
            self._layout_manager.log_card.append(message, "ERROR")
            return

        self._show_runtime_toast(f"已导出: {saved.name}", "OK", "success")
        self._layout_manager.log_card.append(f"结果已导出: {saved}", "OK")
