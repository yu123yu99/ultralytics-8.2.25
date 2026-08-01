#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多路摄像头检测页面。"""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QApplication, QLabel, QSizePolicy, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.core.alert_popup_bridge import AlertPopupBridge
from yolov8.gui.utils.open_path import open_path
from yolov8.gui.utils.text_edit import append_plain_text
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.multi_cam_page_helpers import _MultiCamThread
from yolov8.gui.widgets.multi_cam_page_sections import install_multi_cam_page_sections
from yolov8.gui.widgets.toast_notification import ToastNotification

logger = logging.getLogger(__name__)


def _parse_camera_sources(text: str, max_sources: int) -> list[str]:
    sources = [part.strip() for part in re.split(r"[,;\n]+", text) if part.strip()]
    if not sources:
        raise ValueError("请至少填写一个视频源")
    if len(sources) > max_sources:
        raise ValueError(f"视频源最多支持 {max_sources} 路")
    if len(set(sources)) != len(sources):
        raise ValueError("视频源不能重复")
    return sources


def _multi_cam_page_default_int(key: str) -> int:
    return get_gui_int_default(f"multi_cam_page.{key}")


def _multi_cam_page_preview(text: object, max_chars_key: str) -> str:
    value = str(text)
    max_chars = max(1, _multi_cam_page_default_int(max_chars_key))
    if len(value) <= max_chars:
        return value
    return f"{value[:max_chars]}..."


def _show_multi_cam_toast(message: str, level: str, duration_name: str) -> None:
    ToastNotification.show_message(
        message,
        level=level,
        duration_ms=_multi_cam_page_default_int(f"toast_{duration_name}_duration_ms"),
    )


class MultiCamPage(QWidget):
    """最多支持四路摄像头流的同步检测页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._thread: Optional[_MultiCamThread] = None
        self._displays: list[QLabel] = []
        self._latest_frames: dict[int, QPixmap] = {}
        self._last_stats: dict = {}
        self._backend_status: dict = {}
        self._muted_rules: dict[str, float] = {}
        self._last_run_failed = False
        self._build_ui()
        self._alert_bridge = AlertPopupBridge.instance()
        self._alert_bridge_connected = False
        self._connect_alert_bridge()

        app = QApplication.instance()
        if app:
            app.aboutToQuit.connect(self._cleanup_threads_on_exit)

    def _connect_alert_bridge(self) -> None:
        if self._alert_bridge_connected:
            return
        self._alert_bridge.alert_triggered.connect(
            self._on_alert_popup,
            Qt.ConnectionType.QueuedConnection,
        )
        self._alert_bridge_connected = True

    def _disconnect_alert_bridge(self) -> None:
        if not self._alert_bridge_connected:
            return
        try:
            self._alert_bridge.alert_triggered.disconnect(self._on_alert_popup)
        except RuntimeError:
            logger.debug("MultiCamPage: alert bridge was already disconnected")
        self._alert_bridge_connected = False

    def _cleanup_threads_on_exit(self) -> None:
        self._disconnect_alert_bridge()
        if self._thread and self._thread.isRunning():
            logger.info("MultiCamPage: waiting for inference thread to exit safely...")
            self._thread.stop()
            timeout_ms = int(self._config.get("multi_camera.thread_stop_timeout_ms"))
            if not self._thread.wait(timeout_ms):
                logger.error(
                    "MultiCamPage: inference thread did not exit within %d ms",
                    timeout_ms,
                )

    def showEvent(self, event) -> None:
        self._connect_alert_bridge()
        super().showEvent(event)

    def closeEvent(self, event) -> None:
        self._cleanup_threads_on_exit()
        super().closeEvent(event)

    def _configured_sources(self) -> list[str]:
        max_sources = int(self._config.get("multi_camera.max_sources"))
        raw_sources = self._config.get("multi_camera.sources")
        if isinstance(raw_sources, str):
            return _parse_camera_sources(raw_sources, max_sources)
        sources = [str(source).strip() for source in (raw_sources or [])]
        return _parse_camera_sources(";".join(sources), max_sources)

    def _rebuild_grid(self, count: int) -> None:
        for label in self._displays:
            self._grid_layout.removeWidget(label)
            label.deleteLater()
        self._displays.clear()

        for index in range(count):
            label = QLabel(f"摄像头 {index} | 等待中...")
            label.setObjectName("VideoDisplay")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
            )
            row, col = divmod(index, 2)
            self._grid_layout.addWidget(label, row, col)
            self._displays.append(label)

    def _on_cam_count_changed(self, count: int) -> None:
        if not (self._thread and self._thread.isRunning()):
            try:
                current_sources = _parse_camera_sources(
                    self._source_edit.text(),
                    int(self._config.get("multi_camera.max_sources")),
                )
            except ValueError:
                current_sources = []
            if current_sources == [str(index) for index in range(len(current_sources))]:
                self._source_edit.setText(
                    "; ".join(str(index) for index in range(count))
                )
            self._rebuild_grid(count)

    def _on_sources_edited(self) -> None:
        if self._thread and self._thread.isRunning():
            return
        try:
            sources = _parse_camera_sources(
                self._source_edit.text(),
                int(self._config.get("multi_camera.max_sources")),
            )
        except ValueError as exc:
            self._stat_lbl.setText(str(exc))
            return
        self._cam_spin.setValue(len(sources))
        self._rebuild_grid(len(sources))
        self._stat_lbl.setText(f"已配置 {len(sources)} 路视频源")

    def _on_toggle(self) -> None:
        if self._thread and self._thread.isRunning():
            self._thread.stop()
            self._btn_run.setEnabled(False)
            self._btn_run.setText("停止中...")
            self._stat_lbl.setText("正在回收多路视频与推理资源...")
        else:
            self._start()

    def _cleanup_thread(self) -> None:
        if self._thread is not None and hasattr(self._thread, "deleteLater"):
            self._thread.deleteLater()
        self._thread = None

    def _start(self) -> None:
        max_sources = int(self._config.get("multi_camera.max_sources"))
        try:
            sources = _parse_camera_sources(self._source_edit.text(), max_sources)
            count = self._cam_spin.value()
            if len(sources) != count:
                raise ValueError(
                    f"视频源数量为 {len(sources)}，与摄像头数量 {count} 不一致"
                )
        except ValueError as exc:
            self._stat_lbl.setText(str(exc))
            _show_multi_cam_toast(str(exc), "ERROR", "error")
            return

        self._rebuild_grid(count)
        self._latest_frames.clear()
        self._backend_status = {}
        self._last_run_failed = False

        try:
            self._config.set("multi_camera.sources", sources)
            self._config.save()
        except Exception as exc:
            logger.warning("MultiCamPage: failed to persist camera sources: %s", exc)

        model_path = None

        conf = self._conf_slider.value() / 100.0
        enable_reid = self._reid_chk.isChecked()
        enable_nvr = self._nvr_chk.isChecked()
        self._thread = _MultiCamThread(
            model_path,
            sources,
            conf,
            enable_reid=enable_reid,
            enable_nvr=enable_nvr,
            config=self._config,
            parent=None,
        )
        self._thread.frame_ready.connect(self._on_frame)
        self._thread.stats_updated.connect(self._on_stats)
        self._thread.reid_event.connect(self._on_reid_event)
        self._thread.alert_event.connect(self._on_alert_popup)
        self._thread.started_ready.connect(self._on_thread_started)
        self._thread.backend_status_changed.connect(
            self._on_backend_status_changed
        )
        self._thread.error_occurred.connect(self._on_error)
        self._thread.finished.connect(self._on_finished)
        self._thread.finished.connect(self._cleanup_thread)
        self._thread.start()

        self._btn_run.setText("停止")
        self._btn_run.setObjectName("BtnDanger")
        self._btn_run.style().unpolish(self._btn_run)
        self._btn_run.style().polish(self._btn_run)
        self._set_controls_enabled(False)
        self._stat_lbl.setText(f"正在连接 0/{count} 路视频源...")
        self._backend_lbl.setText("推理后端: 选择中")
        self._backend_lbl.setStyleSheet("color:#6B7280; font-size:11px;")
        self._nvr_lbl.setText("NVR: 正在初始化" if enable_nvr else "NVR: 已关闭")

    def _on_thread_started(self, state: dict) -> None:
        ready_count = len(state.get("ready_camera_ids", []))
        configured_count = int(state.get("configured_camera_count", ready_count))
        self._stat_lbl.setText(f"运行中 | 首帧就绪 {ready_count}/{configured_count}")
        self._nvr_lbl.setText("NVR: 录像缓存中" if self._nvr_chk.isChecked() else "NVR: 已关闭")
        _show_multi_cam_toast(
            f"多摄像头检测已就绪，首帧 {ready_count}/{configured_count} 路",
            "OK",
            "start",
        )

    def _on_backend_status_changed(self, status: dict) -> None:
        if not isinstance(status, dict):
            return
        previous_status = self._backend_status
        self._backend_status = dict(status)
        backend = str(status.get("backend") or "unknown")
        device = str(status.get("device") or "unknown")
        if status.get("degraded"):
            acceptance = str(status.get("acceptance") or "unknown")
            self._backend_lbl.setText(
                f"推理后端: 应急 {backend}/{device}"
            )
            self._backend_lbl.setStyleSheet(
                "color:#F59E0B; font-size:11px; font-weight:600;"
            )
            _show_multi_cam_toast(
                f"多路推理已降级到应急后端 {backend} "
                f"(验收状态: {acceptance})",
                "WARN",
                "start",
            )
            return

        self._backend_lbl.setText(f"推理后端: {backend}/{device}")
        self._backend_lbl.setStyleSheet(
            "color:#10B981; font-size:11px; font-weight:600;"
        )
        recovery = status.get("recovery")
        recovered = (
            isinstance(recovery, dict) and recovery.get("state") == "recovered"
        )
        if previous_status.get("degraded") or recovered:
            _show_multi_cam_toast(
                f"多路推理已恢复到正式后端 {backend}",
                "OK",
                "info",
            )

    def _on_frame(self, cam_id: int, frame: QImage | QPixmap) -> None:
        pixmap = frame if isinstance(frame, QPixmap) else QPixmap.fromImage(frame)
        self._latest_frames[cam_id] = pixmap
        if cam_id < len(self._displays):
            label = self._displays[cam_id]
            scaled = pixmap.scaled(
                label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
            label.setPixmap(scaled)

    def _on_stats(self, stats: dict) -> None:
        self._last_stats = dict(stats)
        self._fps_lbl.setText(f"总 FPS: {stats.get('fps', 0)}")
        self._det_lbl.setText(
            f"每秒检测数: {stats.get('detections_per_sec', 0)}"
        )
        cross_groups = stats.get("cross_groups", 0)
        if hasattr(self, "_cross_lbl"):
            self._cross_lbl.setText(f"跨摄像头分组: {cross_groups}")
        online = int(stats.get("online_cameras", 0))
        total = int(stats.get("cam_count", len(self._displays)))
        reconnecting = int(stats.get("reconnecting_cameras", 0))
        errors = int(stats.get("error_count", 0))
        self._stat_lbl.setText(
            f"在线 {online}/{total} | 重连 {reconnecting} | 推理错误 {errors}"
        )
        self._nvr_lbl.setText(
            "NVR: 录像缓存中" if stats.get("nvr_active") else "NVR: 已关闭"
        )
        self._apply_stream_status(stats.get("stream_status", []))

    def _apply_stream_status(self, stream_status: list[dict]) -> None:
        max_age = float(self._config.get("multi_camera.online_frame_age_sec"))
        for item in stream_status:
            try:
                camera_id = int(item.get("channel_id"))
            except (TypeError, ValueError):
                continue
            if camera_id >= len(self._displays):
                continue
            age = item.get("last_frame_age_sec")
            unavailable = (
                not item.get("is_running")
                or item.get("is_reconnecting")
                or age is None
                or float(age) > max_age
            )
            if unavailable:
                self._latest_frames.pop(camera_id, None)
                label = self._displays[camera_id]
                label.clear()
                state = "重连中" if item.get("is_reconnecting") else "等待视频"
                error = str(item.get("error_msg") or "").strip()
                label.setText(f"摄像头 {camera_id} | {state}" + (f"\n{error}" if error else ""))

    def _on_reid_event(
        self,
        cam_from: int,
        cam_to: int,
        class_name: str,
        gid: int,
    ) -> None:
        import datetime

        ts = datetime.datetime.now().strftime("%H:%M:%S")
        append_plain_text(
            self._reid_log,
            f"[{ts}] 跨摄像头匹配 摄像头{cam_from} -> "
            f"摄像头{cam_to} {class_name} GID={gid}",
        )

    def _on_error(self, msg: str) -> None:
        self._last_run_failed = True
        self._stat_lbl.setText(
            f"[错误] {_multi_cam_page_preview(msg, 'status_error_preview_max_chars')}"
        )
        self._nvr_lbl.setText("NVR: 已停止")
        _show_multi_cam_toast(
            f"多摄像头检测错误: {_multi_cam_page_preview(msg, 'toast_error_message_max_chars')}",
            "ERROR",
            "error",
        )

    def _on_finished(self) -> None:
        self._set_controls_enabled(True)
        self._btn_run.setEnabled(True)
        if self._last_run_failed:
            self._btn_run.setText("开始")
            self._btn_run.setObjectName("BtnPrimary")
            self._btn_run.style().unpolish(self._btn_run)
            self._btn_run.style().polish(self._btn_run)
        else:
            self._reset_btn()
        for label in self._displays:
            label.clear()
            label.setText("已停止")
        self._latest_frames.clear()
        self._backend_status = {}
        self._backend_lbl.setText("推理后端: 已停止")
        self._backend_lbl.setStyleSheet("color:#6B7280; font-size:11px;")
        self._nvr_lbl.setText("NVR: 待机")
        if not self._last_run_failed:
            _show_multi_cam_toast("多摄像头检测已停止", "INFO", "info")

    def _reset_btn(self) -> None:
        self._btn_run.setText("开始")
        self._btn_run.setObjectName("BtnPrimary")
        self._btn_run.style().unpolish(self._btn_run)
        self._btn_run.style().polish(self._btn_run)
        self._stat_lbl.setText("就绪")

    def _set_controls_enabled(self, enabled: bool) -> None:
        for control in (
            self._source_edit,
            self._cam_spin,
            self._conf_slider,
            self._reid_chk,
            self._nvr_chk,
        ):
            control.setEnabled(enabled)

    def _on_alert_popup(self, payload: dict) -> None:
        rule_id = payload.get("rule_id", "")
        mute_until = self._muted_rules.get(rule_id, 0)
        if time.time() < mute_until:
            return

        cam_id = payload.get("cam_id", 0)
        frame = self._latest_frames.get(cam_id)
        if frame:
            payload = dict(payload)
            payload["frame"] = frame

        try:
            from yolov8.gui.widgets.alert_popup_window import AlertPopupWindow

            popup = AlertPopupWindow(payload, parent=self)
            popup.exec()
            if popup.is_muted():
                self._muted_rules[rule_id] = time.time() + float(
                    self._config.get("multi_camera.alert_mute_sec")
                )
        except Exception as exc:
            logger.warning("MultiCamPage: popup failed: %s", exc)

    def _on_open_nvr_dir(self) -> None:
        try:
            clips_dir = Path(str(self._config.get("nvr.clip_dir")))
            if not clips_dir.is_absolute():
                from yolov8.utils.common.path import get_path_helper

                clips_dir = get_path_helper()._resolve_path(clips_dir, create=False)
            clips_dir.mkdir(parents=True, exist_ok=True)
            open_path(clips_dir)
        except Exception as exc:
            logger.warning("MultiCamPage: failed to open NVR directory: %s", exc)
            _show_multi_cam_toast(
                f"无法打开目录: {exc}",
                "ERROR",
                "error",
            )


install_multi_cam_page_sections(MultiCamPage)


__all__ = ["MultiCamPage"]
