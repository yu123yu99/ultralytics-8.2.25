#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""目标跟踪页面，运行逻辑与 UI 装配分离。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QFileDialog, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.track_page_helpers import _TrackThread
from yolov8.gui.widgets.track_page_sections import install_track_page_sections
from yolov8.gui.widgets.yolo_support_panel import populate_yolo_support_panel
from yolov8.utils.yolo_family_adapter import build_capability_hint, build_model_profile


def _track_page_default_int(key: str) -> int:
    return get_gui_int_default(f"track_page.{key}")


def _track_page_preview(text: object, max_chars_key: str) -> str:
    value = str(text)
    max_chars = max(1, _track_page_default_int(max_chars_key))
    if len(value) <= max_chars:
        return value
    return f"{value[:max_chars]}..."


def _show_track_toast(message: str, level: str, duration_name: str) -> None:
    ToastNotification.show_message(
        message,
        level=level,
        duration_ms=_track_page_default_int(f"toast_{duration_name}_duration_ms"),
    )


class TrackPage(QWidget):
    """带实时视频预览和运行统计的目标跟踪页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._thread: Optional[_TrackThread] = None
        self._last_run_failed = False
        self._build_ui()
        self._refresh_model_capability_state()

    def _resolve_model_path(self) -> str:
        model_path = self._config.get_model_path()
        try:
            from yolov8.utils.common.path import get_path_helper

            return str(get_path_helper()._resolve_path(model_path, create=False))
        except Exception:
            return str(model_path)

    def _refresh_model_capability_state(self) -> None:
        profile = build_model_profile(self._resolve_model_path(), config=self._config)
        self._refresh_support_panel(profile)
        can_track = profile.capability_enabled("track")
        hint = build_capability_hint(profile, "track")
        if hasattr(self, "_btn_run"):
            self._btn_run.setEnabled(can_track)
            self._btn_run.setToolTip("" if can_track else hint)
        if hasattr(self, "_status_lbl") and not (self._thread and self._thread.isRunning()):
            self._status_lbl.setText(
                f"当前模型：{profile.version} / {profile.task_label}" if can_track else hint
            )

    def _refresh_support_panel(self, profile=None) -> None:
        populate_yolo_support_panel(
            getattr(self, "_support_table", None),
            getattr(self, "_support_summary_lbl", None),
            config=self._config,
            current_profile=profile,
            summary_prefix="当前跟踪链已纳入",
        )

    def _on_choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择视频文件",
            "",
            "媒体文件 (*.mp4 *.avi *.mov *.mkv)",
        )
        if path:
            self._source = path
            self._src_label.setText(Path(path).name)

    def _on_use_cam(self) -> None:
        self._source = 0
        self._src_label.setText("摄像头 0")

    def _on_toggle(self) -> None:
        if self._thread and self._thread.isRunning():
            self._stop()
        else:
            self._start()

    def _start(self) -> None:
        model_path = self._resolve_model_path()
        profile = build_model_profile(model_path, config=self._config)
        if not profile.capability_enabled("track"):
            _show_track_toast(build_capability_hint(profile, "track"), "WARN", "warning")
            self._refresh_model_capability_state()
            return

        tracker = self._tracker_combo.currentText()
        conf = self._conf_slider.value() / 100.0
        self._last_run_failed = False

        self._thread = _TrackThread(
            source=self._source,
            model_path=model_path,
            tracker=tracker,
            conf=conf,
            iou=0.45,
            parent=self,
        )
        self._thread.frame_ready.connect(self._on_frame)
        self._thread.stats_updated.connect(self._on_stats)
        self._thread.status_changed.connect(self._status_lbl.setText)
        self._thread.error_occurred.connect(self._on_error)
        self._thread.finished.connect(self._on_finished)
        self._thread.start()

        self._btn_run.setText("停止跟踪")
        self._btn_run.setObjectName("BtnDanger")
        self._btn_run.style().unpolish(self._btn_run)
        self._btn_run.style().polish(self._btn_run)
        self._refresh_model_capability_state()
        _show_track_toast("目标跟踪已开始", "OK", "start")

    def _stop(self) -> None:
        if self._thread:
            self._thread.stop()

    def _on_frame(self, frame: QImage | QPixmap) -> None:
        pixmap = QPixmap.fromImage(frame) if isinstance(frame, QImage) else frame
        if pixmap is None or pixmap.isNull():
            return
        scaled = pixmap.scaled(
            self._video_lbl.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self._video_lbl.setPixmap(scaled)

    def _on_stats(self, stats: dict) -> None:
        self._stat_fps.setText(f"FPS: {stats.get('fps', 0)}")
        self._stat_count.setText(f"检测数: {stats.get('count', 0)}")
        track_ids = stats.get("track_ids", [])[:8]
        self._stat_ids.setText(f"活跃 ID: {track_ids}")
        self._stat_type.setText(f"跟踪器: {stats.get('tracker', '-')}")

    def _on_error(self, msg: str) -> None:
        self._last_run_failed = True
        self._status_lbl.setText(
            f"[错误] {_track_page_preview(msg, 'status_error_preview_max_chars')}"
        )
        _show_track_toast(
            f"跟踪失败: {_track_page_preview(msg, 'toast_error_message_max_chars')}",
            "ERROR",
            "error",
        )
        self._reset_btn()

    def _on_finished(self) -> None:
        thread = self.sender()
        if thread is self._thread:
            self._thread = None
        self._reset_btn()
        self._video_lbl.clear()
        self._video_lbl.setText("等待视频源...")
        if not self._last_run_failed:
            _show_track_toast("目标跟踪已停止", "INFO", "info")

    def _reset_btn(self) -> None:
        self._btn_run.setText("开始跟踪")
        self._btn_run.setObjectName("BtnPrimary")
        self._btn_run.style().unpolish(self._btn_run)
        self._btn_run.style().polish(self._btn_run)


install_track_page_sections(TrackPage)


__all__ = ["TrackPage"]
