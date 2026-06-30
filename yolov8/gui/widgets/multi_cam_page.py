#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多路摄像头检测页面。"""
from __future__ import annotations

import logging
import time
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QApplication, QLabel, QSizePolicy, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.utils.open_path import open_path
from yolov8.gui.widgets.multi_cam_page_helpers import _MultiCamThread
from yolov8.gui.widgets.multi_cam_page_sections import install_multi_cam_page_sections
from yolov8.gui.widgets.toast_notification import ToastNotification

logger = logging.getLogger(__name__)


class MultiCamPage(QWidget):
    """最多支持四路摄像头流的同步检测页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._thread: Optional[_MultiCamThread] = None
        self._displays: list[QLabel] = []
        self._latest_frames: dict[int, QPixmap] = {}
        self._muted_rules: dict[str, float] = {}
        self._build_ui()
        self._register_popup_bridge()

        app = QApplication.instance()
        if app:
            app.aboutToQuit.connect(self._cleanup_threads_on_exit)

    def _cleanup_threads_on_exit(self) -> None:
        if self._thread and self._thread.isRunning():
            logger.info("MultiCamPage: waiting for inference thread to exit safely...")
            self._thread.stop()
            self._thread.wait(2000)

    def _register_popup_bridge(self) -> None:
        try:
            from yolov8.core.alert_popup_bridge import AlertPopupBridge

            AlertPopupBridge.instance().alert_triggered.connect(self._on_alert_popup)
        except Exception as exc:
            logger.debug("MultiCamPage: failed to register popup bridge: %s", exc)

    def _rebuild_grid(self, count: int) -> None:
        for label in self._displays:
            self._grid_layout.removeWidget(label)
            label.deleteLater()
        self._displays.clear()

        positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
        for index in range(count):
            label = QLabel(f"摄像头 {index} | 等待中...")
            label.setObjectName("VideoDisplay")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
            )
            row, col = positions[index]
            self._grid_layout.addWidget(label, row, col)
            self._displays.append(label)

    def _on_cam_count_changed(self, count: int) -> None:
        if not (self._thread and self._thread.isRunning()):
            self._rebuild_grid(count)

    def _on_toggle(self) -> None:
        if self._thread and self._thread.isRunning():
            self._thread.stop()
        else:
            self._start()

    def _cleanup_thread(self) -> None:
        self._thread = None

    def _start(self) -> None:
        count = self._cam_spin.value()
        self._rebuild_grid(count)

        model_path = self._config.get_model_path()
        try:
            from yolov8.utils.common.path import get_path_helper

            model_path = str(get_path_helper()._resolve_path(model_path, create=False))
        except Exception as exc:
            logger.warning(
                "MultiCamPage: failed to resolve model path, using config raw value: %s",
                exc,
            )

        conf = self._conf_slider.value() / 100.0
        enable_reid = self._reid_chk.isChecked()
        enable_nvr = self._nvr_chk.isChecked()
        self._thread = _MultiCamThread(
            model_path,
            count,
            conf,
            enable_reid=enable_reid,
            enable_nvr=enable_nvr,
            parent=None,
        )
        self._thread.frame_ready.connect(self._on_frame)
        self._thread.stats_updated.connect(self._on_stats)
        self._thread.reid_event.connect(self._on_reid_event)
        self._thread.error_occurred.connect(self._on_error)
        self._thread.finished.connect(self._on_finished)
        self._thread.finished.connect(self._cleanup_thread)
        self._thread.start()

        self._btn_run.setText("停止")
        self._btn_run.setObjectName("BtnDanger")
        self._btn_run.style().unpolish(self._btn_run)
        self._btn_run.style().polish(self._btn_run)
        self._stat_lbl.setText("运行中...")
        ToastNotification.show_message(
            f"已启动 {count} 路摄像头流",
            level="OK",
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
        self._fps_lbl.setText(f"FPS: {stats['fps']}")
        self._det_lbl.setText(f"每秒检测数: {stats['total_dets']}")
        cross_groups = stats.get("cross_groups", 0)
        if hasattr(self, "_cross_lbl"):
            self._cross_lbl.setText(f"跨摄像头分组: {cross_groups}")

    def _on_reid_event(
        self,
        cam_from: int,
        cam_to: int,
        class_name: str,
        gid: int,
    ) -> None:
        import datetime

        ts = datetime.datetime.now().strftime("%H:%M:%S")
        self._reid_log.append(
            f'<span style="color:#6B7280">[{ts}]</span> '
            f'<span style="color:#00E5FF; font-weight:bold">跨摄像头匹配</span> '
            f'摄像头<span style="color:#F59E0B">{cam_from}</span> -> '
            f'摄像头<span style="color:#10B981">{cam_to}</span> '
            f'<span style="color:#E2E8F0">{class_name}</span> '
            f'<span style="color:#7C3AED">GID={gid}</span>'
        )
        scrollbar = self._reid_log.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _on_error(self, msg: str) -> None:
        self._stat_lbl.setText(f"[错误] {msg[:60]}")
        ToastNotification.show_message(
            f"多摄像头检测错误: {msg[:40]}",
            level="ERROR",
        )
        self._reset_btn()

    def _on_finished(self) -> None:
        self._reset_btn()
        for label in self._displays:
            label.clear()
            label.setText("已停止")
        ToastNotification.show_message("多摄像头检测已停止", level="INFO")

    def _reset_btn(self) -> None:
        self._btn_run.setText("开始")
        self._btn_run.setObjectName("BtnPrimary")
        self._btn_run.style().unpolish(self._btn_run)
        self._btn_run.style().polish(self._btn_run)
        self._stat_lbl.setText("就绪")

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
                self._muted_rules[rule_id] = time.time() + 300
        except Exception as exc:
            logger.warning("MultiCamPage: popup failed: %s", exc)

    def _on_open_nvr_dir(self) -> None:
        try:
            from yolov8.core.nvr_clipper import NVRClipper

            clips_dir = NVRClipper.instance().clips_dir
            clips_dir.mkdir(parents=True, exist_ok=True)
            open_path(clips_dir)
        except Exception as exc:
            logger.warning("MultiCamPage: failed to open NVR directory: %s", exc)
            ToastNotification.show_message(
                f"无法打开目录: {exc}",
                level="ERROR",
            )


install_multi_cam_page_sections(MultiCamPage)


__all__ = ["MultiCamPage"]
