#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""地图融合页面，运行逻辑与 UI 装配分离。"""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QFileDialog, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.map_fusion_page_helpers import _MapCanvas
from yolov8.gui.widgets.map_fusion_page_sections import (
    install_map_fusion_page_sections,
)
from yolov8.gui.widgets.toast_notification import ToastNotification

logger = logging.getLogger(__name__)


class MapFusionPage(QWidget):
    """用于多摄像头俯视可视化的 CAD 楼层地图融合页面。"""

    _MapCanvas = _MapCanvas

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        from yolov8.core.map_fusion_engine import MapFusionEngine

        self._engine = MapFusionEngine()
        self._pending_cam_id = 0
        self._build_ui()
        self._setup_timer()

    def _setup_timer(self) -> None:
        self._timer = QTimer(self)
        self._timer.setInterval(300)
        self._timer.timeout.connect(self._refresh_targets)
        self._timer.start()

    def _on_import_map(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择楼层地图图片",
            "",
            "图片文件 (*.png *.jpg *.jpeg *.bmp);;所有文件 (*)",
        )
        if path and self._canvas.load_map(path):
            ToastNotification.show_message(
                f"地图已导入: {Path(path).name}",
                level="OK",
            )
        elif path:
            ToastNotification.show_message("无法加载该图片", level="ERROR")

    def _on_camera_placed(self, nx: float, ny: float) -> None:
        from yolov8.core.map_fusion_engine import CameraConfig

        cam_id = self._cam_id_spin.value()
        config = CameraConfig(
            cam_id=cam_id,
            map_x=nx,
            map_y=ny,
            fov_h=self._fov_spin.value(),
            heading=self._heading_spin.value(),
            range_radius=self._radius_spin.value(),
            label=f"CAM{cam_id}",
        )
        self._engine.set_camera(config)
        self._place_btn.setChecked(False)
        self._canvas.set_cameras(self._engine.get_cameras())
        self._update_cam_list()
        ToastNotification.show_message(
            f"摄像头 {cam_id} 已放置在 ({nx:.2f}, {ny:.2f})",
            level="OK",
        )
        self._cam_id_spin.setValue(cam_id + 1)

    def _on_clear_cameras(self) -> None:
        for camera in self._engine.get_cameras():
            self._engine.remove_camera(camera.cam_id)
        self._canvas.set_cameras([])
        self._update_cam_list()

    def _update_cam_list(self) -> None:
        cameras = self._engine.get_cameras()
        if not cameras:
            self._cam_list_lbl.setText("尚未配置摄像头")
            return

        lines = [
            f"C{camera.cam_id}: ({camera.map_x:.2f}, {camera.map_y:.2f}) | "
            f"朝向={camera.heading:.0f} 度 | FOV={camera.fov_h:.0f} 度"
            for camera in cameras
        ]
        self._cam_list_lbl.setText("\n".join(lines))

    def _refresh_targets(self) -> None:
        targets = self._engine.get_targets()
        self._canvas.set_targets(targets)
        self._status_lbl.setText(
            f"活跃目标: {len(targets)} | 摄像头: {len(self._engine.get_cameras())}"
        )

    def feed_detections(self, cam_id: int, detections: list) -> None:
        """接收外部摄像头管线的检测结果，并转发给地图融合引擎。"""
        try:
            self._engine.update_detections(cam_id, detections)
        except Exception as exc:
            logger.debug("[MapFusion] feed_detections failed: %s", exc)


    def closeEvent(self, event) -> None:
        timer = getattr(self, "_timer", None)
        if timer is not None:
            timer.stop()
        super().closeEvent(event)


install_map_fusion_page_sections(MapFusionPage)


__all__ = ["MapFusionPage"]
