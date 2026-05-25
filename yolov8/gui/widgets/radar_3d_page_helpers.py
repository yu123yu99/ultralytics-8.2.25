#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helper threads/widgets extracted from Radar3DPage."""
from __future__ import annotations

import logging

import cv2
import numpy as np
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QFrame, QLabel, QSizePolicy, QVBoxLayout

logger = logging.getLogger(__name__)

_BG_PRIMARY = "#0A0E1A"
_TEXT_DIM = "#374151"


class _Depth3DThread(QThread):
    """对单帧图像执行深度估计 + 3D 反投影 + 雷达渲染。"""

    depth_rendered = Signal(np.ndarray)
    radar_rendered = Signal(np.ndarray)
    detections_3d = Signal(list)
    error_occurred = Signal(str)

    def __init__(self, frame: np.ndarray, detections: list, cfg, estimator, tracker, radar, parent=None):
        super().__init__(parent)
        self._frame = frame
        self._detections = detections
        self._cfg = cfg
        self._estimator = estimator
        self._tracker = tracker
        self._radar = radar

    def run(self) -> None:
        try:
            from yolov8.vision.depth_utils import enrich_detections_with_3d
            from yolov8.vision.holographic_radar import HolographicRadar

            # 1. 深度估计 (双目 vs 单目)
            if self._cfg.get("vision.stereo.enable", False):
                h, w, _ = self._frame.shape
                # 工业双目通常为左右图像拼接，将其平分切出左右视图
                left_img = self._frame[:, :w//2]
                right_img = self._frame[:, w//2:]

                from yolov8.utils.position_3d_estimator import StereoDepthEstimator
                baseline = float(self._cfg.get("vision.stereo.baseline_mm", 60.0))
                focal = float(self._cfg.get("vision.camera.fx", 718.856))

                stereo_est = StereoDepthEstimator(baseline_mm=baseline, focal_length_px=focal)
                depth_map = stereo_est.compute_depth(left_img, right_img)
                # 重新校正深度图大小匹配左图
                depth_map = cv2.resize(depth_map, (w//2, h), interpolation=cv2.INTER_NEAREST)
                self._frame = left_img
            else:
                depth_map = self._estimator.estimate(self._frame)

            depth_norm = cv2.normalize(
                depth_map, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U
            )
            colored = cv2.applyColorMap(depth_norm, cv2.COLORMAP_TURBO)
            self.depth_rendered.emit(colored)

            # 2. 2D 目标投影到 3D 坐标系
            dets_3d = enrich_detections_with_3d(
                self._detections, depth_map, self._cfg
            )

            # 3. 对 3D 目标坐标做时空卡尔曼平滑滤波和生命周期管理
            smooth_dets = self._tracker.update(dets_3d)
            self.detections_3d.emit(smooth_dets)

            # 4. 对平滑后的 3D 目标进行全息雷达渲染
            radar_img = self._radar.render(smooth_dets)
            self.radar_rendered.emit(radar_img)
        except Exception as exc:
            logger.error("[Radar3DPage] 推理流水线失败: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))


class _SimThread(QThread):
    """生成模拟雷达帧，供无摄像头展示使用。"""

    radar_rendered = Signal(np.ndarray)
    depth_rendered = Signal(np.ndarray)
    detections_3d = Signal(list)

    def __init__(self, radar, parent=None) -> None:
        super().__init__(parent)
        self._radar = radar
        self._running = True
        self._t = 0.0

    def run(self) -> None:
        while self._running:
            sim_dets = self._gen_sim_detections()
            self.detections_3d.emit(sim_dets)
            radar_img = self._radar.render(sim_dets)
            self.radar_rendered.emit(radar_img)
            self.depth_rendered.emit(self._gen_sim_depth())
            self.msleep(100)
            self._t += 0.1

    def stop(self) -> None:
        self._running = False
        self.quit()
        self.wait(2000)

    def _gen_sim_detections(self) -> list:
        import math
        # 目标1：Person，靠近并越界
        z1 = 8.0 + 6.0 * math.cos(self._t * 0.3)
        x1 = 4.0 * math.sin(self._t * 0.4)

        # 目标2：Forklift，安全区域
        z2 = 25.0 + 3.0 * math.sin(self._t * 0.2)
        x2 = -6.0 + 1.5 * math.cos(self._t * 0.3)

        # 目标3：Vehicle，远距离
        z3 = 38.0 + 5.0 * math.cos(self._t * 0.15)
        x3 = 12.0 * math.sin(self._t * 0.25)

        return [
            {
                "track_id": 1,
                "class_name": "Person",
                "position_3d": {"x_m": x1, "y_m": 0.0, "z_m": z1},
                "conf": 0.92
            },
            {
                "track_id": 2,
                "class_name": "Forklift",
                "position_3d": {"x_m": x2, "y_m": 0.0, "z_m": z2},
                "conf": 0.88
            },
            {
                "track_id": 3,
                "class_name": "Vehicle",
                "position_3d": {"x_m": x3, "y_m": 0.0, "z_m": z3},
                "conf": 0.95
            }
        ]

    def _gen_sim_depth(self) -> np.ndarray:
        height, width = 360, 640
        y_grid, x_grid = np.mgrid[0:height, 0:width].astype(np.float32)
        depth = (
            np.sin(x_grid / 60 + self._t * 0.5) * 40
            + np.cos(y_grid / 80 + self._t * 0.3) * 30
            + 128
        )
        depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        return cv2.applyColorMap(depth_norm, cv2.COLORMAP_TURBO)


class _VideoPlaybackThread(QThread):
    """循环读取本地视频帧。"""

    frame_ready = Signal(np.ndarray)

    def __init__(self, path: str, parent=None) -> None:
        super().__init__(parent)
        self.path = path
        self._running = True

    def run(self) -> None:
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            return
        fps = cap.get(cv2.CAP_PROP_FPS)
        delay = int(1000 / fps) if fps > 0 else 33
        while self._running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            self.frame_ready.emit(frame)
            self.msleep(delay)
        cap.release()

    def stop(self) -> None:
        self._running = False
        self.quit()
        self.wait(1000)


class _ImageCanvas(QFrame):
    def __init__(self, title: str, border_color: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("ImageCanvas")
        self._base_border_color = border_color
        self.setStyleSheet(
            f"""
            QFrame#ImageCanvas {{
                background: {_BG_PRIMARY};
                border: 1px solid {border_color}44;
                border-radius: 10px;
            }}
        """
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._lbl = QLabel()
        self._lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._lbl.setStyleSheet(
            f"color: {_TEXT_DIM}; font-size: 13px; background: transparent;"
        )
        self._lbl.setText(f"{title}\n\n等待数据…")
        layout.addWidget(self._lbl, 1)

        bar = QLabel(f" {title}")
        bar.setFixedHeight(22)
        bar.setStyleSheet(
            f"background: {border_color}22; color: {border_color}; "
            f"font-size: 10px; border-top: 1px solid {border_color}44; padding: 0 8px;"
        )
        layout.addWidget(bar)

        # 警报闪烁状态与定时器
        from PySide6.QtCore import QTimer
        self._alert_active = False
        self._alert_timer = QTimer(self)
        self._alert_timer.setInterval(30)
        self._alert_timer.timeout.connect(self._on_alert_tick)
        self._alert_tick_count = 0
        self._alert_alpha = 0

    def set_alert_active(self, active: bool) -> None:
        if self._alert_active == active:
            return
        self._alert_active = active
        if active:
            self._alert_timer.start()
        else:
            self._alert_timer.stop()
            self._alert_alpha = 0
            self.update()

    def _on_alert_tick(self) -> None:
        import math
        self._alert_tick_count += 1
        self._alert_alpha = int(140 + 90 * math.sin(self._alert_tick_count * 0.15))
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self._alert_active and self._alert_alpha > 0:
            from PySide6.QtGui import QPainter, QPen, QColor
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)

            # 使用霓虹红 #FF1E50 (R=255, G=30, B=80) 绘制发光边框
            # 绘制 3 层以达到渐变发光感
            # 最外层
            painter.setPen(QPen(QColor(255, 30, 80, int(self._alert_alpha * 0.25)), 4))
            painter.drawRoundedRect(self.rect().adjusted(2, 2, -2, -2), 10, 10)
            # 中间层
            painter.setPen(QPen(QColor(255, 30, 80, int(self._alert_alpha * 0.55)), 2))
            painter.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 10, 10)
            # 最内层
            painter.setPen(QPen(QColor(255, 30, 80, self._alert_alpha), 1))
            painter.drawRoundedRect(self.rect(), 10, 10)

    def set_frame(self, frame: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        image = QImage(
            rgb.data, width, height, channels * width, QImage.Format.Format_RGB888
        )
        pixmap = QPixmap.fromImage(image).scaled(
            self._lbl.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._lbl.setPixmap(pixmap)

    def clear(self, title: str) -> None:
        self._lbl.clear()
        self._lbl.setText(f"{title}\n\n等待实景数据接入…")


__all__ = ["_Depth3DThread", "_ImageCanvas", "_SimThread", "_VideoPlaybackThread"]
