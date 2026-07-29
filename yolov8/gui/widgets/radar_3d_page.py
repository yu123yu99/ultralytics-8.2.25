#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
三维数字孪生全息雷达看板 (Radar3DPage)
由 GUI 智能体维护 — 严禁修改 vision/ 底层深度估计核心

功能：
  - 接入 vision/depth_learning/depth_estimator.py 进行实时单目深度估计
  - 接入 vision/depth_utils.py 做 2D→3D 坐标反投影
  - 接入 vision/holographic_radar.py 渲染俯视雷达图
  - 左侧：对齐的深度伪彩图（每帧颜色渐变可视化）
  - 右侧：全息俯视雷达（同心圆距离网格 + 发光目标点）
  - 上方：相机内参配置面板（fx/fy/cx/cy/最大距离/视场角）
  - 完全异步处理，GUI 主线程零阻塞
"""
# Helper widgets remain visible here for split-page compatibility checks.
# ruff: noqa: F401
from __future__ import annotations

import logging
import time
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QFileDialog,
    QWidget,
)
from yolov8.gui.widgets.radar_3d_page_helpers import (
    _Depth3DThread,
    _ImageCanvas,
    _SimThread,
    _VideoPlaybackThread,
)
from yolov8.gui.widgets.radar_3d_page_sections import (
    install_radar_3d_page_sections,
)

logger = logging.getLogger(__name__)

# ── 设计令牌 ─────────────────────────────────────────────────────────────────
_BG_PRIMARY   = "#0A0E1A"
_BG_CARD      = "#0F1629"
_BG_SURFACE   = "#131B2E"
_BORDER       = "#1A2035"
_CYAN         = "#00E5FF"
_TEXT_PRIMARY = "#E2E8F0"
_TEXT_MUTED   = "#6B7280"
_TEXT_DIM     = "#374151"
_SUCCESS      = "#10B981"
_WARN         = "#F59E0B"
_ERROR        = "#EF4444"
_VIOLET       = "#8B5CF6"
_NEON         = "#39FF14"


# ── 主页面 ───────────────────────────────────────────────────────────────────

class Radar3DPage(QWidget):
    """三维数字孪生全息雷达看板。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._sim_thread: Optional[_SimThread] = None
        self._video_thread: Optional[_VideoPlaybackThread] = None
        self._proc_thread: Optional[_Depth3DThread] = None
        self._sim_mode = True
        self._cfg_proxy = _DummyCfg()

        # 1. 持久化 DepthEstimator, Radar3DTracker & HolographicRadar 实例
        from yolov8.vision.depth_learning.depth_estimator import DepthEstimator
        from yolov8.vision.radar_filter import Radar3DTracker
        from yolov8.vision.holographic_radar import HolographicRadar
        self._estimator = DepthEstimator(self._cfg_proxy)
        self._tracker = Radar3DTracker(self._cfg_proxy)
        self._radar = HolographicRadar(self._cfg_proxy)

        # 2. 持久化并启动多模态报警联动控制器及手势消音引擎
        from yolov8.core.radar_alarm_controller import RadarAlarmController
        from yolov8.plugins.gesture_engine import GestureEngine
        from PySide6.QtCore import QCoreApplication
        
        self._alarm_controller = RadarAlarmController.instance(self._cfg_proxy)
        self._gesture_engine = None
        
        if self._cfg_proxy.get("plugins.gesture.enabled", False):
            try:
                self._gesture_engine = GestureEngine(self._cfg_proxy)
                self._gesture_engine.gesture_detected.connect(self._alarm_controller.handle_gesture)
                self._gesture_engine.start()
                logger.info("[Radar3DPage] 已拉起手势识别线程并建立消音联动")
            except Exception as e:
                logger.warning(f"[Radar3DPage] 启动手势守卫失败: {e}")
                
        QCoreApplication.instance().aboutToQuit.connect(self._cleanup_resources)

        # 3. 冷却控制时间戳
        self._clock = time.monotonic
        self._last_alert_time = 0.0

        # 4. 初始化视觉黑匣子回溯录影系统
        try:
            from yolov8.utils.vision.vision_blackbox import VisionBlackbox
            bb_capacity = self._cfg_proxy.get("blackbox.capacity", 300)
            bb_dir = self._cfg_proxy.get("blackbox.output_dir", "runs/blackbox_records")
            bb_max_files = self._cfg_proxy.get("blackbox.max_files", 50)
            bb_max_size_mb = self._cfg_proxy.get("blackbox.max_size_mb", 500.0)
            self._blackbox = VisionBlackbox(
                capacity=bb_capacity,
                output_dir=bb_dir,
                max_files=bb_max_files,
                max_size_mb=bb_max_size_mb
            )
        except Exception as e:
            logger.warning(f"视觉黑匣子初始化失败: {e}")
            self._blackbox = None

        self._setup_ui()
        QTimer.singleShot(300, self._start_sim)

    def _cleanup_resources(self) -> None:
        if hasattr(self, "_gesture_engine") and self._gesture_engine:
            try:
                self._gesture_engine.stop()
            except Exception as exc:
                logger.warning("Gesture engine cleanup failed: %s", exc)

    # ------------------------------------------------------------------
    # 仿真模式
    # ------------------------------------------------------------------

    def _start_sim(self) -> None:
        self._sim_thread = _SimThread(radar=self._radar, parent=self)
        self._sim_thread.radar_rendered.connect(self._radar_canvas.set_frame)
        self._sim_thread.depth_rendered.connect(self._depth_canvas.set_frame)
        self._sim_thread.detections_3d.connect(self._on_dets_3d)
        self._sim_thread.start()
        self._mode_lbl.setText("● 仿真演示模式")
        self._mode_lbl.setStyleSheet(f"color: {_WARN}; font-size: 11px; font-weight: 600;")

    def _stop_sources(self) -> None:
        if self._sim_thread and self._sim_thread.isRunning():
            self._sim_thread.stop()
            self._sim_thread = None
        if self._video_thread and self._video_thread.isRunning():
            self._video_thread.stop()
            self._video_thread = None

    def _on_toggle_mode(self) -> None:
        if self._sim_mode:
            self._stop_sources()
            self._sim_mode = False
            self._mode_lbl.setText("● 实景处理模式（需相机内参）")
            self._mode_lbl.setStyleSheet(f"color: {_SUCCESS}; font-size: 11px; font-weight: 600;")
            # 清空残留的仿真画面
            self._depth_canvas.clear("单目深度图")
            self._radar_canvas.clear("全息俯视雷达")
            self._det_lbl.setText("3D 检测信息：等待数据…")
        else:
            self._stop_sources()
            self._sim_mode = True
            self._start_sim()

    def _on_load_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频文件", "",
            "视频文件 (*.mp4 *.avi *.mov *.mkv *.jpg *.png)"
        )
        if not path:
            return
        self._stop_sources()
        self._sim_mode = False
        self._mode_lbl.setText(f"● 实景: {path.split('/')[-1]}")
        self._mode_lbl.setStyleSheet(f"color: {_SUCCESS}; font-size: 11px; font-weight: 600;")

        path_lower = path.lower()
        if path_lower.endswith(('.mp4', '.avi', '.mov', '.mkv')):
            # 如果是视频文件，启动播放循环线程
            self._video_thread = _VideoPlaybackThread(path, parent=self)
            self._video_thread.frame_ready.connect(lambda f: self._run_pipeline(f, []))
            self._video_thread.start()
        else:
            # 如果是图片，处理单帧（使用 fromfile 兼容中文字符路径）
            frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), -1)
            if frame is not None:
                self._run_pipeline(frame, [])

    def _run_pipeline(self, frame: np.ndarray, detections: list) -> None:
        # 在运行处理管道前，将实时帧存入视觉黑匣子环形缓冲区
        if hasattr(self, "_blackbox") and self._blackbox:
            self._blackbox.record_frame(frame)

        # 引入 Stride 抽帧降采样，降低高吞吐视频流下的 CPU 计算和渲染开销
        stride = int(self._cfg_proxy.get("vision.radar_3d.frame_stride", 1))
        if not hasattr(self, "_frame_count"):
            self._frame_count = 0
        self._frame_count += 1
        if self._frame_count % stride != 0:
            return

        if self._proc_thread and self._proc_thread.isRunning():
            return
        self._proc_thread = _Depth3DThread(
            frame=frame,
            detections=detections,
            cfg=self._cfg_proxy,
            estimator=self._estimator,
            tracker=self._tracker,
            radar=self._radar,
            parent=self
        )
        self._proc_thread.depth_rendered.connect(self._depth_canvas.set_frame)
        self._proc_thread.radar_rendered.connect(self._radar_canvas.set_frame)
        self._proc_thread.detections_3d.connect(self._on_dets_3d)
        self._proc_thread.error_occurred.connect(
            lambda e: self._det_lbl.setText(f"❌ 处理失败: {e}")
        )
        self._proc_thread.start()

    def _on_dets_3d(self, dets: list) -> None:
        if not dets:
            self._det_lbl.setText("3D 检测信息：未检测到目标")
            self._radar_canvas.set_alert_active(False)
            if hasattr(self, "_opengl_widget") and self._opengl_widget:
                self._opengl_widget.radar_view.clear_targets()
            return

        # 1. 3D 越界报警与多模态手势语音控制器联动
        self._alarm_controller.update_detections_3d(dets)

        triggered_alert = False
        nearest_z = float("inf")
        nearest_class = ""
        alert_distance = self._alarm_controller.warning_dist_m

        for d in dets:
            if d.get("is_interpolated"):
                continue
            pos = d.get("position_3d", {})
            z_m = pos.get("z_m", 0.0)
            if 0.0 < z_m <= alert_distance and d.get("class_name") in self._alarm_controller.warning_classes:
                if z_m < nearest_z:
                    nearest_z = z_m
                    nearest_class = d.get("class_name", "未知目标")
                triggered_alert = True

        # 触发视觉黑匣子异常事件存档
        if triggered_alert:
            if hasattr(self, "_blackbox") and self._blackbox:
                self._blackbox.trigger_save(reason=f"danger_{nearest_class}_near")
                logger.info(f"[Radar3DPage Alert] 发现越界危险源 {nearest_class}，触发黑匣子存档")

        # 2. UI 渲染检测信息文本
        lines = []
        for d in dets[:6]:
            pos = d.get("position_3d", {})
            lines.append(
                f"  {d.get('class_name','?')}  "
                f"X={pos.get('x_m',0):.2f}m  "
                f"Y={pos.get('y_m',0):.2f}m  "
                f"Z={pos.get('z_m',0):.2f}m  "
                f"置信度={d.get('conf',0):.0%}"
                f"{' (插值)' if d.get('is_interpolated') else ''}"
            )
        self._det_lbl.setText("3D 目标坐标:\n" + "\n".join(lines))
        self._radar_canvas.set_alert_active(triggered_alert)

        if hasattr(self, "_opengl_widget") and self._opengl_widget:
            self._opengl_widget.radar_view.clear_targets()
            for d in dets:
                pos = d.get("position_3d", {})
                x_val = pos.get("x_m", 0.0)
                y_val = pos.get("y_m", 0.0)
                z_val = pos.get("z_m", 0.0)
                self._opengl_widget.add_target(x_val, y_val, z_val, d.get("class_name", ""))

    def _apply_params(self) -> None:
        new_params = {
            "vision.camera.fx": self._fx.value(),
            "vision.camera.fy": self._fy.value(),
            "vision.camera.cx": self._cx.value(),
            "vision.camera.cy": self._cy.value(),
            "vision.camera.height_m": self._height.value(),
            "vision.camera.pitch_degrees": self._pitch.value(),
            "vision.camera.yaw_degrees": self._yaw.value(),
            "vision.radar.max_distance_m": self._max_dist.value(),
            "vision.radar.fov_degrees": self._fov.value(),
            "vision.radar.grid_size": self._grid_sz.value(),
            "vision.radar.canvas_w": 500,
            "vision.radar.canvas_h": 500,
            "vision.depth.model": self._depth_mdl.currentText().split()[0],
            "vision.depth.device": "cpu",
            "vision.depth.output_scale": 1.0,
        }
        self._cfg_proxy.update(new_params)

        # 全局同步与持久化回写 config.yaml 配置文件，防止重启丢失
        try:
            from yolov8.utils.common.env_config import config as global_config
            for k, v in new_params.items():
                global_config.set(k, v)
            if global_config.save():
                logger.info("[Radar3DPage] 3D 相机与雷达标定参数已成功持久化写入 config.yaml。")
            else:
                logger.warning("[Radar3DPage] 3D 标定参数写入 config.yaml 失败。")
        except Exception as e:
            logger.warning(f"[Radar3DPage] 无法完成全局配置的持久化写入: {e}")

    # ------------------------------------------------------------------
    # 供主控台推流接口（供 home 页实时推理帧接入）
    # ------------------------------------------------------------------

    def push_frame_and_detections(self, frame: np.ndarray, detections: list) -> None:
        """主控台推理完成后可调用此方法，将帧数据实时送入 3D 流水线。"""
        if not self._sim_mode:
            self._run_pipeline(frame, detections)

    def _on_view_mode_changed(self, index: int) -> None:
        """切换 2D / 3D 雷达视图。"""
        if hasattr(self, "_radar_stack") and self._radar_stack:
            self._radar_stack.setCurrentIndex(index)

    def closeEvent(self, event) -> None:
        self._stop_sources()
        if hasattr(self, '_proc_thread') and self._proc_thread and self._proc_thread.isRunning():
            self._proc_thread.wait(2000)
        if hasattr(self, "_opengl_widget") and self._opengl_widget:
            if hasattr(self._opengl_widget, "timer") and self._opengl_widget.timer:
                self._opengl_widget.timer.stop()
        super().closeEvent(event)


# ── 轻量 Config 代理（无 ConfigManager 依赖时兜底）──────────────────────────

class _DummyCfg:
    def __init__(self) -> None:
        try:
            from yolov8.utils.common.env_config import config as global_config
            self._data = {
                "vision.camera.fx": global_config.get("vision.camera.fx", 640.0),
                "vision.camera.fy": global_config.get("vision.camera.fy", 640.0),
                "vision.camera.cx": global_config.get("vision.camera.cx", 320.0),
                "vision.camera.cy": global_config.get("vision.camera.cy", 240.0),
                "vision.camera.height_m": global_config.get("vision.camera.height_m", 1.5),
                "vision.camera.pitch_degrees": global_config.get("vision.camera.pitch_degrees", 15.0),
                "vision.camera.yaw_degrees": global_config.get("vision.camera.yaw_degrees", 0.0),
                "vision.radar.max_distance_m": global_config.get("vision.radar.max_distance_m", 50.0),
                "vision.radar.fov_degrees": global_config.get("vision.radar.fov_degrees", 120.0),
                "vision.radar.grid_size": global_config.get("vision.radar.grid_size", 10.0),
                "vision.radar.canvas_w": global_config.get("vision.radar.canvas_w", 500),
                "vision.radar.canvas_h": global_config.get("vision.radar.canvas_h", 500),
                "vision.depth.model": global_config.get("vision.depth.model", "midas"),
                "vision.depth.device": global_config.get("vision.depth.device", "cpu"),
                "vision.depth.output_scale": global_config.get("vision.depth.output_scale", 1.0),
                "vision.radar.filter_dt": global_config.get("vision.radar.filter_dt", 0.033),
                "vision.radar.process_noise": global_config.get("vision.radar.process_noise", 0.1),
                "vision.radar.measurement_noise": global_config.get("vision.radar.measurement_noise", 0.3),
                "vision.radar.measurement_depth_coeff": global_config.get(
                    "vision.radar.measurement_depth_coeff"
                ),
                "vision.radar.max_track_age": global_config.get("vision.radar.max_track_age", 10),
                "vision.radar.assoc_dist_m": global_config.get("vision.radar.assoc_dist_m", 2.0),
                "vision.radar.alert_distance_m": global_config.get("vision.radar.alert_distance_m", 3.0),
                "vision.radar.alert_cooldown_sec": global_config.get("vision.radar.alert_cooldown_sec", 5.0),
                "blackbox.capacity": global_config.get("blackbox.capacity", 300),
                "blackbox.output_dir": global_config.get("blackbox.output_dir", "runs/blackbox_records"),
                "blackbox.max_files": global_config.get("blackbox.max_files", 50),
                "blackbox.max_size_mb": global_config.get("blackbox.max_size_mb", 500.0),
                "vision.radar.radar_bg_color_bgr": global_config.get("vision.radar.radar_bg_color_bgr", [26, 16, 10]),
                "vision.radar.grid_color_bgr": global_config.get("vision.radar.grid_color_bgr", [70, 80, 0]),
                "vision.radar.safe_color_bgr": global_config.get("vision.radar.safe_color_bgr", [200, 255, 0]),
                "vision.radar.danger_color_bgr": global_config.get("vision.radar.danger_color_bgr", [80, 30, 255]),
                "vision.radar.radial_grid_degrees": global_config.get("vision.radar.radial_grid_degrees", 15),
                "vision.radar.afterglow_max_frames": global_config.get("vision.radar.afterglow_max_frames", 10),
                "vision.radar.afterglow_alpha_decay": global_config.get("vision.radar.afterglow_alpha_decay", 0.7),
                "vision.radar.ripple_max_radius_m": global_config.get("vision.radar.ripple_max_radius_m", 5.0),
                "vision.radar.ripple_speed_m_per_sec": global_config.get("vision.radar.ripple_speed_m_per_sec", 15.0),

                # 3D OpenGL雷达特有参数
                "vision.radar_3d.frame_stride": global_config.get("vision.radar_3d.frame_stride", 1),
                "vision.radar_3d.max_particles": global_config.get("vision.radar_3d.max_particles", 1000),
                "vision.radar_3d.particle_lifetime_sec": global_config.get("vision.radar_3d.particle_lifetime_sec", 1.2),
                "vision.radar_3d.particle_size": global_config.get("vision.radar_3d.particle_size", 5.0),
                "vision.radar_3d.safe_particle_color": global_config.get("vision.radar_3d.safe_particle_color", [0.0, 1.0, 0.8, 0.8]),
                "vision.radar_3d.danger_particle_color": global_config.get("vision.radar_3d.danger_particle_color", [1.0, 0.1, 0.2, 0.9]),
                "vision.radar_3d.trail_particle_color": global_config.get("vision.radar_3d.trail_particle_color", [0.0, 0.5, 1.0, 0.6]),
                "vision.radar_3d.scan_particle_color": global_config.get("vision.radar_3d.scan_particle_color", [0.0, 1.0, 0.0, 0.5]),
                "vision.radar_3d.max_range_m": global_config.get("vision.radar_3d.max_range_m", 20.0),
                "vision.radar_3d.grid_size_m": global_config.get("vision.radar_3d.grid_size_m", 5.0),
                "vision.radar_3d.num_rings": global_config.get("vision.radar_3d.num_rings", 4),
                "vision.radar_3d.grid_color": global_config.get("vision.radar_3d.grid_color", [0.2, 0.2, 0.3, 0.5]),
                "vision.radar_3d.ring_color": global_config.get("vision.radar_3d.ring_color", [0.0, 1.0, 0.8, 0.3]),
                "vision.radar_3d.scan_plane_color": global_config.get("vision.radar_3d.scan_plane_color", [0.0, 1.0, 0.8, 0.1]),
                "vision.radar_3d.scan_line_color": global_config.get("vision.radar_3d.scan_line_color", [0.0, 1.0, 0.8, 0.8]),
                "vision.radar_3d.scan_speed_deg": global_config.get("vision.radar_3d.scan_speed_deg", 2.0),
                "vision.radar_3d.scan_width_deg": global_config.get("vision.radar_3d.scan_width_deg", 30.0),
                "vision.radar_3d.box_size_m": global_config.get("vision.radar_3d.box_size_m", 0.8),
                "vision.radar_3d.box_line_width": global_config.get("vision.radar_3d.box_line_width", 2.0),
                "vision.radar_3d.box_point_size": global_config.get("vision.radar_3d.box_point_size", 8.0),
                "vision.radar_3d.target_vertical_line_alpha": global_config.get("vision.radar_3d.target_vertical_line_alpha", 0.4),

                "vision.radar_3d.camera.init_position": global_config.get("vision.radar_3d.camera.init_position", [0.0, -30.0, 20.0]),
                "vision.radar_3d.camera.init_target": global_config.get("vision.radar_3d.camera.init_target", [0.0, 0.0, 0.0]),
                "vision.radar_3d.camera.init_up": global_config.get("vision.radar_3d.camera.init_up", [0.0, 0.0, 1.0]),
                "vision.radar_3d.camera.init_azimuth": global_config.get("vision.radar_3d.camera.init_azimuth", 0.0),
                "vision.radar_3d.camera.init_elevation": global_config.get("vision.radar_3d.camera.init_elevation", 30.0),
                "vision.radar_3d.camera.init_distance": global_config.get("vision.radar_3d.camera.init_distance", 30.0),
                "vision.radar_3d.camera.fov": global_config.get("vision.radar_3d.camera.fov", 45.0),
                "vision.radar_3d.camera.near_clip": global_config.get("vision.radar_3d.camera.near_clip", 0.1),
                "vision.radar_3d.camera.far_clip": global_config.get("vision.radar_3d.camera.far_clip", 100.0),
                "vision.radar_3d.camera.min_distance": global_config.get("vision.radar_3d.camera.min_distance", 5.0),
                "vision.radar_3d.camera.max_distance": global_config.get("vision.radar_3d.camera.max_distance", 100.0),
                "vision.radar_3d.camera.min_elevation": global_config.get("vision.radar_3d.camera.min_elevation", -89.0),
                "vision.radar_3d.camera.max_elevation": global_config.get("vision.radar_3d.camera.max_elevation", 89.0),
                "vision.radar_3d.camera.rotate_sensitivity": global_config.get("vision.radar_3d.camera.rotate_sensitivity", 0.5),
                "vision.radar_3d.camera.pan_sensitivity": global_config.get("vision.radar_3d.camera.pan_sensitivity", 0.05),
                "vision.radar_3d.camera.zoom_sensitivity": global_config.get("vision.radar_3d.camera.zoom_sensitivity", 0.1),
                "vision.radar_3d.camera.preset_top": global_config.get("vision.radar_3d.camera.preset_top", [0.0, 89.0]),
                "vision.radar_3d.camera.preset_front": global_config.get("vision.radar_3d.camera.preset_front", [0.0, 0.0]),
                "vision.radar_3d.camera.preset_side": global_config.get("vision.radar_3d.camera.preset_side", [90.0, 0.0]),
                "vision.radar_3d.camera.preset_isometric": global_config.get("vision.radar_3d.camera.preset_isometric", [45.0, 35.264]),
            }
        except Exception:
            self._data = {
                "vision.camera.fx": 640.0,
                "vision.camera.fy": 640.0,
                "vision.camera.cx": 320.0,
                "vision.camera.cy": 240.0,
                "vision.camera.height_m": 1.5,
                "vision.camera.pitch_degrees": 15.0,
                "vision.camera.yaw_degrees": 0.0,
                "vision.radar.max_distance_m": 50.0,
                "vision.radar.fov_degrees": 120.0,
                "vision.radar.grid_size": 10.0,
                "vision.radar.canvas_w": 500,
                "vision.radar.canvas_h": 500,
                "vision.depth.model": "midas",
                "vision.depth.device": "cpu",
                "vision.depth.output_scale": 1.0,
                "vision.radar.filter_dt": 0.033,
                "vision.radar.process_noise": 0.1,
                "vision.radar.measurement_noise": 0.3,
                "vision.radar.max_track_age": 10,
                "vision.radar.assoc_dist_m": 2.0,
                "vision.radar.alert_distance_m": 3.0,
                "vision.radar.alert_cooldown_sec": 5.0,
                "blackbox.capacity": 300,
                "blackbox.output_dir": "runs/blackbox_records",
                "blackbox.max_files": 50,
                "blackbox.max_size_mb": 500.0,
                "vision.radar.radar_bg_color_bgr": [26, 16, 10],
                "vision.radar.grid_color_bgr": [70, 80, 0],
                "vision.radar.safe_color_bgr": [200, 255, 0],
                "vision.radar.danger_color_bgr": [80, 30, 255],
                "vision.radar.radial_grid_degrees": 15,
                "vision.radar.afterglow_max_frames": 10,
                "vision.radar.afterglow_alpha_decay": 0.7,
                "vision.radar.ripple_max_radius_m": 5.0,
                "vision.radar.ripple_speed_m_per_sec": 15.0,

                # 3D OpenGL雷达默认参数
                "vision.radar_3d.frame_stride": 1,
                "vision.radar_3d.max_particles": 1000,
                "vision.radar_3d.particle_lifetime_sec": 1.2,
                "vision.radar_3d.particle_size": 5.0,
                "vision.radar_3d.safe_particle_color": [0.0, 1.0, 0.8, 0.8],
                "vision.radar_3d.danger_particle_color": [1.0, 0.1, 0.2, 0.9],
                "vision.radar_3d.trail_particle_color": [0.0, 0.5, 1.0, 0.6],
                "vision.radar_3d.scan_particle_color": [0.0, 1.0, 0.0, 0.5],
                "vision.radar_3d.max_range_m": 20.0,
                "vision.radar_3d.grid_size_m": 5.0,
                "vision.radar_3d.num_rings": 4,
                "vision.radar_3d.grid_color": [0.2, 0.2, 0.3, 0.5],
                "vision.radar_3d.ring_color": [0.0, 1.0, 0.8, 0.3],
                "vision.radar_3d.scan_plane_color": [0.0, 1.0, 0.8, 0.1],
                "vision.radar_3d.scan_line_color": [0.0, 1.0, 0.8, 0.8],
                "vision.radar_3d.scan_speed_deg": 2.0,
                "vision.radar_3d.scan_width_deg": 30.0,
                "vision.radar_3d.box_size_m": 0.8,
                "vision.radar_3d.box_line_width": 2.0,
                "vision.radar_3d.box_point_size": 8.0,
                "vision.radar_3d.target_vertical_line_alpha": 0.4,

                "vision.radar_3d.camera.init_position": [0.0, -30.0, 20.0],
                "vision.radar_3d.camera.init_target": [0.0, 0.0, 0.0],
                "vision.radar_3d.camera.init_up": [0.0, 0.0, 1.0],
                "vision.radar_3d.camera.init_azimuth": 0.0,
                "vision.radar_3d.camera.init_elevation": 30.0,
                "vision.radar_3d.camera.init_distance": 30.0,
                "vision.radar_3d.camera.fov": 45.0,
                "vision.radar_3d.camera.near_clip": 0.1,
                "vision.radar_3d.camera.far_clip": 100.0,
                "vision.radar_3d.camera.min_distance": 5.0,
                "vision.radar_3d.camera.max_distance": 100.0,
                "vision.radar_3d.camera.min_elevation": -89.0,
                "vision.radar_3d.camera.max_elevation": 89.0,
                "vision.radar_3d.camera.rotate_sensitivity": 0.5,
                "vision.radar_3d.camera.pan_sensitivity": 0.05,
                "vision.radar_3d.camera.zoom_sensitivity": 0.1,
                "vision.radar_3d.camera.preset_top": [0.0, 89.0],
                "vision.radar_3d.camera.preset_front": [0.0, 0.0],
                "vision.radar_3d.camera.preset_side": [90.0, 0.0],
                "vision.radar_3d.camera.preset_isometric": [45.0, 35.264],
            }

    def get(self, key, default=None):
        val = self._data.get(key)
        return val if val is not None else default

    def update(self, d: dict) -> None:
        self._data.update(d)


install_radar_3d_page_sections(Radar3DPage)


__all__ = ["Radar3DPage"]
