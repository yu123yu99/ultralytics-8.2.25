#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/gui/widgets/calibration_page.py - 双目/单目相机棋盘格交互标定面板
"""
from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QMessageBox, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.calibration_page_helpers import _CalibThread, _CaptureThread
from yolov8.gui.widgets.calibration_page_sections import (
    install_calibration_page_sections,
)
from yolov8.gui.widgets.gui_defaults import get_gui_float_default, get_gui_int_default

logger = logging.getLogger(__name__)


class CalibrationPage(QWidget):
    """双目/单目相机棋盘格交互标定面板。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._capture_thread: Optional[_CaptureThread] = None
        self._calib_thread: Optional[_CalibThread] = None

        self._board_w = get_gui_int_default("calibration.board_width")
        self._board_h = get_gui_int_default("calibration.board_height")
        self._square_size = get_gui_float_default("calibration.square_size_mm")

        self._obj_points: List[np.ndarray] = []
        self._img_points: List[np.ndarray] = []
        self._image_size: Optional[Tuple[int, int]] = None

        self._target_frames = get_gui_int_default("calibration.target_frames")
        self._calib_result_K = None
        self._calib_result_dist = None

        self._setup_ui()

    def _set_status(self, text: str, object_name: str = "MutedText") -> None:
        self._status_lbl.setText(text)
        self._status_lbl.setStyleSheet("")
        self._status_lbl.setObjectName(object_name)
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)

    def _on_start(self) -> None:
        self._board_w = self._board_w_sb.value()
        self._board_h = self._board_h_sb.value()
        self._square_size = self._sq_size_sb.value()
        self._target_frames = self._target_sb.value()
        self._progress_bar.setMaximum(self._target_frames)

        self._capture_thread = _CaptureThread(
            self._cam_idx.value(),
            self._board_w,
            self._board_h,
            parent=self,
        )
        self._capture_thread.frame_ready.connect(self._on_frame)
        self._capture_thread.status_update.connect(self._on_status)
        self._capture_thread.start()

        self._btn_start.setEnabled(False)
        self._btn_stop.setEnabled(True)
        self._set_status(
            "正在打开摄像头并采集棋盘格图像，请将棋盘格置于镜头前并保持不同角度。",
            "StatusWarningLabel",
        )

    def _on_stop(self) -> None:
        if self._capture_thread and self._capture_thread.isRunning():
            self._capture_thread.stop()
            self._capture_thread = None

        self._btn_start.setEnabled(True)
        self._btn_stop.setEnabled(False)
        count = len(self._obj_points)
        if count >= get_gui_int_default("calibration.min_frames_to_calibrate"):
            self._btn_calib.setEnabled(True)
            self._set_status(
                f"已停止采集，共获得 {count} 张有效标定图像，可以开始计算标定。",
                "StatusSuccessLabel",
            )
        else:
            recommended_frames = get_gui_int_default("calibration.recommended_frames")
            self._set_status(
                f"当前仅采集 {count} 张有效标定图像，建议至少采集 {recommended_frames} 张后再计算。",
                "StatusWarningLabel",
            )

    def _on_frame(self, frame: np.ndarray, found: bool, corners) -> None:
        display = frame.copy()
        if found and corners is not None:
            cv2.drawChessboardCorners(
                display, (self._board_w, self._board_h), corners, found
            )
            if len(self._obj_points) < self._target_frames:
                obj_p = np.zeros((self._board_w * self._board_h, 3), dtype=np.float32)
                obj_p[:, :2] = (
                    np.mgrid[0 : self._board_w, 0 : self._board_h]
                    .T.reshape(-1, 2)
                    * self._square_size
                )
                self._obj_points.append(obj_p)
                self._img_points.append(corners)
                height, width = frame.shape[:2]
                self._image_size = (width, height)
                count = len(self._obj_points)
                self._progress_bar.setValue(count)
                self._progress_lbl.setText(
                    f"已采集 {count} / {self._target_frames} 张有效标定图像"
                )
                if count >= self._target_frames:
                    self._btn_calib.setEnabled(True)
                    self._set_status("采集完成，可以开始计算标定。", "StatusSuccessLabel")
                    self._on_stop()

        self._show_frame(display)

    def _show_frame(self, frame: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        image = QImage(
            rgb.data, width, height, channels * width, QImage.Format.Format_RGB888
        )
        pixmap = QPixmap.fromImage(image).scaled(
            self._preview_lbl.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._preview_lbl.setPixmap(pixmap)

    def _on_status(self, msg: str) -> None:
        self._set_status(msg, "MutedText")

    def _on_calibrate(self) -> None:
        if not self._obj_points or not self._image_size:
            QMessageBox.warning(self, "无法标定", "请先采集有效棋盘格图像。")
            return

        self._set_status("正在计算相机内参，请稍候...", "StatusWarningLabel")
        self._btn_calib.setEnabled(False)

        self._calib_thread = _CalibThread(
            self._obj_points, self._img_points, self._image_size, parent=self
        )
        self._calib_thread.finished.connect(self._on_calib_done)
        self._calib_thread.start()

    def _on_calib_done(
        self, rms: float, matrix: Optional[np.ndarray], dist: Optional[np.ndarray], msg: str
    ) -> None:
        self._btn_calib.setEnabled(True)

        if matrix is None:
            self._set_status(msg, "StatusErrorLabel")
            self._result_text.setPlainText(msg)
            return

        self._set_status(msg, "StatusSuccessLabel")

        self._calib_result_K = matrix
        self._calib_result_dist = dist

        fx = matrix[0, 0]
        fy = matrix[1, 1]
        cx = matrix[0, 2]
        cy = matrix[1, 2]
        dist_values = [] if dist is None else np.round(dist.flatten(), 5).tolist()

        result = (
            f"=== 相机标定结果 ===\n"
            f"RMS 重投影误差: {rms:.4f} px\n\n"
            f"相机内参矩阵 K:\n"
            f"  fx = {fx:.3f}  fy = {fy:.3f}\n"
            f"  cx = {cx:.3f}  cy = {cy:.3f}\n\n"
            f"畸变系数 dist:\n"
            f"  {dist_values}\n\n"
            f"图像尺寸: {self._image_size[0]} x {self._image_size[1]}\n"
            f"有效采集帧数: {len(self._obj_points)}"
        )
        self._result_text.setPlainText(result)
        self._btn_save.setEnabled(True)

    def _on_save(self) -> None:
        if self._calib_result_K is None:
            return

        matrix = self._calib_result_K
        dist = self._calib_result_dist

        try:
            config = GUIConfigManager()
            dist_values = [] if dist is None else [
                float(round(value, 6)) for value in dist.flatten().tolist()
            ]
            config.set("vision.camera.fx", float(round(matrix[0, 0], 4)))
            config.set("vision.camera.fy", float(round(matrix[1, 1], 4)))
            config.set("vision.camera.cx", float(round(matrix[0, 2], 4)))
            config.set("vision.camera.cy", float(round(matrix[1, 2], 4)))
            config.set("vision.camera.dist", dist_values)
            config.save()
            cfg_path = str(config.config_path)

            QMessageBox.information(
                self,
                "保存成功",
                f"相机内参已写入: {cfg_path}\n\n"
                f"  fx={matrix[0,0]:.2f}  fy={matrix[1,1]:.2f}\n"
                f"  cx={matrix[0,2]:.2f}  cy={matrix[1,2]:.2f}",
            )
            self._set_status(
                "相机内参已保存到 config.yaml。请重启或重新加载配置后生效。",
                "StatusSuccessLabel",
            )
        except Exception as exc:
            self._set_status(f"保存失败: {exc}", "StatusErrorLabel")
            QMessageBox.critical(self, "保存失败", str(exc))

    def _on_reset(self) -> None:
        self._obj_points.clear()
        self._img_points.clear()
        self._image_size = None
        self._calib_result_K = None
        self._calib_result_dist = None
        self._progress_bar.setValue(0)
        self._progress_lbl.setText(
            f"已采集 0 / {self._target_frames} 张有效标定图像"
        )
        self._result_text.clear()
        self._btn_calib.setEnabled(False)
        self._btn_save.setEnabled(False)
        self._set_status("已重置标定状态，请重新开始预览。", "MutedText")

    def closeEvent(self, event) -> None:
        if self._capture_thread and self._capture_thread.isRunning():
            self._capture_thread.stop()
        super().closeEvent(event)


install_calibration_page_sections(CalibrationPage)


__all__ = ["CalibrationPage"]
