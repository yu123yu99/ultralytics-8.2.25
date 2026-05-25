#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""相机标定页面的后台线程辅助模块。"""
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal


class _CaptureThread(QThread):
    """持续读取摄像头帧，并在后台检测棋盘角点。"""

    frame_ready = Signal(np.ndarray, bool, object)
    status_update = Signal(str)

    def __init__(
        self,
        cam_index: int,
        board_w: int,
        board_h: int,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.cam_index = cam_index
        self.board_w = board_w
        self.board_h = board_h
        self._running = True

    def run(self) -> None:
        cap = cv2.VideoCapture(self.cam_index)
        if not cap.isOpened():
            self.status_update.emit(f"无法打开摄像头: {self.cam_index}")
            return

        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001,
        )

        while self._running:
            ret, frame = cap.read()
            if not ret:
                self.msleep(100)
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(
                gray,
                (self.board_w, self.board_h),
                cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
            )

            if found:
                corners_sub = cv2.cornerSubPix(
                    gray, corners, (11, 11), (-1, -1), criteria
                )
            else:
                corners_sub = corners

            self.frame_ready.emit(frame.copy(), found, corners_sub if found else None)
            self.msleep(33)

        cap.release()

    def stop(self) -> None:
        self._running = False
        self.quit()
        self.wait(2000)


class _CalibThread(QThread):
    """在后台执行 cv2.calibrateCamera，避免主线程卡顿。"""

    finished = Signal(float, object, object, str)

    def __init__(
        self,
        obj_points: list,
        img_points: list,
        image_size: Tuple[int, int],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._obj = obj_points
        self._img = img_points
        self._sz = image_size

    def run(self) -> None:
        try:
            rms, matrix, dist, _, _ = cv2.calibrateCamera(
                self._obj, self._img, self._sz, None, None
            )
            msg = (
                f"标定完成，RMS 重投影误差 = {rms:.4f} px\n"
                "参考标准：RMS < 1.0 表示较好，< 2.0 可接受。"
            )
            self.finished.emit(float(rms), matrix, dist, msg)
        except Exception as exc:
            self.finished.emit(-1.0, None, None, f"标定失败: {exc}")


__all__ = ["_CalibThread", "_CaptureThread"]
