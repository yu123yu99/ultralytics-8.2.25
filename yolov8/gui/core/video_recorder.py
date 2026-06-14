#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
推理视频录制器 (VideoRecorder)

将推理帧实时写成 MP4 文件（OpenCV VideoWriter），
支持在推理过程中随时开始/停止录制，不重启推理线程。
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime
from pathlib import Path
from queue import Queue, Empty

import cv2
import numpy as np
from PySide6.QtCore  import QObject, Signal
from PySide6.QtGui   import QImage, QPixmap

from yolov8.config.config_utils import GUIConfigManager
from yolov8.utils.common.path   import get_path_helper

logger = logging.getLogger(__name__)


class VideoRecorder(QObject):
    """
    推理帧录制器（独立写入线程，不阻塞 UI）。

    Signals:
        recording_started (str):  录制开始，携带文件路径。
        recording_stopped (str):  录制结束，携带文件路径。
        error_occurred    (str):  录制出错。
    """

    recording_started = Signal(str)
    recording_stopped = Signal(str)
    error_occurred    = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config    = GUIConfigManager()
        self._recording = False
        self._writer: cv2.VideoWriter | None = None
        self._queue: Queue[np.ndarray | None] = Queue(maxsize=64)
        self._thread: threading.Thread | None = None
        self._out_path: Path | None = None

    # ------------------------------------------------------------------
    # 公有 API
    # ------------------------------------------------------------------

    @property
    def is_recording(self) -> bool:
        return self._recording

    def start_recording(self, fps: float = 25.0, width: int = 1280, height: int = 720) -> None:
        """开始录制。需要在推理线程启动后调用。"""
        if self._recording:
            return

        out_dir = get_path_helper().get_video_output_dir(create=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._out_path = out_dir / f"inference_{ts}.mp4"

        fourcc = cv2.VideoWriter.fourcc(*"mp4v")
        try:
            self._writer = cv2.VideoWriter(str(self._out_path), fourcc, fps, (width, height))
            if not self._writer.isOpened():
                self._writer.release()
                self._writer = None
                self.error_occurred.emit(f"VideoWriter 无法打开: {self._out_path}")
                return
        except Exception as exc:
            if self._writer:
                self._writer.release()
                self._writer = None
            self.error_occurred.emit(f"VideoWriter 初始化异常: {exc}")
            logger.error("VideoRecorder: VideoWriter 创建失败: %s", exc)
            return

        self._recording = True
        self._thread = threading.Thread(target=self._write_loop, daemon=True, name="VideoWriteThread")
        self._thread.start()
        self.recording_started.emit(str(self._out_path))
        logger.info("VideoRecorder: 开始录制 → %s", self._out_path)

    def stop_recording(self) -> None:
        """停止录制并刷新写入缓冲区。"""
        if not self._recording:
            return
        self._recording = False
        self._queue.put(None)  # 哨兵，终止写入线程
        if self._thread:
            self._thread.join(timeout=5)
        if self._writer:
            self._writer.release()
            self._writer = None
        if self._out_path:
            self.recording_stopped.emit(str(self._out_path))
            logger.info("VideoRecorder: 录制完成 → %s", self._out_path)

    def feed_pixmap(self, frame: QImage | QPixmap) -> None:
        """
        将 QPixmap 传入录制队列（作为 VideoThread.frame_ready 的槽）。
        非录制状态下直接丢弃帧。
        """
        if not self._recording or self._queue.full():
            return
        img = self._frame_to_ndarray(frame)
        if img is not None:
            self._queue.put_nowait(img)

    # ------------------------------------------------------------------
    # 私有帧写入线程
    # ------------------------------------------------------------------

    def _write_loop(self) -> None:
        while True:
            try:
                frame = self._queue.get(timeout=2.0)
            except Empty:
                if not self._recording:
                    break
                continue
            if frame is None:
                break
            if self._writer:
                self._writer.write(frame)

    @staticmethod
    def _frame_to_ndarray(frame: QImage | QPixmap) -> np.ndarray | None:
        """将 QPixmap 转换为 BGR ndarray（OpenCV 格式）。"""
        try:
            image = frame.toImage() if isinstance(frame, QPixmap) else frame
            image = image.convertToFormat(QImage.Format.Format_RGB888)
            ptr   = image.bits()
            arr   = np.frombuffer(ptr, dtype=np.uint8).reshape(
                image.height(), image.width(), 3
            ).copy()
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        except Exception as exc:
            logger.debug("Pixmap 转换失败: %s", exc)
            return None
