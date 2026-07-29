#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TrackPage 的辅助线程。"""
from __future__ import annotations

import logging
import time

import cv2

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage
from yolov8.config.config_utils import GUIConfigManager
from yolov8.utils.inference_config import build_inference_params
from yolov8.utils.yolo_family_adapter import load_yolo_family_model

logger = logging.getLogger(__name__)


class _TrackThread(QThread):
    frame_ready = Signal(object)
    stats_updated = Signal(dict)
    status_changed = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        source,
        model_path: str,
        tracker: str,
        conf: float,
        iou: float,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.source = source
        self.model_path = model_path
        self.tracker = tracker
        self.conf = conf
        self.iou = iou
        self._running = False
        self._config = GUIConfigManager()
        self.finished.connect(self._detach_from_parent)

    def stop(self) -> None:
        self._running = False
        self.wait(3000)

    def _detach_from_parent(self) -> None:
        try:
            self.setParent(None)
        except RuntimeError:
            pass

    def run(self) -> None:
        self._running = True
        capture = None
        model = None
        self.status_changed.emit("跟踪中")
        try:
            params = build_inference_params(self._config)
            device = params["device"]
            if device == "auto" or device is None:
                import torch

                device = "cuda:0" if torch.cuda.is_available() else "cpu"
            model, _profile = load_yolo_family_model(self.model_path)

            capture = cv2.VideoCapture(self.source)
            if not capture.isOpened():
                self.error_occurred.emit(f"无法打开视频源: {self.source}")
                return

            fps_timer = time.time()
            fps_counter = 0
            current_fps = 0.0

            from yolov8.core.inference.inference_gateway import InferenceGateway
            gateway = InferenceGateway.instance(self._config)
            device_key = gateway._resolve_device_key(device)
            device_lock = gateway._get_device_lock(device_key)

            while self._running:
                ret, frame = capture.read()
                if not ret:
                    break

                with device_lock:
                    degrade_ratio = gateway.check_memory_breaker(device_key)
                    if degrade_ratio < 1.0:
                        h, w = frame.shape[:2]
                        frame_degraded = cv2.resize(frame, (max(32, int(w * degrade_ratio)), max(32, int(h * degrade_ratio))))
                    else:
                        frame_degraded = frame

                    results = model.track(
                        frame_degraded,
                        tracker=f"{self.tracker}.yaml",
                        conf=self.conf,
                        iou=self.iou,
                        device=device,
                        persist=True,
                        verbose=False,
                    )

                annotated = results[0].plot()

                fps_counter += 1
                elapsed = time.time() - fps_timer
                if elapsed >= 1.0:
                    current_fps = fps_counter / elapsed
                    fps_counter = 0
                    fps_timer = time.time()

                boxes = results[0].boxes
                det_count = len(boxes) if boxes is not None else 0
                track_ids = []
                if boxes is not None and boxes.id is not None:
                    track_ids = boxes.id.tolist()

                self.stats_updated.emit(
                    {
                        "fps": round(current_fps, 1),
                        "count": det_count,
                        "track_ids": track_ids,
                        "tracker": self.tracker,
                    }
                )

                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                height, width, channels = rgb.shape
                image = QImage(
                    rgb.data,
                    width,
                    height,
                    channels * width,
                    QImage.Format.Format_RGB888,
                )
                self.frame_ready.emit(image.copy())

        except Exception as exc:
            logger.error("TrackThread error: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))
        finally:
            if capture is not None:
                try:
                    capture.release()
                except Exception as exc:
                    logger.debug("TrackThread capture cleanup failed: %s", exc)
            if model is not None:
                try:
                    predictor = getattr(model, "predictor", None)
                    if predictor is not None:
                        for attr in ("trackers", "vid_path", "dataset"):
                            if hasattr(predictor, attr):
                                setattr(predictor, attr, None)
                    if hasattr(model, "predictor"):
                        model.predictor = None
                except Exception:
                    logger.debug("TrackThread model cleanup failed", exc_info=True)
            self._running = False
            self.status_changed.emit("已停止")


__all__ = ["_TrackThread"]
