#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helpers for MultiCamPage."""
from __future__ import annotations

import logging
import time

import cv2
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

logger = logging.getLogger(__name__)


class _MultiCamThread(QThread):
    """Background thread for multi-camera inference and event aggregation."""

    frame_ready = Signal(int, QImage)
    stats_updated = Signal(dict)
    reid_event = Signal(int, int, str, int)
    error_occurred = Signal(str)

    def __init__(
        self,
        model_path: str,
        cam_count: int,
        conf: float,
        enable_reid: bool = True,
        enable_nvr: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.model_path = model_path
        self.cam_count = cam_count
        self.conf = conf
        self.enable_reid = enable_reid
        self.enable_nvr = enable_nvr
        self._running = False
        self._show_frames = True
        self._reid_engine = None
        self._nvr = None

    def set_show_frames(self, visible: bool) -> None:
        self._show_frames = visible

    def stop(self) -> None:
        self._running = False

    def run(self) -> None:
        self._running = True
        caps = []
        nvr_started = False
        try:
            from ultralytics import YOLO
            import torch

            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            model = YOLO(self.model_path)

            if self.enable_reid:
                from yolov8.core.reid_tracker import CrossCameraReID

                self._reid_engine = CrossCameraReID()
                self._reid_engine.register_callback(
                    lambda cf, ct, cls, gid: self.reid_event.emit(cf, ct, cls, gid)
                )

            from yolov8.core.alert_rule_engine import AlertRuleEngine

            self._alert_engine = AlertRuleEngine()
            self._alert_engine.load_rules()

            if self.enable_nvr:
                from yolov8.core.nvr_clipper import NVRClipper

                self._nvr = NVRClipper.instance()
                if self._nvr:
                    self._nvr.start()
                    nvr_started = True
                    logger.info("[MultiCamThread] NVR clipper started")

            caps = [cv2.VideoCapture(index) for index in range(self.cam_count)]
            fps_timer = time.time()
            fps_counter = 0
            total_dets = 0
            local_track_id = 0

            while self._running:
                for cam_id, cap in enumerate(caps):
                    if not cap.isOpened():
                        continue
                    ret, frame = cap.read()
                    if not ret:
                        continue

                    results = model(frame, conf=self.conf, device=device, verbose=False)
                    boxes = results[0].boxes
                    n_det = len(boxes) if boxes else 0
                    total_dets += n_det

                    if self._nvr and cam_id == 0:
                        self._nvr.push_frame(frame)

                    if boxes is not None and n_det > 0:
                        detections = []
                        for box in boxes:
                            cls_id = int(box.cls[0])
                            cls_name = results[0].names.get(cls_id, f"cls{cls_id}")
                            conf = float(box.conf[0])
                            bbox = box.xyxyn[0].tolist()
                            detections.append(
                                {
                                    "class_name": cls_name,
                                    "conf": conf,
                                    "bbox": bbox,
                                }
                            )

                        events = self._alert_engine.evaluate(detections, cam_id=cam_id)
                        if events:
                            from yolov8.core.alert_popup_bridge import AlertPopupBridge

                            for event in events:
                                AlertPopupBridge.instance().trigger(
                                    {
                                        "rule_id": event.rule_id,
                                        "rule_name": event.rule_name,
                                        "cam_id": event.cam_id,
                                        "timestamp": event.triggered_at,
                                        "matched_classes": event.matched_classes,
                                    }
                                )
                                if self._nvr:
                                    self._nvr.trigger_clip(
                                        alert_db_id=None,
                                        rule_id=event.rule_id,
                                        rule_name=event.rule_name,
                                        triggered_at=event.triggered_at,
                                    )

                    if self._reid_engine and boxes is not None:
                        for box in boxes:
                            bbox = tuple(int(value) for value in box.xyxy[0].tolist())
                            cls_id = int(box.cls[0])
                            cls_name = results[0].names.get(cls_id, f"cls{cls_id}")
                            local_track_id += 1
                            self._reid_engine.update(
                                cam_id=cam_id,
                                local_track_id=local_track_id % 10000,
                                class_name=cls_name,
                                bbox=bbox,
                                frame=frame,
                            )

                    if self._show_frames:
                        annotated = results[0].plot()
                        if self._reid_engine:
                            groups = self._reid_engine.get_cross_camera_groups()
                            if groups:
                                cv2.putText(
                                    annotated,
                                    f"Cross-cam groups: {len(groups)}",
                                    (8, annotated.shape[0] - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5,
                                    (0, 255, 180),
                                    1,
                                    cv2.LINE_AA,
                                )
                        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                        h, w, ch = rgb.shape
                        image = QImage(
                            rgb.data,
                            w,
                            h,
                            ch * w,
                            QImage.Format.Format_RGB888,
                        ).copy()
                        self.frame_ready.emit(cam_id, image)

                fps_counter += 1
                elapsed = time.time() - fps_timer
                if elapsed >= 1.0:
                    current_fps = fps_counter / elapsed
                    fps_counter = 0
                    fps_timer = time.time()
                    cross_groups = (
                        len(self._reid_engine.get_cross_camera_groups())
                        if self._reid_engine
                        else 0
                    )
                    self.stats_updated.emit(
                        {
                            "fps": round(current_fps, 1),
                            "total_dets": total_dets,
                            "cam_count": self.cam_count,
                            "cross_groups": cross_groups,
                        }
                    )
                    total_dets = 0

        except Exception as exc:
            logger.error("MultiCamThread error: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))
        finally:
            self._running = False
            for cap in caps:
                try:
                    cap.release()
                except Exception as exc:
                    logger.debug("MultiCamThread failed to release camera: %s", exc)
            if nvr_started and self._nvr is not None:
                stop = getattr(self._nvr, "stop", None)
                if callable(stop):
                    try:
                        stop()
                    except Exception as exc:
                        logger.debug("MultiCamThread failed to stop NVR clipper: %s", exc)


__all__ = ["_MultiCamThread"]
