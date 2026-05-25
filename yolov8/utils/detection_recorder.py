#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Detection result persistence facade."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from yolov8.utils.detection_recorder_export import DetectionRecorderExportMixin
from yolov8.utils.detection_recorder_query import DetectionRecorderQueryMixin
from yolov8.utils.detection_recorder_storage import DetectionRecorderStorageMixin
from yolov8.utils.detection_recorder_write import DetectionRecorderWriteMixin


class DetectionRecorder(
    DetectionRecorderStorageMixin,
    DetectionRecorderWriteMixin,
    DetectionRecorderQueryMixin,
    DetectionRecorderExportMixin,
):
    """Persist detection results to SQLite and provide query/export helpers."""

    def __init__(self, db_path: Optional[str] = None, config_manager=None):
        self.config = config_manager
        self.logger = logging.getLogger(__name__)

        if db_path is None:
            if config_manager:
                db_path = config_manager.get("paths.temp", default="temp")
            else:
                db_path = os.environ.get("YOLO_DETECTION_RECORDER_DIR", "temp")

            Path(db_path).mkdir(parents=True, exist_ok=True)
            db_path = Path(db_path) / "detections.db"

        self.db_path = str(db_path)
        self._connection_pool = []
        self._max_pool_size = int(os.environ.get("YOLO_DETECTION_RECORDER_POOL_SIZE", "5") or 5)
        self._init_database()


def create_recorder(config_manager=None, db_path: Optional[str] = None) -> DetectionRecorder:
    return DetectionRecorder(db_path=db_path, config_manager=config_manager)


__all__ = ["DetectionRecorder", "create_recorder"]
