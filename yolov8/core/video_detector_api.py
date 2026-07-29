"""Compatibility imports for the relocated video detector API."""

from yolov8.core.experimental.video_detector_api import (
    detect_video,
    run_video_detection,
)

__all__ = ["detect_video", "run_video_detection"]
