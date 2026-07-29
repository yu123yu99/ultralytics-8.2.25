"""Compatibility imports for relocated video stream handlers."""

from yolov8.core.experimental.video_detector_stream import (
    QueuedVideoStreamHandler,
    VideoStreamHandler,
)

__all__ = ["QueuedVideoStreamHandler", "VideoStreamHandler"]
