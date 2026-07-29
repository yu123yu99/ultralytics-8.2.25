# -*- coding: utf-8 -*-
"""Compatibility shim for relocated twin_websocket_streamer module."""

from yolov8.apps.twin_websocket_streamer import (
    CameraCalibration,
    Projector3D,
    StreamerConfig,
    TwinWebSocketStreamer,
)

__all__ = [
    "TwinWebSocketStreamer",
    "StreamerConfig",
    "CameraCalibration",
    "Projector3D",
]
