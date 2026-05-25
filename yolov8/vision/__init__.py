#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 Vision Module
视觉算法模块 - 双目3D测距与全息雷达

包含:
- 双目深度估计
- 相机标定
- 3D全息雷达
- 深度图处理工具
"""

from .stereo_depth import StereoDepthEstimator
from .camera_calibration import CameraCalibrator
from .holographic_radar import HolographicRadar
from .depth_utils import (
    pixel_to_3d,
    enrich_detections_with_3d,
)

__all__ = [
    'StereoDepthEstimator',
    'CameraCalibrator',
    'HolographicRadar',
    'pixel_to_3d',
    'enrich_detections_with_3d',
]
