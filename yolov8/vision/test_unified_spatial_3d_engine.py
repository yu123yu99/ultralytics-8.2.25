#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for UnifiedSpatial3DEngine and distortion correction."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from yolov8.vision.unified_spatial_3d_engine import UnifiedSpatial3DEngine
from yolov8.vision.depth_utils import pixel_to_3d


class _Config(dict):
    def get(self, key, default=None):
        return super().get(key, default)


def test_pixel_to_3d_with_distortion():
    # 构造带有显著畸变系数的内参
    cfg = _Config({
        "vision.camera.fx": 100.0,
        "vision.camera.fy": 100.0,
        "vision.camera.cx": 50.0,
        "vision.camera.cy": 50.0,
        "vision.camera.distortion": [0.1, -0.05, 0.001, 0.002, 0.0]  # k1, k2, p1, p2, k3
    })
    
    # 未去畸变的坐标点
    pos_no_dist = pixel_to_3d(60, 70, 2.0, _Config({
        "vision.camera.fx": 100.0,
        "vision.camera.fy": 100.0,
        "vision.camera.cx": 50.0,
        "vision.camera.cy": 50.0,
        "vision.camera.distortion": []
    }))
    
    # 去畸变后的坐标点
    pos_with_dist = pixel_to_3d(60, 70, 2.0, cfg)
    
    # 验证去畸变使得反投影坐标发生改变，且依然是有穷浮点数
    assert pos_no_dist != pos_with_dist
    assert np.isfinite(pos_with_dist["x_m"])
    assert np.isfinite(pos_with_dist["y_m"])
    assert pos_with_dist["z_m"] == 2.0


def test_unified_spatial_3d_engine_fallback(monkeypatch):
    # 配置未开启双目
    cfg = _Config({
        "vision.stereo.enable": False,
        "vision.camera.fx": 100.0,
        "vision.camera.fy": 100.0,
        "vision.camera.cx": 50.0,
        "vision.camera.cy": 50.0,
        "vision.depth.output_scale": 1.0,
    })
    
    monkeypatch.setattr(
        "yolov8.vision.depth_learning.depth_estimator.DepthEstimator.load",
        lambda self: None
    )
    monkeypatch.setattr(
        "yolov8.vision.depth_learning.depth_estimator.DepthEstimator.estimate",
        lambda self, img: np.ones(img.shape[:2], dtype=np.float32) * 5.0
    )
    
    engine = UnifiedSpatial3DEngine(cfg)
    
    # 模拟 2D 检测框
    detections = [{"bbox": [10.0, 10.0, 30.0, 30.0], "class_name": "person"}]
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    
    res = engine.process_frames(img, detections_2d=detections)
    
    # 检查是否自适应回退到单目，并丰富了 3D 数据
    assert len(res) == 1
    assert "position_3d" in res[0]
    assert res[0]["position_3d"]["z_m"] == 5.0  # 单目深度 map 反算值为 5m
