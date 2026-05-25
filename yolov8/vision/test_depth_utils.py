#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from yolov8.vision.depth_learning.depth_estimator import DepthEstimator
from yolov8.vision.depth_utils import enrich_detections_with_3d, pixel_to_3d


class _Config(dict):
    def get(self, key, default=None):
        return super().get(key, default)


class _FakeEstimator:
    def __init__(self, depth_info):
        self.depth_info = depth_info
        self.calls = []

    def get_depth_at_bbox(self, depth_map, bbox):
        self.calls.append(list(bbox))
        return self.depth_info


def _camera_cfg(**overrides):
    cfg = _Config(
        {
            "vision.camera.fx": 100.0,
            "vision.camera.fy": 100.0,
            "vision.camera.cx": 0.0,
            "vision.camera.cy": 0.0,
            "vision.camera.height_m": 0.0,
            "vision.camera.pitch_degrees": 0.0,
            "vision.camera.yaw_degrees": 0.0,
        }
    )
    cfg.update(overrides)
    return cfg


def test_pixel_to_3d_accepts_zero_principal_point():
    pos = pixel_to_3d(10, 20, 2.0, _camera_cfg())

    assert pos == {"x_m": 0.2, "y_m": 0.4, "z_m": 2.0}


def test_pixel_to_3d_rejects_invalid_depth_values():
    cfg = _camera_cfg()

    for bad_depth in (np.nan, np.inf, -1.0, 0.0):
        assert pixel_to_3d(10, 20, bad_depth, cfg) == {
            "x_m": 0.0,
            "y_m": 0.0,
            "z_m": 0.0,
        }


def test_depth_at_bbox_sorts_clamps_and_ignores_invalid_depths():
    estimator = DepthEstimator(_Config({"vision.depth.output_scale": 2.0}))
    depth_map = np.array(
        [
            [0.0, np.nan, 1.0, 2.0],
            [np.inf, 3.0, 0.0, 4.0],
            [5.0, 6.0, -1.0, 7.0],
            [8.0, 9.0, 10.0, 11.0],
        ],
        dtype=np.float32,
    )

    stats = estimator.get_depth_at_bbox(depth_map, [3.6, 2.5, -1.0, -1.0])

    assert stats == {"min_depth": 2.0, "max_depth": 14.0, "mean_depth": 8.0}


def test_depth_at_bbox_returns_empty_stats_for_invalid_regions():
    estimator = DepthEstimator(_Config({"vision.depth.output_scale": 1.0}))
    depth_map = np.ones((4, 4), dtype=np.float32)
    empty_stats = {"min_depth": 0.0, "max_depth": 0.0, "mean_depth": 0.0}

    assert estimator.get_depth_at_bbox(depth_map, [np.nan, 0, 1, 1]) == empty_stats
    assert estimator.get_depth_at_bbox(depth_map, [1, 1, 1, 2]) == empty_stats
    assert estimator.get_depth_at_bbox(["bad"], [0, 0, 1, 1]) == empty_stats


def test_enrich_detections_with_3d_accepts_injected_estimator():
    detections = [{"bbox": [0.0, 0.0, 4.0, 4.0], "class_name": "person"}]
    estimator = _FakeEstimator({"min_depth": 2.0, "max_depth": 2.0, "mean_depth": 2.0})

    enriched = enrich_detections_with_3d(
        detections,
        np.ones((4, 4), dtype=np.float32),
        _camera_cfg(),
        estimator=estimator,
    )

    assert estimator.calls == [[0.0, 0.0, 4.0, 4.0]]
    assert "position_3d" not in detections[0]
    assert enriched[0]["depth"]["mean_depth"] == 2.0
    assert enriched[0]["position_3d"] == {"x_m": 0.04, "y_m": 0.04, "z_m": 2.0}


def test_enrich_detections_with_3d_handles_invalid_bbox_without_crashing():
    detections = [{"bbox": [np.nan, 0.0, 4.0, 4.0], "class_name": "person"}]
    estimator = _FakeEstimator({"min_depth": 0.0, "max_depth": 0.0, "mean_depth": 0.0})

    enriched = enrich_detections_with_3d(
        detections,
        np.ones((4, 4), dtype=np.float32),
        _camera_cfg(),
        estimator=estimator,
    )

    assert enriched[0]["position_3d"] == {"x_m": 0.0, "y_m": 0.0, "z_m": 0.0}


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
