#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pytest coverage for the 3D radar temporal tracker."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from yolov8.vision.radar_filter import Radar3DTracker


class _Config:
    values: ClassVar[dict[str, float]] = {"vision.radar.measurement_depth_coeff": 0.0}

    def get(self, key: str, default=None):
        return self.values.get(key, default)


def _detection(x: float, y: float, z: float, track_id=None) -> dict:
    det = {
        "class_name": "person",
        "position_3d": {
            "x_m": float(x),
            "y_m": float(y),
            "z_m": float(z),
        },
    }
    if track_id is not None:
        det["track_id"] = track_id
    return det


def _run_noisy_track() -> tuple[dict, Radar3DTracker]:
    tracker = Radar3DTracker(_Config())
    steps = 30
    true_xs = np.linspace(0.0, 10.0, steps)
    true_ys = np.zeros(steps)
    true_zs = np.linspace(5.0, 15.0, steps)

    rng = np.random.default_rng(12345)
    measured_xs = true_xs + rng.normal(0.0, 0.15, steps)
    measured_zs = true_zs + rng.normal(0.0, 0.25, steps)
    measured_xs[15] += 3.0
    measured_zs[15] -= 4.0

    filtered_xs: list[float] = []
    filtered_zs: list[float] = []
    for idx in range(steps):
        smoothed = tracker.update([
            _detection(measured_xs[idx], true_ys[idx], measured_zs[idx], track_id=1)
        ])
        for det in smoothed:
            if det.get("track_id") == 1 and not det.get("is_interpolated"):
                filtered_xs.append(det["position_3d"]["x_m"])
                filtered_zs.append(det["position_3d"]["z_m"])

    metrics = {
        "true_xs": true_xs,
        "true_zs": true_zs,
        "measured_xs": measured_xs,
        "measured_zs": measured_zs,
        "filtered_xs": np.array(filtered_xs),
        "filtered_zs": np.array(filtered_zs),
    }
    return metrics, tracker


def test_tracker_smooths_noisy_trajectory_and_outlier() -> None:
    metrics, _ = _run_noisy_track()

    measured_mse_x = np.mean((metrics["measured_xs"] - metrics["true_xs"]) ** 2)
    filtered_mse_x = np.mean((metrics["filtered_xs"] - metrics["true_xs"]) ** 2)
    measured_mse_z = np.mean((metrics["measured_zs"] - metrics["true_zs"]) ** 2)
    filtered_mse_z = np.mean((metrics["filtered_zs"] - metrics["true_zs"]) ** 2)

    assert filtered_mse_x < measured_mse_x
    assert filtered_mse_z < measured_mse_z
    assert abs(metrics["filtered_xs"][15] - metrics["true_xs"][15]) < abs(
        metrics["measured_xs"][15] - metrics["true_xs"][15]
    )


def test_tracker_interpolates_short_dropout() -> None:
    _, tracker = _run_noisy_track()

    interpolated = tracker.update([])

    assert len(interpolated) == 1
    assert interpolated[0]["track_id"] == 1
    assert interpolated[0]["is_interpolated"] is True


def test_tracker_does_not_reuse_external_track_ids_for_new_tracks() -> None:
    tracker = Radar3DTracker(_Config())
    tracker.update([_detection(0.0, 0.0, 5.0, track_id=1)])

    results = tracker.update([_detection(20.0, 0.0, 30.0)])
    measured_results = [det for det in results if not det.get("is_interpolated")]
    tracks = tracker.snapshot_tracks()

    assert measured_results[0]["track_id"] == 2
    assert set(tracks) == {1, 2}
    assert tracks[1]["last_seen_pos"]["x_m"] != tracks[2]["last_seen_pos"]["x_m"]



def test_adaptive_tracking_and_vel_damping() -> None:
    class _TuneConfig:
        def __init__(self):
            self.params = {
                "vision.radar.filter_dt": 0.033,
                "vision.radar.process_noise": 0.1,
                "vision.radar.measurement_noise": 0.3,
                "vision.radar.max_track_age": 10,
                "vision.radar.assoc_dist_m": 2.0,
                "vision.radar.adaptive_assoc": True,
                "vision.radar.assoc_depth_coeff": 0.2,
                "vision.radar.measurement_depth_coeff": 0.0,
                "vision.radar.weight_x": 1.0,
                "vision.radar.weight_z": 0.5,
                "vision.radar.vel_damping": 0.1,
            }
        def get(self, key, default=None):
            return self.params.get(key, default)

    tracker = Radar3DTracker(_TuneConfig())
    
    # 1. 验证加权距离与自适应关联 (在远距离 10m 时，Z轴偏置 4m 应该能匹配上)
    # 初始化一个位于 (0, 0, 10.0) 的轨迹
    tracker.update([_detection(0.0, 0.0, 10.0, track_id=1)])
    
    # 强制让其有一次预测（增加 age，变为 1）
    for track in tracker.tracks.values():
        track["kf"].predict()
        track["age"] = 1
        
    # 我们输入一个在 Z 轴偏移 4m 处的检测。
    # 距离计算：dist = sqrt(0.5 * (10 - 14)^2) = sqrt(8) = 2.83m
    # 阈值计算：threshold = 2.0 * (1 + 0.2 * 10.0) = 6.0m
    # 2.83m < 6.0m 应该关联成功并匹配到 track_id=1
    res = tracker.update([_detection(0.0, 0.0, 14.0)])
    assert res[0]["track_id"] == 1
    
    # 2. 验证速度阻尼效果
    # 给轨迹 1 一个正向的 X 轴运动，使得速度 vx > 0
    tracker.update([_detection(1.0, 0.0, 10.0, track_id=1)])
    tracker.update([_detection(2.0, 0.0, 10.0, track_id=1)])
    
    # 获取当前速度
    vx_initial = tracker.tracks[1]["kf"].X[3, 0]
    assert vx_initial > 0.0
    
    # 进行一次预测
    tracker.tracks[1]["kf"].predict()
    vx_after_predict = tracker.tracks[1]["kf"].X[3, 0]
    
    # 预测后的速度应当被阻尼衰减：vx_after_predict = vx_initial * (1.0 - vel_damping)
    assert abs(vx_after_predict - vx_initial * 0.9) < 1e-4


@pytest.mark.parametrize("value", [None, True, -0.1, float("inf"), float("nan")])
def test_tracker_rejects_invalid_measurement_depth_coeff(value) -> None:
    class _InvalidConfig(_Config):
        values: ClassVar[dict[str, float]] = {"vision.radar.measurement_depth_coeff": value}

    with pytest.raises(ValueError, match="measurement_depth_coeff"):
        Radar3DTracker(_InvalidConfig())


def main() -> int:
    test_tracker_smooths_noisy_trajectory_and_outlier()
    test_tracker_interpolates_short_dropout()
    test_tracker_does_not_reuse_external_track_ids_for_new_tracks()
    test_adaptive_tracking_and_vel_damping()
    print("[PASS] Radar3DTracker smoothing, interpolation, and ID allocation checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
