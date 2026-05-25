#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pytest coverage for the 3D radar temporal tracker."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from yolov8.vision.radar_filter import Radar3DTracker


class _Config:
    def get(self, key: str, default=None):
        return default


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


def main() -> int:
    test_tracker_smooths_noisy_trajectory_and_outlier()
    test_tracker_interpolates_short_dropout()
    test_tracker_does_not_reuse_external_track_ids_for_new_tracks()
    print("[PASS] Radar3DTracker smoothing, interpolation, and ID allocation checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
