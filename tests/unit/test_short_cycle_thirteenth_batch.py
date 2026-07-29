from __future__ import annotations

import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)


def test_active_sampler_handles_missing_dirs_zero_budget_and_bad_conf(tmp_path) -> None:
    from yolov8.data.active_sampler import ActiveSampler

    missing = ActiveSampler(str(tmp_path / "missing"), cfg=DictConfig({"prediction.conf": "nan"}))
    assert missing.uncertainty_sampling(budget=5)["sampled_paths"] == []
    assert missing.diversity_sampling(budget=5)["diversity_scores"] == []

    images = tmp_path / "images"
    images.mkdir()
    cv2.imwrite(str(images / "a.jpg"), np.full((8, 8, 3), 32, dtype=np.uint8))
    cv2.imwrite(str(images / "b.png"), np.full((8, 8, 3), 224, dtype=np.uint8))

    sampler = ActiveSampler(str(images), cfg=DictConfig({"prediction.conf": "bad", "model.path": str(tmp_path / "missing.pt")}))
    assert sampler.uncertainty_sampling(budget=0)["strategy"] == "uncertainty"
    assert sampler.diversity_sampling(budget=0)["sampled_paths"] == []

    diversity = sampler.diversity_sampling(budget=1)
    fallback = sampler.uncertainty_sampling(budget=5, conf_low=float("nan"), conf_high=-1.0)

    assert len(diversity["sampled_paths"]) == 1
    assert fallback["strategy"] == "uncertainty"
    assert fallback["status"] == "failed"
    assert fallback["sampled_paths"] == []
    assert fallback["scores"] == []
    assert fallback["failed_count"] == 2
    assert fallback["failures"][0]["stage"] == "model_load"


def test_drift_tracker_normalizes_bins_samples_and_kl_inputs(tmp_path) -> None:
    from yolov8.data.drift_tracker import DriftTracker

    images = tmp_path / "images"
    images.mkdir()
    cv2.imwrite(str(images / "a.jpg"), np.full((8, 8, 3), 80, dtype=np.uint8))
    cv2.imwrite(str(images / "b.jpg"), np.full((8, 8, 3), 160, dtype=np.uint8))

    tracker = DriftTracker(bins=0)
    fallback_tracker = DriftTracker(bins="bad")

    distribution = tracker.analyze_distribution(str(images), max_samples=0)
    kl_value = tracker.calculate_kl_divergence([1.0, 0.0], [0.0, 1.0])

    assert tracker.bins == 1
    assert fallback_tracker.bins == 64
    assert np.isclose(distribution.sum(), 1.0)
    assert np.isfinite(kl_value)
    assert kl_value > 0.0

    with pytest.raises(ValueError, match="same shape"):
        tracker.calculate_kl_divergence([1.0, 0.0], [1.0])
    with pytest.raises(ValueError, match="non-finite"):
        tracker.calculate_kl_divergence([1.0, np.nan], [1.0, 0.0])
    with pytest.raises(ValueError, match="positive"):
        tracker.calculate_kl_divergence([0.0, 0.0], [1.0, 0.0])


def test_health_inspector_thresholds_fallback_for_nan_and_bad_config(monkeypatch) -> None:
    from yolov8.deployment.healthcheck import HealthInspector

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda index: (1024**3, 2 * 1024**3),
            get_device_name=lambda index: "Fake GPU",
        )
    )
    fake_psutil = SimpleNamespace(
        virtual_memory=lambda: SimpleNamespace(percent=50.0, available=4 * 1024**3)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)

    cfg = DictConfig(
        {
            "api.oom_memory_threshold_gb": float("nan"),
            "api.memory_usage_threshold_pct": float("nan"),
        }
    )
    inspector = HealthInspector(cfg=cfg)

    gpu = inspector._check_gpu()
    memory = inspector._check_memory()

    assert gpu["ok"] is True
    assert gpu["available_gb"] == 1.0
    assert memory["ok"] is True
    assert memory["threshold_pct"] == 90.0


def test_depth_utils_tolerates_missing_or_broken_config() -> None:
    from yolov8.vision.depth_utils import enrich_detections_with_3d, pixel_to_3d

    class BrokenConfig:
        def get(self, *_args, **_kwargs):
            raise RuntimeError("config unavailable")

    class Estimator:
        def get_depth_at_bbox(self, _depth_map, _bbox):
            return {"mean_depth": 2.0}

    assert pixel_to_3d(10, 10, 2.0, None) == {"x_m": 0.0, "y_m": 0.0, "z_m": 2.0}
    assert pixel_to_3d(10, 10, 2.0, BrokenConfig()) == {"x_m": 0.0, "y_m": 0.0, "z_m": 2.0}

    enriched = enrich_detections_with_3d(
        [{"bbox": [0, 0, 4, 4], "label": "box"}],
        np.zeros((8, 8), dtype=np.float32),
        BrokenConfig(),
        estimator=Estimator(),
    )

    assert enriched[0]["depth"] == {"mean_depth": 2.0}
    assert enriched[0]["position_3d"] == {"x_m": 0.0, "y_m": 0.0, "z_m": 2.0}
