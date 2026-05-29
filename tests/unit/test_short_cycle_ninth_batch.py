from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class TestLogger:
    def __init__(self) -> None:
        self.warnings: list[str] = []

    def warning(self, message, *args, **_kwargs) -> None:
        self.warnings.append(str(message) % args if args else str(message))


def test_coco_converter_skips_bad_boxes_and_missing_iscrowd(tmp_path) -> None:
    from yolov8.data.coco_converter import COCOToYOLOConverter

    converter = object.__new__(COCOToYOLOConverter)
    converter.logger = TestLogger()
    converter.images = {1: {"width": 100, "height": 50, "file_name": "frame.jpg"}}
    converter.annotations = {
        1: [
            {"category_id": 7, "bbox": [0, 0, 20, 10]},
            {"category_id": 7, "bbox": [0, 0, -5, 10]},
            {"category_id": 7, "bbox": [1, 2]},
            {"category_id": 7, "bbox": [0, 0, 20, 10], "iscrowd": 1},
        ]
    }
    converter.cat_id_to_idx = {7: 0}

    label_path = tmp_path / "frame.txt"
    converter.convert_image(1, str(label_path))

    assert label_path.read_text(encoding="utf-8").strip() == "0 0.100000 0.100000 0.200000 0.200000"
    assert len(converter.logger.warnings) == 2
    with pytest.raises(ValueError, match="image dimensions"):
        converter.convert_bbox([0, 0, 10, 10], 0, 100)


def test_health_memory_threshold_is_configurable(monkeypatch) -> None:
    from yolov8.deployment.healthcheck import HealthInspector

    fake_psutil = SimpleNamespace(
        virtual_memory=lambda: SimpleNamespace(percent=88.0, available=4 * 1024**3)
    )
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)

    strict = HealthInspector(cfg=DictConfig({"api.memory_usage_threshold_pct": 85.0}))._check_memory()
    defaulted = HealthInspector(cfg=DictConfig({"api.memory_usage_threshold_pct": "bad"}))._check_memory()

    assert strict["ok"] is False
    assert strict["threshold_pct"] == 85.0
    assert defaulted["ok"] is True
    assert defaulted["threshold_pct"] == 90.0


def test_depth_enrichment_tolerates_missing_mean_depth() -> None:
    from yolov8.vision.depth_utils import enrich_detections_with_3d

    class Estimator:
        def __init__(self) -> None:
            self.calls = 0

        def get_depth_at_bbox(self, _depth_map, _bbox):
            self.calls += 1
            return {} if self.calls == 1 else None

    cfg = DictConfig(
        {
            "vision.camera.fx": 100.0,
            "vision.camera.fy": 100.0,
            "vision.camera.cx": 5.0,
            "vision.camera.cy": 5.0,
        }
    )
    detections = [
        {"bbox": [0, 0, 10, 10], "label": "valid"},
        {"bbox": ["bad", 0, 10, 10], "label": "invalid"},
    ]

    enriched = enrich_detections_with_3d(detections, np.zeros((12, 12), dtype=np.float32), cfg, estimator=Estimator())

    assert enriched[0]["depth"] == {}
    assert enriched[0]["position_3d"] == {"x_m": 0.0, "y_m": 0.0, "z_m": 0.0}
    assert enriched[1]["depth"] == {"mean_depth": 0.0}
    assert enriched[1]["position_3d"] == {"x_m": 0.0, "y_m": 0.0, "z_m": 0.0}


def test_vlm_manager_rejects_empty_analysis_inputs() -> None:
    from yolov8.vlm.vlm_manager import VLMManager

    manager = object.__new__(VLMManager)
    manager._get_image_hash = lambda _path: (_ for _ in ()).throw(AssertionError("hash should not run"))

    with pytest.raises(ValueError, match="image_path"):
        VLMManager.analyze(manager, "", "inspect")
    with pytest.raises(ValueError, match="prompt"):
        VLMManager.analyze(manager, Path("frame.jpg"), " ")
