from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest


class DictConfig:
    def __init__(self, values: dict[str, object]) -> None:
        self.values = values

    def get(self, key: str, default=None):
        return self.values.get(key, default)


def test_format_ingester_skips_bad_voc_objects_and_preserves_coco_paths(tmp_path) -> None:
    from yolov8.data.format_ingester import FormatIngester

    xml_dir = tmp_path / "voc"
    voc_out = tmp_path / "voc_labels"
    xml_dir.mkdir()
    (xml_dir / "sample.xml").write_text(
        """
<annotation>
  <size><width>100</width><height>50</height></size>
  <object><name>person</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>30</ymax></bndbox></object>
  <object><name></name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object>
  <object><name>car</name></object>
  <object><name>ghost</name><bndbox><xmin>nan</xmin><ymin>0</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object>
</annotation>
""",
        encoding="utf-8",
    )

    ingester = FormatIngester()
    voc_result = ingester.convert_voc_to_yolo(str(xml_dir), str(voc_out))
    voc_lines = (voc_out / "sample.txt").read_text(encoding="utf-8").splitlines()

    assert voc_result["success"] == 1
    assert voc_lines == ["0 0.300000 0.400000 0.400000 0.400000"]
    assert voc_result["classes_detected"] == {"person": 0}

    coco_path = tmp_path / "instances.json"
    coco_out = tmp_path / "coco_labels"
    coco_path.write_text(
        json.dumps(
            {
                "categories": [{"id": 5, "name": "person"}, {"id": 6, "name": ""}],
                "images": [
                    {"id": 1, "file_name": "nested/a.jpg", "width": 100, "height": 100},
                    {"id": 2, "file_name": "other/a.jpg", "width": 100, "height": 100},
                    {"id": 3, "file_name": "", "width": 100, "height": 100},
                ],
                "annotations": [
                    {"image_id": 1, "category_id": 5, "bbox": [0, 0, 10, 10]},
                    {"image_id": 1, "category_id": 6, "bbox": [0, 0, 10, 10]},
                    {"image_id": 2, "category_id": 5, "bbox": ["bad", 0, 10, 10]},
                    {"image_id": 2, "category_id": 5, "bbox": [10, 10, 20, 20]},
                ],
            }
        ),
        encoding="utf-8",
    )

    coco_result = FormatIngester().convert_coco_to_yolo(str(coco_path), str(coco_out))

    assert coco_result["success"] == 2
    assert (coco_out / "nested" / "a.txt").exists()
    assert (coco_out / "other" / "a.txt").exists()
    assert not (coco_out / "a.txt").exists()


def test_depth_estimator_handles_invalid_and_grayscale_inputs_without_model() -> None:
    from yolov8.vision.depth_learning.depth_estimator import DepthEstimator

    snapshot = (
        DepthEstimator._global_model_name,
        DepthEstimator._global_transform,
        DepthEstimator._global_model,
        DepthEstimator._global_backend,
    )
    try:
        DepthEstimator._global_model_name = "loaded"
        DepthEstimator._global_transform = None
        DepthEstimator._global_model = None
        DepthEstimator._global_backend = "torch"
        estimator = DepthEstimator({})

        assert estimator.estimate(None).shape == (0, 0)
        assert estimator.estimate(np.array(1)).shape == (0, 0)

        gray = np.ones((3, 4), dtype=np.uint8)
        assert estimator.estimate(gray).shape == (3, 4)
        assert estimator._coerce_input_image(gray).shape == (3, 4, 3)
    finally:
        (
            DepthEstimator._global_model_name,
            DepthEstimator._global_transform,
            DepthEstimator._global_model,
            DepthEstimator._global_backend,
        ) = snapshot


def test_inference_proxy_validates_endpoint_timeout_and_risk_levels() -> None:
    from yolov8.deployment.inference_proxy import InferenceProxy

    with pytest.raises(ValueError, match="HTTP"):
        InferenceProxy(remote_url="edge/infer", timeout_sec=1, redirect_levels=["high"], config_manager=DictConfig({}))
    with pytest.raises(ValueError, match="positive"):
        InferenceProxy(remote_url="http://edge/infer", timeout_sec=0, redirect_levels=["high"], config_manager=DictConfig({}))
    with pytest.raises(ValueError, match="positive"):
        InferenceProxy(remote_url="http://edge/infer", timeout_sec=float("nan"), redirect_levels=["high"], config_manager=DictConfig({}))

    proxy = InferenceProxy(
        config_manager=DictConfig(
            {
                "api.inference_proxy.url": "https://edge.example/infer",
                "api.inference_proxy.timeout_sec": "2.5",
                "api.inference_proxy.redirect_levels": "HIGH; critical",
            }
        )
    )

    assert proxy.timeout_sec == 2.5
    assert proxy.redirect_levels == {"high", "critical"}
    assert proxy.should_redirect(" high ") is True
    assert proxy.should_redirect("LOW") is False


def test_resource_arbiter_normalizes_bad_hardware_loads(monkeypatch) -> None:
    from yolov8.core.experimental import resource_arbiter as module

    arbiter = module.ResourceArbiter(mem_threshold=0.5, compute_threshold=0.5)
    assert arbiter._normalize_load_snapshot({"vram": "bad", "compute": 9}) == {"vram": 0.0, "compute": 1.0}
    assert arbiter._normalize_load_snapshot(["bad"]) == {"vram": 0.0, "compute": 0.0}

    published: list[tuple[str, dict, str]] = []
    monkeypatch.setattr(
        module,
        "event_bus",
        SimpleNamespace(publish=lambda topic, payload, sender="": published.append((topic, payload, sender))),
    )
    arbiter.register_task("camera-low", priority=1, target_fps=20)
    arbiter.register_task("camera-high", priority=5, target_fps=30)

    arbiter._apply_throttling()

    assert arbiter.tasks["camera-low"]["current_fps"] == 10.0
    assert published[-1][1] == {"task_id": "camera-low", "fps": 10.0, "reason": "Hardware Load Arbitration"}
