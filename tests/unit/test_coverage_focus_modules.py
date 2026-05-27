from __future__ import annotations

import base64
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np
import pytest


def test_vlm_temporal_context_prompt_and_mosaic() -> None:
    from yolov8.vlm.temporal_context import FrameSnapshot, TemporalContextManager

    frame = np.full((16, 16, 3), 64, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", frame)
    assert ok
    jpeg_b64 = base64.b64encode(encoded.tobytes()).decode("ascii")

    manager = TemporalContextManager(window_sec=5.0, max_frames=4, keyframe_interval=1, max_keyframes=2)
    now = time.time()
    manager.push(
        FrameSnapshot(
            ts=now,
            frame_id=1,
            detections=[{"class_name": "person", "conf": 0.9, "bbox": [0, 0, 1, 1]}],
            jpeg_b64=jpeg_b64,
        )
    )
    manager.push(
        FrameSnapshot(
            ts=now + 0.5,
            frame_id=2,
            detections=[
                {"class_name": "person", "conf": 0.8, "bbox": [0, 0, 1, 1]},
                {"class_name": "forklift", "conf": 0.7, "bbox": [0, 0, 1, 1]},
            ],
            jpeg_b64=jpeg_b64,
        )
    )

    prompt = manager.build_temporal_prompt("is the scene safe?")
    mosaic = manager.build_keyframe_mosaic(tile_size=(32, 24))

    assert manager.frame_count == 2
    assert manager.latest_snapshot.frame_id == 2
    assert "person" in prompt
    assert "forklift" in prompt
    assert "is the scene safe?" in prompt
    assert mosaic is not None
    assert mosaic.shape == (24, 64, 3)

    manager.clear()
    assert manager.frame_count == 0
    assert manager.latest_snapshot is None


def test_monocular_depth_traditional_backend_processes_color_and_gray_images() -> None:
    from yolov8.vision.depth_learning.monocular_depth import MonocularDepthEstimator

    estimator = MonocularDepthEstimator(backend="traditional")
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[:, 16:] = 255

    depth = estimator.estimate_depth(image)
    result = estimator.process_image(image, max_distance=12.0)
    gray_depth = estimator.estimate_depth(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    info = estimator.get_backend_info()

    assert depth.shape == (32, 32)
    assert float(depth.min()) >= 0.0
    assert float(depth.max()) <= 1.0
    assert gray_depth.shape == (32, 32)
    assert result["depth_meters"].shape == (32, 32)
    assert result["depth_colored"].shape == (32, 32, 3)
    assert info == {"backend": "traditional", "model_type": "N/A", "is_loaded": False}


def test_deployment_health_inspector_reports_readiness_and_metrics(monkeypatch) -> None:
    from yolov8.deployment.healthcheck import HealthInspector

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda index: (512 * 1024**2, 2 * 1024**3),
            get_device_name=lambda index: "Fake GPU",
        )
    )
    fake_psutil = SimpleNamespace(
        virtual_memory=lambda: SimpleNamespace(percent=95.0, available=3 * 1024**3)
    )

    model_service_module = ModuleType("yolov8.utils.model.model_service")

    class FakeModelService:
        @staticmethod
        def get_instance():
            return SimpleNamespace(
                status=lambda: {
                    "registered_slots": 2,
                    "slots": {
                        "a": {"state": "ready"},
                        "b": {"state": "loading"},
                    },
                }
            )

    model_service_module.ModelService = FakeModelService
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setitem(sys.modules, "yolov8.utils.model.model_service", model_service_module)

    inspector = HealthInspector(cfg=SimpleNamespace(get=lambda key, default=None: 1.0))
    live = inspector.liveness()
    ready = inspector.readiness()
    metrics = inspector.metrics()

    assert live["status"] == "alive"
    assert ready["status"] == "degraded"
    assert ready["checks"]["gpu"]["ok"] is False
    assert ready["checks"]["memory"]["ok"] is False
    assert ready["checks"]["model_service"]["ready_slots"] == 1
    assert "yolov8_gpu_memory_available_gb 0.50" in metrics
    assert "yolov8_model_slots_ready 1" in metrics


def test_dataset_purity_validator_reports_orphans_and_invalid_labels(tmp_path) -> None:
    from yolov8.data.dataset_validator import DatasetPurityValidator

    root = tmp_path / "dataset"
    images = root / "images"
    labels = root / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    (images / "bad.jpg").write_bytes(b"x" * 1024)
    (images / "orphan.jpg").write_bytes(b"x" * 1024)
    (labels / "bad.txt").write_text(
        "\n".join(
            [
                "5 0.5 0.5 0.2 0.2",
                "0 1.2 0.5 0.2 0.2",
                "0 0.5 0.5 -0.1 0.2",
                "not-a-valid-line",
            ]
        ),
        encoding="utf-8",
    )
    (labels / "label_without_image.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")

    validator = DatasetPurityValidator(cfg=SimpleNamespace(get=lambda key, default=None: default))
    report = validator.validate_strict(str(root), num_classes=2)
    formatted = validator.format_issues(report, max_items=3)

    assert report["total_images"] == 2
    assert report["total_labels"] == 2
    assert report["has_critical_errors"] is True
    assert report["error_count"] >= 4
    assert report["warning_count"] >= 2
    assert report["orphan_images"] == 1
    assert report["orphan_labels"] == 1
    assert str(root) in formatted

    with pytest.raises(ValueError):
        DatasetPurityValidator(
            cfg=SimpleNamespace(get=lambda key, default=None: default),
            raise_on_critical=True,
        ).validate_strict(str(root), num_classes=2)


def test_experimental_orchestrators_and_auto_exporter(monkeypatch, tmp_path) -> None:
    from yolov8.core.experimental import auto_exporter, compute_orchestrator, delivery_orchestrator

    published: list[tuple[str, dict, str]] = []

    class FakeEventBus:
        def publish(self, topic, payload, sender=""):
            published.append((topic, payload, sender))

    monkeypatch.setattr(compute_orchestrator, "event_bus", FakeEventBus())
    monkeypatch.setattr(delivery_orchestrator, "event_bus", FakeEventBus())

    compute = compute_orchestrator.ComputeOrchestrator()
    compute.handle_remote_load({"node_id": "edge-a", "load_score": 0.25})
    compute._request_task_offload()

    assert compute.node_loads["edge-a"]["load_score"] == 0.25
    assert published[-1][0] == "TASK_MIGRATION_REQ"
    assert published[-1][1]["target_node"] == "edge-a"

    delivery = delivery_orchestrator.DeliveryOrchestrator(str(tmp_path / "deployments"))
    assert delivery.deploy_logic_package("bad", {"weights_path": "missing.pt"}) is False
    assert delivery.deploy_logic_package("pkg-1", {"weights_path": "best.pt", "config": {"imgsz": 320}}) is True
    report = delivery.get_deployment_report()
    assert report["deployments"]["pkg-1"]["status"] == "active"
    assert report["history"][-1]["id"] == "pkg-1"

    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"weights")
    existing_onnx = model_path.with_suffix(".onnx")
    existing_onnx.write_bytes(b"onnx")
    assert auto_exporter.AutoExporter.get_optimized_model_path(str(model_path), "onnx") == str(existing_onnx)

    class Config:
        def __init__(self, values):
            self.values = values

        def get(self, key, default=None):
            return self.values.get(key, default)

    assert auto_exporter.AutoExporter.export_if_needed(str(model_path), Config({"model.auto_export": False})) == str(model_path)

    exported = tmp_path / "model_exported.onnx"

    class FakeYOLO:
        def __init__(self, path):
            self.path = path

        def export(self, **kwargs):
            assert kwargs["format"] == "onnx"
            assert kwargs["imgsz"] == 320
            return str(exported)

    monkeypatch.setattr(auto_exporter, "YOLO", FakeYOLO)
    monkeypatch.setattr(auto_exporter.AutoExporter, "get_optimized_model_path", staticmethod(lambda *_args, **_kwargs: None))

    assert auto_exporter.AutoExporter.export_if_needed(
        str(model_path),
        Config(
            {
                "model.auto_export": True,
                "model.export_format": "onnx",
                "model.export_half": False,
                "model.export_int8": False,
                "prediction.imgsz": 320,
            }
        ),
    ) == str(exported)
