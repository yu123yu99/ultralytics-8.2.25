from __future__ import annotations

import pytest

from yolov8.models import tasks
from yolov8.models.yolov8.classify import ClassificationModel
from yolov8.models.yolov8.detect import DetectionModel
from yolov8.models.yolov8.model_config import load_model_config
from yolov8.models.yolov8.obb import OBBModel
from yolov8.models.yolov8.pose import PoseModel
from yolov8.models.yolov8.rtdetr import RTDETRDetectionModel
from yolov8.models.yolov8.segment import SegmentationModel
from yolov8.models.yolov8.world import WorldModel
from yolov8.models.yolov8.yolov10 import YOLOv10DetectionModel


def test_tasks_exports_canonical_modular_model_classes() -> None:
    assert tasks.DetectionModel is DetectionModel
    assert tasks.ClassificationModel is ClassificationModel
    assert tasks.OBBModel is OBBModel
    assert tasks.RTDETRDetectionModel is RTDETRDetectionModel
    assert tasks.WorldModel is WorldModel
    assert tasks.YOLOv10DetectionModel is YOLOv10DetectionModel
    assert tasks._get_DetectionModel() is DetectionModel
    assert not hasattr(tasks, "_LegacyOBBModel")
    assert not hasattr(tasks, "_LegacyRTDETRDetectionModel")


def test_tasks_lazy_compatibility_loader_caches_and_rejects_unknown_names(
    monkeypatch,
) -> None:
    monkeypatch.setattr(tasks, "OBBModel", None)
    delattr(tasks, "OBBModel")
    assert tasks.__getattr__("OBBModel") is OBBModel
    assert tasks.OBBModel is OBBModel
    with pytest.raises(AttributeError, match="missing"):
        tasks.__getattr__("missing")


def test_modular_model_config_resolves_named_ultralytics_yaml() -> None:
    config = load_model_config("yolov8n.yaml")

    assert config["scale"] == "n"
    assert config["nc"] == 80
    assert config["backbone"]
    assert config["head"]


@pytest.mark.parametrize(
    ("model_type", "yaml_name", "expected_stride"),
    [
        (DetectionModel, "yolov8n.yaml", (8.0, 16.0, 32.0)),
        (SegmentationModel, "yolov8n-seg.yaml", (8.0, 16.0, 32.0)),
        (PoseModel, "yolov8n-pose.yaml", (8.0, 16.0, 32.0)),
        (OBBModel, "yolov8n-obb.yaml", (8.0, 16.0, 32.0)),
        (ClassificationModel, "yolov8n-cls.yaml", (32.0,)),
    ],
)
def test_modular_models_build_from_default_named_yaml(
    model_type, yaml_name: str, expected_stride: tuple[float, ...]
) -> None:
    model = model_type(yaml_name, verbose=False)

    assert model.yaml["scale"] == "n"
    assert tuple(float(value) for value in model.stride) == expected_stride
