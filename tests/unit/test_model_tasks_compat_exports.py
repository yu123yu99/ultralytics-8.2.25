from __future__ import annotations

import pytest

from yolov8.models import tasks
from yolov8.models.yolov8.classify import ClassificationModel
from yolov8.models.yolov8.detect import DetectionModel
from yolov8.models.yolov8.obb import OBBModel
from yolov8.models.yolov8.rtdetr import RTDETRDetectionModel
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


def test_tasks_lazy_compatibility_loader_caches_and_rejects_unknown_names(monkeypatch) -> None:
    monkeypatch.setattr(tasks, "OBBModel", None)
    delattr(tasks, "OBBModel")
    assert tasks.__getattr__("OBBModel") is OBBModel
    assert tasks.OBBModel is OBBModel
    with pytest.raises(AttributeError, match="missing"):
        tasks.__getattr__("missing")
