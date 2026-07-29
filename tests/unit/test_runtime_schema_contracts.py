from dataclasses import asdict
from pathlib import Path

import pytest

from yolov8.utils.system.config_schema import (
    NotificationConfig,
    TrainingConfig,
    _apply_env_overrides,
    _parse_env_override_value,
)
from yolov8.vision.depth_learning.midas_depth import MiDaSDepthEstimator
from yolov8.vlm.vlm_schema import VLMRequest


def test_vlm_request_declares_serializable_image_path():
    request = VLMRequest(prompt="检查画面", image_path="frame.jpg")

    assert request.image_path == "frame.jpg"
    assert asdict(request)["image_path"] == "frame.jpg"


def test_training_batch_warning_points_to_caller():
    with pytest.warns(UserWarning, match="可能导致内存不足") as caught:
        TrainingConfig(batch_size=129)

    assert Path(caught[0].filename).resolve() == Path(__file__).resolve()


def test_midas_load_warning_points_to_caller(monkeypatch):
    estimator = MiDaSDepthEstimator()
    monkeypatch.setattr(estimator, "_import_torch", lambda: (_ for _ in ()).throw(RuntimeError("offline")))

    with pytest.warns(UserWarning, match="将使用降级方案") as caught:
        assert estimator.load_model() is False

    assert Path(caught[0].filename).resolve() == Path(__file__).resolve()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("true", True),
        ("FALSE", False),
        ("-2", -2),
        ("+3", 3),
        (".5", 0.5),
        ("1e-3", 0.001),
        ("camera-a", "camera-a"),
    ],
)
def test_environment_override_scalar_parser(raw, expected):
    assert _parse_env_override_value(raw) == expected


def test_environment_overrides_skip_non_mapping_sections(monkeypatch):
    monkeypatch.setenv("YOLO_TRAINING_EPOCHS", "-2")
    monkeypatch.setenv("YOLO_TRAINING_LR0", "1e-3")
    monkeypatch.setenv("YOLO_BROKEN_VALUE", "5")
    config = {"training": {}, "broken": "not-a-mapping"}

    result = _apply_env_overrides(config)

    assert result["training"] == {"epochs": -2, "lr0": 0.001}
    assert result["broken"] == "not-a-mapping"


@pytest.mark.parametrize(
    "values",
    [
        {"worker_count": 0},
        {"queue_maxsize": 0},
        {"shutdown_timeout_sec": 0},
        {"smtp": {"port": 65536}},
        {"smtp": {"security": "implicit"}},
    ],
)
def test_notification_config_rejects_unsafe_runtime_values(values):
    with pytest.raises(ValueError):
        NotificationConfig(**values)
