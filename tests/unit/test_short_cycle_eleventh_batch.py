from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


class TestLogger:
    def __init__(self) -> None:
        self.debug_messages: list[str] = []
        self.warning_messages: list[str] = []
        self.error_messages: list[str] = []
        self.info_messages: list[str] = []

    def debug(self, message, *args, **_kwargs) -> None:
        self.debug_messages.append(str(message) % args if args else str(message))

    def warning(self, message, *args, **_kwargs) -> None:
        self.warning_messages.append(str(message) % args if args else str(message))

    def error(self, message, *args, **_kwargs) -> None:
        self.error_messages.append(str(message) % args if args else str(message))

    def info(self, message, *args, **_kwargs) -> None:
        self.info_messages.append(str(message) % args if args else str(message))


def test_api_backend_rejects_bad_inputs_before_external_calls(tmp_path) -> None:
    from yolov8.vlm import vlm_manager as module

    api = object.__new__(module.APIBackend)
    api.api_type = "openai"
    api.api_key = None
    api.logger = TestLogger()
    api._analyze_with_openai = lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("network should not run"))

    assert module.APIBackend.analyze_image(api, str(tmp_path / "frame.jpg"), "inspect").startswith("API ")
    assert "API key" in api.logger.warning_messages[-1]

    api.api_key = "key"
    assert module.APIBackend.analyze_image(api, str(tmp_path / "missing.jpg"), "inspect").startswith("API ")
    assert "image file not found" in api.logger.warning_messages[-1]

    image_path = tmp_path / "frame.jpg"
    image_path.write_bytes(b"not-an-image")
    assert module.APIBackend._validate_api_request(api, Path(image_path), "inspect") is None
    assert module.APIBackend.analyze_image(api, str(image_path), " ").startswith("API ")


def test_stereo_depth_handles_empty_mismatched_and_nonfinite_inputs() -> None:
    from yolov8.vision.stereo_depth import StereoDepthEstimator

    estimator = StereoDepthEstimator({"algorithm": "bm", "num_disparities": 16, "block_size": 9})

    disparity = estimator.compute_disparity(
        np.zeros((8, 8), dtype=np.uint8),
        np.zeros((4, 4), dtype=np.uint8),
    )
    assert disparity.shape == (8, 8)
    assert not np.any(disparity)
    assert estimator.compute_disparity(None, np.zeros((4, 4), dtype=np.uint8)).shape == (0, 0)

    assert estimator.compute_depth(None).shape == (0, 0)
    assert estimator.generate_point_cloud(np.ones((2, 2), dtype=np.float32), np.zeros((1, 1, 3), dtype=np.uint8)).shape == (0, 6)

    no_valid_depth = np.array([[0.0, np.nan], [np.inf, 12.0]], dtype=np.float32)
    assert estimator.generate_point_cloud(no_valid_depth, np.zeros((2, 2, 3), dtype=np.uint8)).shape == (0, 6)

    valid_cloud = estimator.generate_point_cloud(
        np.array([[1.0, 0.0]], dtype=np.float32),
        np.zeros((1, 2), dtype=np.uint8),
    )
    assert valid_cloud.shape == (1, 6)
    assert valid_cloud.dtype == np.float32


def test_annotation_helper_rejects_nonfinite_zero_size_and_negative_classes(tmp_path) -> None:
    from yolov8.data.annotation_helper import AnnotationHelper

    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    label_file = labels_dir / "frame.txt"
    label_file.write_text(
        "\n".join(
            [
                "0 0.5 0.5 0.2 0.2",
                "0 nan 0.5 0.2 0.2",
                "0 0.5 0.5 0 0.2",
                "-1 0.5 0.5 0.2 0.2",
            ]
        ),
        encoding="utf-8",
    )

    helper = AnnotationHelper(images_dir=str(tmp_path), labels_dir=str(labels_dir), classes=["person"])
    result = helper._validate_label_file(label_file, img_width=100, img_height=100, fix_errors=False)
    stats = helper.get_annotation_statistics()

    assert len(result["errors"]) == 3
    assert result["annotations"] == [{"class_id": 0, "bbox": [0.5, 0.5, 0.2, 0.2]}]
    assert stats["total_annotations"] == 1
    assert stats["class_distribution"] == {0: 1}

    label_file.write_text("-1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    fixed = helper._validate_label_file(label_file, img_width=100, img_height=100, fix_errors=True)
    assert fixed["errors"] == []
    assert fixed["annotations"][0]["class_id"] == 0


def test_deployment_validation_treats_import_exceptions_as_missing(monkeypatch) -> None:
    from yolov8.deployment.validation_utils import validate_deployment_environment

    module = ModuleType("yolov8.utils.unified_error_handler")

    def safe_import(name, _package_name, _logger):
        if name == "torch":
            raise RuntimeError("broken import")
        if name in {"ultralytics", "numpy", "cv2"}:
            return SimpleNamespace(__version__="999.0.0")
        return None

    module.safe_import = safe_import
    monkeypatch.setitem(sys.modules, "yolov8.utils.unified_error_handler", module)

    logger = TestLogger()
    with pytest.raises(RuntimeError, match="PyTorch"):
        validate_deployment_environment(logger)

    assert any("PyTorch import check failed" in message for message in logger.debug_messages)
