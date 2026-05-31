from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest


class TestLogger:
    def __init__(self) -> None:
        self.info_messages: list[str] = []
        self.warning_messages: list[str] = []
        self.error_messages: list[str] = []
        self.debug_messages: list[str] = []

    def info(self, message, *args, **_kwargs) -> None:
        text = str(message) % args if args else str(message)
        self.info_messages.append(text)

    def warning(self, message, *args, **_kwargs) -> None:
        self.warning_messages.append(
            str(message) % args if args else str(message)
        )

    def error(self, message, *args, **_kwargs) -> None:
        text = str(message) % args if args else str(message)
        self.error_messages.append(text)

    def debug(self, message, *args, **_kwargs) -> None:
        text = str(message) % args if args else str(message)
        self.debug_messages.append(text)


def _alert_payload() -> dict:
    return {
        "scene_description": "assembly line",
        "objects": [
            {
                "label": "worker",
                "action": "walking",
                "location": "left",
            }
        ],
        "risk": {
            "level": "medium",
            "reason": "worker is close to a moving cart",
            "threat_type": "proximity",
        },
        "suggestion": "slow the cart and notify the supervisor",
    }


def test_vlm_schema_accepts_dict_bytes_and_rejects_bad_schema() -> None:
    from yolov8.vlm.vlm_schema import AlertAnalysis, VLMSchemaManager

    payload = _alert_payload()
    from_dict = VLMSchemaManager.parse_response(AlertAnalysis, payload)
    fenced = (
        "```JSON\n"
        f"{json.dumps(payload)}\n"
        "```"
    ).encode("utf-8")
    from_bytes = VLMSchemaManager.parse_response(AlertAnalysis, fenced)

    assert from_dict.scene_description == "assembly line"
    assert from_bytes.objects[0].label == "worker"
    assert VLMSchemaManager.parse_response(object, payload) is None
    assert VLMSchemaManager.parse_response(AlertAnalysis, None) is None
    with pytest.raises(ValueError, match="Pydantic"):
        VLMSchemaManager.get_json_instruction(object)


def test_vlm_structured_fallback_uses_valid_later_backend() -> None:
    from yolov8.vlm.vlm_manager import VLMManager
    from yolov8.vlm.vlm_schema import AlertAnalysis

    class RobustBadBackend:
        def analyze_image_robust(
            self,
            _image_path: str,
            _prompt: str,
        ) -> bytes:
            return b"not json"

    class RaisingBackend:
        def analyze_image(self, _image_path: str, _prompt: str) -> str:
            raise RuntimeError("backend offline")

    class DictBackend:
        def analyze_image(self, _image_path: str, _prompt: str) -> dict:
            return _alert_payload()

    backends = {
        "gemini": RaisingBackend(),
        "openai": DictBackend(),
        "mock": None,
    }
    manager = object.__new__(VLMManager)
    manager.backend = RobustBadBackend()
    manager.logger = TestLogger()
    manager._get_backend_instance = lambda backend_type: backends[backend_type]

    result = manager.analyze_structured("frame.jpg", "inspect", AlertAnalysis)

    assert result.risk.level == "medium"
    assert any("Main" in item for item in manager.logger.warning_messages)
    assert any("Gemini" in item for item in manager.logger.warning_messages)
    assert any("OpenAI" in item for item in manager.logger.info_messages)


def test_position_3d_filters_nonfinite_depth_and_bad_intrinsics() -> None:
    from yolov8.utils.position_3d_estimator import (
        CameraIntrinsics,
        Position3DEstimator,
    )

    bad_intrinsics = CameraIntrinsics(
        fx=0.0,
        fy=10.0,
        cx=2.0,
        cy=2.0,
        width=5,
        height=5,
    )
    bad_estimator = Position3DEstimator(bad_intrinsics)
    np.testing.assert_array_equal(
        bad_estimator.pixel_to_3d(2, 2, 3.0),
        np.zeros(3, dtype=np.float32),
    )

    estimator = Position3DEstimator(
        CameraIntrinsics.from_fov(60.0, width=5, height=5)
    )
    depth_map = np.zeros((5, 5), dtype=np.float32)
    depth_map[2, 2] = np.inf
    depth_map[2, 3] = 2.0
    depth_map[3, 2] = 4.0
    depth_map[3, 3] = np.nan

    result = estimator.bbox_to_3d([1, 1, 3, 3], depth_map)

    assert float(result["depth"]) == 3.0
    assert np.isfinite(result["position_3d"]).all()

    nonfinite = np.full((5, 5), np.inf, dtype=np.float32)
    assert estimator.bbox_to_3d([1, 1, 3, 3], nonfinite)["depth"] == 0.0


def test_position_3d_batch_skips_malformed_detections() -> None:
    from yolov8.utils.position_3d_estimator import Position3DEstimator

    estimator = Position3DEstimator()
    depth_map = np.ones((8, 8), dtype=np.float32)
    detections = [
        {"bbox": [1, 1, 4, 4], "label": "person"},
        "bad-detection",
        {"label": "without-bbox"},
    ]

    result = estimator.batch_bbox_to_3d(detections, depth_map)

    assert result is detections
    assert result[0]["depth"] == 1.0
    assert result[1] == "bad-detection"
    assert result[2] == {"label": "without-bbox"}
    assert estimator.batch_bbox_to_3d(SimpleNamespace(), depth_map) == []
