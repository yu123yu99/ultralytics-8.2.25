from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class OverflowFloat:
    def __float__(self) -> float:
        raise OverflowError("too large")


class LegacyPydanticLikeModel:
    @staticmethod
    def schema() -> dict[str, object]:
        return {"type": "object", "properties": {"ok": {"type": "boolean"}}}

    @staticmethod
    def parse_raw(payload: str):
        return SimpleNamespace(parsed=json.loads(payload))


def test_vlm_schema_parses_generic_fences_and_legacy_models() -> None:
    from yolov8.vlm.vlm_schema import RiskAssessment, VLMSchemaManager

    response = """
    ```
    {"level": "high", "reason": "smoke", "threat_type": "fire"}
    ```
    """

    parsed = VLMSchemaManager.parse_response(RiskAssessment, response)
    legacy_instruction = VLMSchemaManager.get_json_instruction(
        LegacyPydanticLikeModel
    )
    legacy = VLMSchemaManager.parse_response(
        LegacyPydanticLikeModel,
        "prefix {\"ok\": true} suffix",
    )

    assert parsed is not None
    assert parsed.level == "high"
    assert "JSON Schema" in legacy_instruction
    assert legacy.parsed == {"ok": True}


def test_vlm_router_retry_count_handles_overflow() -> None:
    from yolov8.vlm.vlm_router import _coerce_retry_count

    assert _coerce_retry_count(OverflowFloat(), default=4) == 4
    assert _coerce_retry_count("-2", default=4) == 0
    assert _coerce_retry_count("3.9", default=4) == 3


def test_depth_estimators_sanitize_bad_scale_and_overflow_bbox() -> None:
    from yolov8.vision.depth_learning.depth_estimator import DepthEstimator
    from yolov8.vision.depth_utils import (
        enrich_detections_with_3d,
        pixel_to_3d,
    )

    estimator = DepthEstimator(
        DictConfig(
            {
                "vision.depth.output_scale": "bad",
                "vision.depth.device": "cpu",
            }
        )
    )
    depth_map = np.array(
        [
            [0.0, 1.0, 2.0],
            [3.0, np.nan, 4.0],
            [5.0, 6.0, np.inf],
        ],
        dtype=np.float32,
    )

    stats = estimator.get_depth_at_bbox(depth_map, [0, 0, 3, 3])
    overflow_stats = estimator.get_depth_at_bbox(
        depth_map,
        [OverflowFloat(), 0, 2, 2],
    )
    position = pixel_to_3d(1, 1, OverflowFloat(), DictConfig())
    enriched = enrich_detections_with_3d(
        [{"bbox": [0, 0, 3, 3], "class": "person"}],
        depth_map,
        DictConfig(),
        estimator=estimator,
    )

    assert stats["min_depth"] == 1.0
    assert stats["max_depth"] == 6.0
    assert overflow_stats == {
        "min_depth": 0.0,
        "max_depth": 0.0,
        "mean_depth": 0.0,
    }
    assert position == {"x_m": 0.0, "y_m": 0.0, "z_m": 0.0}
    assert enriched[0]["depth"]["mean_depth"] > 0.0
    assert enriched[0]["position_3d"]["z_m"] > 0.0


def test_coco_converter_counts_only_written_label_files(tmp_path) -> None:
    from yolov8.data.coco_converter import COCOToYOLOConverter

    coco_path = tmp_path / "dataset.json"
    coco_path.write_text(
        json.dumps(
            {
                "categories": [{"id": 10, "name": "person"}],
                "images": [
                    {
                        "id": 1,
                        "file_name": "with_ann.jpg",
                        "width": 100,
                        "height": 50,
                    },
                    {
                        "id": 2,
                        "file_name": "without_ann.jpg",
                        "width": 100,
                        "height": 50,
                    },
                ],
                "annotations": [
                    {
                        "image_id": 1,
                        "category_id": 10,
                        "bbox": [10, 5, 20, 10],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    converter = COCOToYOLOConverter(str(coco_path))
    out = tmp_path / "out"
    converter.convert_all(str(out))
    stats = converter.get_statistics()

    assert stats["total_images_converted"] == 1
    assert (out / "labels" / "with_ann.txt").exists()
    assert not (out / "labels" / "without_ann.txt").exists()
    assert converter.convert_image(999, str(out / "missing.txt")) is False
