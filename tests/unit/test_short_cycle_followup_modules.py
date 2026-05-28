from __future__ import annotations

import json

import cv2
import numpy as np


def test_data_anonymizer_preserves_empty_target_list_and_skips_bad_detections(tmp_path) -> None:
    from yolov8.data.anonymizer import DataAnonymizer

    image = np.zeros((48, 48, 3), dtype=np.uint8)
    image[8:40, 8:40] = np.indices((32, 32)).sum(axis=0)[:, :, None] * 4
    image_path = tmp_path / "frame.jpg"
    out_path = tmp_path / "redacted.jpg"
    cv2.imwrite(str(image_path), image)

    assert DataAnonymizer(target_classes=[]).anonymize_image(
        str(image_path),
        [{"cls": 0, "box": [8, 8, 40, 40]}],
        str(out_path),
    ) is False
    assert not out_path.exists()

    anonymizer = DataAnonymizer(target_classes=[0])
    assert anonymizer.anonymize_image(
        str(image_path),
        [
            {},
            {"cls": "bad", "box": [0, 0, 4, 4]},
            {"cls": 1, "box": [8, 8, 40, 40]},
            {"cls": 0, "box": ["nan", 8, 40, 40]},
            {"cls": 0, "box": [-4, -4, 40, 40]},
        ],
        str(out_path),
    ) is True

    redacted = cv2.imread(str(out_path))
    assert redacted is not None
    assert not np.array_equal(redacted[8:40, 8:40], image[8:40, 8:40])


def test_format_ingester_skips_malformed_coco_records_and_invalid_boxes(tmp_path) -> None:
    from yolov8.data.format_ingester import FormatIngester

    coco_path = tmp_path / "instances.json"
    out_dir = tmp_path / "labels"
    coco_path.write_text(
        json.dumps(
            {
                "categories": [{"id": 7, "name": "person"}, {"name": "broken"}],
                "images": [
                    {"id": 1, "file_name": "a.jpg", "width": 100, "height": 50},
                    {"id": 2, "file_name": "bad.jpg", "width": 0, "height": 50},
                    {"id": 3, "file_name": "bad2.jpg", "width": "wide", "height": 50},
                    {"file_name": "missing-id.jpg", "width": 100, "height": 50},
                ],
                "annotations": [
                    {"image_id": 1, "category_id": 7, "bbox": [-10, 5, 60, 20]},
                    {"image_id": 1, "category_id": 7, "bbox": [10, 10, -5, 20]},
                    {"image_id": 1, "category_id": 7, "bbox": ["bad", 10, 5, 20]},
                    {"image_id": 99, "category_id": 7, "bbox": [0, 0, 5, 5]},
                    {"image_id": 1, "category_id": 7},
                ],
            }
        ),
        encoding="utf-8",
    )

    result = FormatIngester().convert_coco_to_yolo(str(coco_path), str(out_dir))
    label_file = out_dir / "a.txt"

    assert result["success"] == 1
    assert result["classes_detected"] == {"person": 0}
    assert label_file.read_text(encoding="utf-8").strip() == "0 0.250000 0.300000 0.500000 0.400000"


def test_bev_aligner_rejects_invalid_geometry_without_breaking_scene_update() -> None:
    from yolov8.core.experimental.multi_view_aligner import BEVAligner

    aligner = BEVAligner()
    aligner.register_camera("cam-a", np.eye(3))
    aligner.register_camera("singular", np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]))

    assert aligner.project_to_global("cam-a", ["bad", 2.0]) is None
    assert aligner.project_to_global("cam-a", [1.0]) is None
    assert aligner.project_to_global("singular", [1.0, 2.0]) is None

    scene = aligner.update_global_scene(
        {
            "cam-a": [
                {"id": "ok", "box": ["0", "0", "10", "20"], "class": "person"},
                {"id": "missing-box", "class": "person"},
                {"id": "flat", "box": [10, 0, 5, 10], "class": "person"},
                {"id": "nan", "box": [0, 0, float("nan"), 10], "class": "person"},
            ],
            "unknown": [{"id": "skip", "box": [0, 0, 10, 20], "class": "forklift"}],
            "singular": [{"id": "skip2", "box": [0, 0, 10, 20], "class": "forklift"}],
        }
    )

    assert scene == [{"global_id": "cam-a_ok", "pos": [5.0, 20.0], "class": "person"}]
