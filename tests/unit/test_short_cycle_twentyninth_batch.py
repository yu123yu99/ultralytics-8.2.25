from __future__ import annotations

import json
from types import SimpleNamespace

import pytest


class TestLogger:
    def __init__(self) -> None:
        self.debug_messages: list[str] = []
        self.error_messages: list[str] = []
        self.info_messages: list[str] = []
        self.warning_messages: list[str] = []

    def debug(self, message, *args, **_kwargs) -> None:
        self.debug_messages.append(
            str(message) % args if args else str(message)
        )

    def error(self, message, *args, **_kwargs) -> None:
        self.error_messages.append(
            str(message) % args if args else str(message)
        )

    def info(self, message, *args, **_kwargs) -> None:
        self.info_messages.append(
            str(message) % args if args else str(message)
        )

    def warning(self, message, *args, **_kwargs) -> None:
        self.warning_messages.append(
            str(message) % args if args else str(message)
        )


def test_format_ingester_handles_bad_coco_shapes_without_crashing(tmp_path):
    from yolov8.data.format_ingester import FormatIngester

    bad_root = tmp_path / "bad_root.json"
    bad_root.write_text("[]", encoding="utf-8")

    assert FormatIngester().convert_coco_to_yolo(
        str(bad_root),
        str(tmp_path / "bad_labels"),
    ) == {"error": "COCO JSON root must be an object"}

    non_list_sections = tmp_path / "non_list_sections.json"
    non_list_sections.write_text(
        json.dumps(
            {
                "categories": {"id": 1, "name": "person"},
                "images": {"id": 1, "file_name": "frame.jpg"},
                "annotations": {"image_id": 1, "category_id": 1},
            }
        ),
        encoding="utf-8",
    )
    non_list_result = FormatIngester().convert_coco_to_yolo(
        str(non_list_sections),
        str(tmp_path / "non_list_labels"),
    )

    assert non_list_result["success"] == 0
    assert non_list_result["classes_detected"] == {}

    mixed_records = tmp_path / "mixed_records.json"
    mixed_records.write_text(
        json.dumps(
            {
                "categories": ["bad", {"id": 7, "name": " person "}],
                "images": [
                    "bad",
                    {
                        "id": 1,
                        "file_name": "nested/frame.jpg",
                        "width": 100,
                        "height": 50,
                    },
                ],
                "annotations": [
                    "bad",
                    {"image_id": 1, "category_id": 7, "bbox": [0, 0, 10, 10]},
                ],
            }
        ),
        encoding="utf-8",
    )
    mixed_out = tmp_path / "mixed_labels"
    mixed_result = FormatIngester().convert_coco_to_yolo(
        str(mixed_records),
        str(mixed_out),
    )

    assert mixed_result["success"] == 1
    assert mixed_result["classes_detected"] == {"person": 0}
    assert (mixed_out / "nested" / "frame.txt").read_text(
        encoding="utf-8"
    ).strip() == "0 0.050000 0.100000 0.100000 0.200000"


def test_dataset_splitter_validates_sources_and_rates_without_mutation(
    tmp_path,
) -> None:
    from yolov8.data.splitter import DatasetSplitter

    logger = TestLogger()
    splitter = DatasetSplitter(
        str(tmp_path / "missing_images"),
        str(tmp_path / "missing_labels"),
        str(tmp_path / "out"),
    )
    splitter.logger = logger

    assert splitter.load_and_match_files() == ([], [], [])
    assert any(
        "Image directory does not exist" in message
        for message in logger.error_messages
    )

    matched = [
        ("a", "a.jpg", "a.txt"),
        ("b", "b.jpg", "b.txt"),
        ("c", "c.jpg", "c.txt"),
        ("d", "d.jpg", "d.txt"),
    ]
    original = list(matched)

    with pytest.raises(ValueError, match="numeric"):
        splitter.split_data(matched, "bad", 0.5, 0.5)
    with pytest.raises(ValueError, match="finite"):
        splitter.split_data(matched, float("nan"), 0.5, 0.5)
    with pytest.raises(ValueError, match="non-negative"):
        splitter.split_data(matched, -0.1, 0.6, 0.5)
    with pytest.raises(ValueError, match=r"1\.0"):
        splitter.split_data(matched, 0.6, 0.6, 0.0)

    train, val, test = splitter.split_data(
        matched,
        "0.5",
        "0.25",
        "0.25",
        random_seed=3,
    )

    assert matched == original
    assert len(train) == 2
    assert len(val) == 1
    assert len(test) == 1


def test_resource_arbiter_adjustment_publish_failure_is_nonfatal(
    monkeypatch,
) -> None:
    from yolov8.core.experimental import resource_arbiter

    logger = TestLogger()
    monkeypatch.setattr(resource_arbiter, "logger", logger)
    monkeypatch.setattr(
        resource_arbiter,
        "event_bus",
        SimpleNamespace(
            publish=lambda *_args, **_kwargs: (_ for _ in ()).throw(
                RuntimeError("bus down")
            )
        ),
    )

    arbiter = resource_arbiter.ResourceArbiter(
        mem_threshold=0.5,
        compute_threshold=0.5,
    )
    arbiter.register_task("camera-a", priority=1, target_fps=20.0)

    arbiter._apply_throttling()

    assert arbiter.tasks["camera-a"]["current_fps"] == 10.0
    assert any("bus down" in message for message in logger.debug_messages)
