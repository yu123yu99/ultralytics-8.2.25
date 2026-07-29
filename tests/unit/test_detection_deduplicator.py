from __future__ import annotations

import numpy as np
import pytest
import torch

from ultralytics.engine.results import Results
from yolov8.utils import detection_deduplicator as deduplication_module
from yolov8.utils.detection_deduplicator import (
    DeduplicationConfig,
    Detection,
    DetectionDeduplicator,
    SmartDetectionDeduplicator,
    create_detection_deduplicator,
    create_smart_detection_deduplicator,
)


def _detection(
    box: list[float],
    confidence: float,
    class_id: int = 0,
    source_index: int = -1,
) -> Detection:
    return Detection(
        box=np.asarray(box, dtype=float),
        confidence=confidence,
        class_id=class_id,
        class_name=f"class-{class_id}",
        source_index=source_index,
    )


@pytest.mark.parametrize("name", ["iou_threshold", "conf_threshold"])
@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf")])
def test_detection_deduplicator_rejects_invalid_thresholds(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        DetectionDeduplicator(**{name: value})


def test_detection_deduplicator_rejects_boolean_threshold() -> None:
    with pytest.raises(TypeError, match="iou_threshold"):
        DetectionDeduplicator(iou_threshold=True)


def test_box_normalization_supports_tensor_like_values_and_conversion_failures() -> None:
    tensor = torch.tensor([0, 0, 2, 2], device="cpu")

    assert deduplication_module._as_box_array(tensor).tolist() == [0.0, 0.0, 2.0, 2.0]

    class InvalidArray:
        def __array__(self, dtype=None):
            raise ValueError("invalid array")

    assert deduplication_module._as_box_array(InvalidArray()) is None


def test_deduplicate_tracks_low_confidence_and_overlapping_removals() -> None:
    deduplicator = DetectionDeduplicator(iou_threshold=0.5, conf_threshold=0.25)
    highest = _detection([0, 0, 10, 10], 0.9, source_index=0)
    overlap = _detection([1, 1, 10, 10], 0.7, source_index=1)
    low_confidence = _detection([20, 20, 30, 30], 0.1, source_index=2)

    result = deduplicator.deduplicate([highest, overlap, low_confidence])

    assert result.original_count == 3
    assert result.deduplicated_count == 1
    assert result.removed_count == 2
    assert {item.source_index for item in result.removed_detections} == {1, 2}
    assert deduplicator.get_statistics() == {
        "total_deduplications": 1,
        "total_removed": 2,
        "average_removed_per_dedup": 2.0,
    }


def test_deduplicate_all_filtered_updates_statistics() -> None:
    deduplicator = DetectionDeduplicator(conf_threshold=0.5)
    detections = [_detection([0, 0, 2, 2], 0.1), _detection([3, 3, 5, 5], 0.2)]

    result = deduplicator.deduplicate(detections)

    assert result.removed_count == 2
    assert result.removed_detections == detections
    assert deduplicator.get_statistics()["total_deduplications"] == 1
    assert deduplicator.get_statistics()["total_removed"] == 2


def test_empty_deduplication_does_not_change_statistics() -> None:
    deduplicator = DetectionDeduplicator()

    result = deduplicator.deduplicate([])

    assert result == deduplication_module.DeduplicationResult(0, 0, 0, [])
    assert deduplicator.get_statistics()["total_deduplications"] == 0
    assert deduplicator._nms_deduplicate([]) == ([], [])


def test_deduplicate_respects_class_boundaries() -> None:
    deduplicator = DetectionDeduplicator(iou_threshold=0.1, class_aware=True)
    result = deduplicator.deduplicate(
        [
            _detection([0, 0, 10, 10], 0.9, class_id=0),
            _detection([0, 0, 10, 10], 0.8, class_id=1),
        ]
    )

    assert result.deduplicated_count == 2
    assert result.removed_count == 0


def test_deduplicate_can_ignore_classes_and_preserve_input_priority() -> None:
    deduplicator = DetectionDeduplicator(
        iou_threshold=0.5,
        class_aware=False,
        keep_highest_conf=False,
    )
    first = _detection([0, 0, 10, 10], 0.6, class_id=0, source_index=0)
    higher_later = _detection([1, 1, 10, 10], 0.9, class_id=1, source_index=1)
    unrelated = _detection([20, 20, 30, 30], 0.8, class_id=1, source_index=2)

    result = deduplicator.deduplicate([first, higher_later, unrelated])

    assert result.removed_detections == [higher_later]
    assert result.deduplicated_count == 2


def test_nms_skips_candidate_already_removed_by_an_earlier_box() -> None:
    deduplicator = DetectionDeduplicator(iou_threshold=0.2)
    first = _detection([0, 0, 10, 10], 0.9)
    second = _detection([7, 0, 17, 10], 0.8)
    third = _detection([4, 0, 14, 10], 0.7)

    kept, removed = deduplicator._nms_deduplicate([first, second, third])

    assert kept == [first, second]
    assert removed == [third]


@pytest.mark.parametrize(
    ("box1", "box2"),
    [
        ([0, 0, 1], [0, 0, 1, 1]),
        ([1, 0, 0, 1], [0, 0, 1, 1]),
        ([0, 0, float("nan"), 1], [0, 0, 1, 1]),
    ],
)
def test_iou_returns_zero_for_invalid_boxes(box1: list[float], box2: list[float]) -> None:
    assert DetectionDeduplicator._calculate_iou(box1, box2) == 0.0
    assert SmartDetectionDeduplicator.calculate_iou(box1, box2) == 0.0


def test_iou_returns_zero_for_disjoint_boxes() -> None:
    assert DetectionDeduplicator._calculate_iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0.0


def test_deduplicate_yolo_results_returns_filtered_result() -> None:
    original = Results(
        orig_img=np.zeros((32, 32, 3), dtype=np.uint8),
        path="sample.jpg",
        names={0: "person"},
        boxes=np.asarray(
            [
                [0, 0, 10, 10, 0.9, 0],
                [1, 1, 10, 10, 0.7, 0],
                [20, 20, 30, 30, 0.1, 0],
            ],
            dtype=np.float32,
        ),
    )

    filtered = DetectionDeduplicator(iou_threshold=0.5, conf_threshold=0.25).deduplicate_yolo_results(original)

    assert filtered is not original
    assert len(original.boxes) == 3
    assert len(filtered.boxes) == 1
    assert float(filtered.boxes.conf[0]) == pytest.approx(0.9)


def test_deduplicate_yolo_results_without_removals_supports_sequence_names() -> None:
    original = Results(
        orig_img=np.zeros((8, 8, 3), dtype=np.uint8),
        path="sample.jpg",
        names=["person"],
        boxes=np.asarray([[0, 0, 4, 4, 0.9, 0]], dtype=np.float32),
    )

    assert DetectionDeduplicator().deduplicate_yolo_results(original) is original


def test_deduplicate_yolo_results_handles_missing_names() -> None:
    original = Results(
        orig_img=np.zeros((8, 8, 3), dtype=np.uint8),
        path="sample.jpg",
        names={0: "person"},
        boxes=np.asarray([[0, 0, 4, 4, 0.9, 0]], dtype=np.float32),
    )
    original.names = None

    assert DetectionDeduplicator().deduplicate_yolo_results(original) is original


def test_deduplicate_yolo_results_preserves_malformed_or_failing_results() -> None:
    class MalformedBox:
        xyxy = [[0, 0, 1]]

    class MalformedBoxes:
        def __len__(self):
            return 1

        def __getitem__(self, index):
            return MalformedBox()

    class FailingBoxes:
        def __len__(self):
            raise RuntimeError("unavailable")

    malformed = type("MalformedResult", (), {"boxes": MalformedBoxes(), "names": {}})()
    failing = type("FailingResult", (), {"boxes": FailingBoxes(), "names": {}})()
    deduplicator = DetectionDeduplicator()

    assert deduplicator.deduplicate_yolo_results(malformed) is malformed
    assert deduplicator.deduplicate_yolo_results(failing) is failing


def test_deduplicate_yolo_results_without_boxes_is_unchanged() -> None:
    marker = object()
    assert DetectionDeduplicator().deduplicate_yolo_results(marker) is marker


@pytest.mark.parametrize(
    "kwargs",
    [
        {"iou_threshold": -0.1},
        {"confidence_threshold": 1.1},
        {"time_window": -1.0},
        {"time_window": float("nan")},
    ],
)
def test_smart_config_rejects_invalid_values(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        DeduplicationConfig(**kwargs)


def test_smart_config_rejects_boolean_time_window() -> None:
    with pytest.raises(TypeError, match="time_window"):
        DeduplicationConfig(time_window=True)


def test_smart_deduplicator_accepts_numpy_boxes_and_uses_all_thresholds() -> None:
    deduplicator = SmartDetectionDeduplicator(
        DeduplicationConfig(
            iou_threshold=0.5,
            confidence_threshold=0.2,
            time_window=1.0,
            class_specific=True,
        )
    )
    detections = [
        {
            "bbox": np.asarray([0, 0, 10, 10]),
            "confidence": 0.9,
            "class_id": 0,
            "timestamp": 10.0,
        },
        {
            "bbox": np.asarray([1, 1, 10, 10]),
            "confidence": 0.8,
            "class_id": 0,
            "timestamp": 10.5,
        },
        {
            "bbox": [1, 1, 10, 10],
            "confidence": 0.4,
            "class_id": 0,
            "timestamp": 10.5,
        },
        {
            "bbox": [1, 1, 10, 10],
            "confidence": 0.85,
            "class_id": 0,
            "timestamp": 12.0,
        },
    ]

    result = deduplicator.deduplicate(detections)

    assert result == [detections[0], detections[2], detections[3]]
    assert deduplicator.get_statistics() == {
        "total_detections": 4,
        "deduplicated_count": 1,
        "deduplication_rate": 0.25,
    }


def test_smart_deduplicator_empty_and_invalid_timestamp_contracts() -> None:
    deduplicator = SmartDetectionDeduplicator()

    assert deduplicator.deduplicate([]) == []
    with pytest.raises(ValueError, match="timestamp"):
        deduplicator.deduplicate([{"bbox": [0, 0, 1, 1]}], timestamp=float("inf"))


def test_smart_deduplicator_without_class_groups_preserves_invalid_boxes() -> None:
    deduplicator = SmartDetectionDeduplicator(
        DeduplicationConfig(class_specific=False, keep_highest_confidence=False)
    )
    invalid = {"bbox": [0, 0, 1], "confidence": 0.8, "class_id": 0}
    first = {"box": [0, 0, 10, 10], "confidence": 0.8, "class_id": 0}
    duplicate = {"xyxy": [1, 1, 10, 10], "confidence": 0.7, "class_id": 1}

    result = deduplicator.deduplicate([invalid, first, duplicate], timestamp=10.0)

    assert result == [invalid, first]


def test_smart_deduplicator_non_grouped_all_invalid_keeps_input() -> None:
    invalid = {"bbox": None, "confidence": 0.8, "class_id": 0}
    deduplicator = SmartDetectionDeduplicator(DeduplicationConfig(class_specific=False))

    assert deduplicator.deduplicate([invalid]) == [invalid]


def test_smart_deduplicator_preserves_malformed_entries() -> None:
    malformed = {"bbox": None, "confidence": "invalid", "class_id": "invalid"}
    valid = {"bbox": [0, 0, 2, 2], "confidence": 0.8, "class_id": 0}

    assert SmartDetectionDeduplicator().deduplicate([malformed, valid]) == [malformed, valid]


def test_factories_create_expected_types() -> None:
    assert isinstance(create_detection_deduplicator(), DetectionDeduplicator)
    assert isinstance(create_smart_detection_deduplicator(), SmartDetectionDeduplicator)
