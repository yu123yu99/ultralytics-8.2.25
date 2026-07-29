from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from yolov8.data.label_cleaner import LabelCleaner
from yolov8.data.label_cleaner_config import (
    LabelCleanerSettings,
    load_label_cleaner_settings,
)


ROOT = Path(__file__).resolve().parents[2]
CANONICAL_CONFIGS = (
    ROOT / "config.yaml",
    ROOT / "config.example.yaml",
    ROOT / "config.yaml.stable",
    ROOT / "yolov8" / "config.yaml",
    ROOT / "yolov8" / "config" / "default_config.yaml",
)


class FlatConfig:
    def __init__(self, values: dict[str, object]) -> None:
        self.values = values

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class KeywordConfig(FlatConfig):
    def get(self, key: str, *, default=None):
        return self.values.get(key, default)


class Scalar:
    def __init__(self, value: float) -> None:
        self.value = value

    def item(self) -> float:
        return self.value


class ArrayValue:
    def __init__(self, values) -> None:
        self.values = np.asarray(values, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self) -> np.ndarray:
        return self.values


class Box:
    def __init__(self, class_id: int, xyxy, confidence: float = 0.9) -> None:
        self.cls = Scalar(class_id)
        self.conf = Scalar(confidence)
        self.xyxy = [ArrayValue(xyxy)]


def config_values(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "label_cleaner.device": "auto",
        "label_cleaner.confidence_threshold": 0.5,
        "label_cleaner.iou_shift_threshold": 0.6,
        "label_cleaner.missing_iou_threshold": 0.2,
        "label_cleaner.class_match_iou_threshold": 0.5,
        "label_cleaner.shutdown_timeout_ms": 3000,
    }
    values.update(overrides)
    return values


def settings(**overrides: object) -> LabelCleanerSettings:
    return LabelCleanerSettings.from_config(FlatConfig(config_values(**overrides)))


def write_image(path: Path, value: int = 80) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(
        str(path),
        np.full((100, 100, 3), value, dtype=np.uint8),
    )


def test_canonical_configs_share_label_cleaner_contract() -> None:
    sections = []
    for path in CANONICAL_CONFIGS:
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        sections.append(data["label_cleaner"])
    assert all(section == sections[0] for section in sections[1:])


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("label_cleaner.device", ""),
        ("label_cleaner.confidence_threshold", -0.1),
        ("label_cleaner.iou_shift_threshold", 1.1),
        ("label_cleaner.missing_iou_threshold", True),
        ("label_cleaner.class_match_iou_threshold", "0.5"),
        ("label_cleaner.shutdown_timeout_ms", 0),
    ],
)
def test_settings_reject_invalid_values(key: str, value: object) -> None:
    with pytest.raises(ValueError):
        LabelCleanerSettings.from_config(
            FlatConfig(config_values(**{key: value}))
        )


def test_settings_require_values_and_support_default_loader(monkeypatch) -> None:
    values = config_values()
    assert LabelCleanerSettings.from_config(KeywordConfig(values)).device == "auto"
    del values["label_cleaner.device"]
    with pytest.raises(KeyError, match="device"):
        LabelCleanerSettings.from_config(FlatConfig(values))

    monkeypatch.setattr(
        "yolov8.utils.common.env_config.get_config_manager",
        lambda: FlatConfig(config_values()),
    )
    assert load_label_cleaner_settings().shutdown_timeout_ms == 3000


def test_constructor_injects_or_loads_exactly_one_teacher_model(monkeypatch) -> None:
    def teacher(*_args, **_kwargs):
        return []

    cleaner = LabelCleaner(model=teacher, settings=settings())
    assert cleaner.model is teacher

    with pytest.raises(TypeError, match="callable"):
        LabelCleaner(model=object(), settings=settings())
    with pytest.raises(ValueError, match="device"):
        LabelCleaner(model=teacher, device="", settings=settings())
    with pytest.raises(ValueError, match="teacher_model_path"):
        LabelCleaner(settings=settings())

    calls = []
    monkeypatch.setattr(
        "yolov8.utils.model_manager.model_manager.get_model",
        lambda path, device: calls.append((path, device)) or teacher,
    )
    loaded = LabelCleaner(" teacher.pt ", device="cuda:0", settings=settings())
    assert loaded.model is teacher
    assert calls == [("teacher.pt", "cuda:0")]

    monkeypatch.setattr(
        "yolov8.utils.model_manager.model_manager.get_model",
        lambda *_args, **_kwargs: object(),
    )
    with pytest.raises(TypeError, match="loaded teacher"):
        LabelCleaner("teacher.pt", settings=settings())


def test_label_parser_rejects_invalid_rows_and_clips_valid_boxes(tmp_path: Path) -> None:
    label_path = tmp_path / "sample.txt"
    label_path.write_text(
        "\n".join(
            [
                "0 0.5 0.5 0.2 0.4",
                "bad 0.5 0.5 0.2 0.4",
                "1 1.2 0.5 0.2 0.2",
                "-1 0.5 0.5 0.2 0.2",
                "2 0.0 0.0 0.4 0.4",
                "short row",
            ]
        ),
        encoding="utf-8",
    )
    cleaner = LabelCleaner(model=lambda *_args, **_kwargs: [], settings=settings())
    assert cleaner._read_yolo_labels(tmp_path / "missing.txt", 100, 200) == []
    assert cleaner._read_yolo_labels(label_path, 100, 200) == [
        (0, 40.0, 60.0, 60.0, 140.0),
        (2, 0.0, 0.0, 20.0, 40.0),
    ]


def test_iou_label_path_and_prediction_conversion_helpers(tmp_path: Path) -> None:
    box = (0, 0.0, 0.0, 10.0, 10.0)
    assert LabelCleaner._calculate_iou(box, box) == pytest.approx(1.0)
    assert LabelCleaner._calculate_iou(box, (0, 20.0, 20.0, 10.0, 10.0)) == 0.0

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    image = images / "nested" / "sample.jpg"
    mirrored = labels / "nested" / "sample.txt"
    flat = labels / "sample.txt"
    image.parent.mkdir(parents=True)
    mirrored.parent.mkdir(parents=True)
    flat.write_text("", encoding="utf-8")
    assert LabelCleaner._label_path(image, images, labels) == flat
    mirrored.write_text("", encoding="utf-8")
    assert LabelCleaner._label_path(image, images, labels) == mirrored

    result = SimpleNamespace(
        boxes=[
            Box(0, [1, 2, 3, 4]),
            Box(1, [1, 2, 3, 4], confidence=0.1),
            Box(2, [1, 2, 3]),
        ]
    )
    assert LabelCleaner._prediction_boxes([], 0.5) == []
    assert LabelCleaner._prediction_boxes([SimpleNamespace(boxes=None)], 0.5) == []
    assert LabelCleaner._prediction_boxes([result], 0.5) == [
        (0, 1.0, 2.0, 3.0, 4.0)
    ]


def test_audit_uses_one_to_one_matching_and_isolates_image_failures(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    write_image(images / "nested" / "sample.jpg", 80)
    write_image(images / "model_error.jpg", 120)
    (images / "broken.jpg").write_bytes(b"not an image")
    (labels / "nested").mkdir(parents=True)
    (labels / "nested" / "sample.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n0 0.75 0.75 0.2 0.2\n",
        encoding="utf-8",
    )

    calls = []

    def teacher(image, **kwargs):
        calls.append(kwargs)
        if int(image[0, 0, 0]) == 120:
            raise RuntimeError("inference failed")
        return [
            SimpleNamespace(
                boxes=[
                    Box(1, [40, 40, 60, 60]),
                    Box(0, [45, 45, 65, 65]),
                    Box(2, [5, 5, 15, 15]),
                    Box(0, [70, 70, 90, 90]),
                ]
            )
        ]

    cleaner = LabelCleaner(model=teacher, settings=settings())
    report = cleaner.audit_dataset(images, labels)

    assert report["total_images"] == 3
    assert report["processed_images"] == 1
    assert report["skipped_images"] == 2
    assert report["class_confusion"] == 1
    assert report["bounding_shift"] == 1
    assert report["missing_labels"] == 2
    assert len(report["errors_by_file"]) == 2
    findings = report["findings_by_file"][str((images / "nested" / "sample.jpg").resolve())]
    assert [finding["type"] for finding in findings] == [
        "class_conf",
        "missing",
        "missing",
        "shift",
    ]
    assert calls and all(call["conf"] == 0.5 for call in calls)


def test_audit_supports_cancellation_and_validates_contract(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    labels.mkdir()
    write_image(images / "a.jpg")
    write_image(images / "b.jpg")
    teacher_calls = []
    cleaner = LabelCleaner(
        model=lambda *_args, **_kwargs: teacher_calls.append(True) or [],
        settings=settings(),
    )
    checks = iter([False, True])
    report = cleaner.audit_dataset(
        images,
        labels,
        should_stop=lambda: next(checks),
    )
    assert report["cancelled"] is True
    assert report["processed_images"] == 1
    assert teacher_calls == [True]

    with pytest.raises(FileNotFoundError, match="image directory"):
        cleaner.audit_dataset(tmp_path / "missing", labels)
    with pytest.raises(FileNotFoundError, match="label directory"):
        cleaner.audit_dataset(images, tmp_path / "missing")
    with pytest.raises(TypeError, match="should_stop"):
        cleaner.audit_dataset(images, labels, should_stop=True)
    with pytest.raises(ValueError, match="conf_thres"):
        cleaner.audit_dataset(images, labels, conf_thres=float("nan"))
    with pytest.raises(ValueError, match="iou_shift_thres"):
        cleaner.audit_dataset(images, labels, iou_shift_thres="0.5")
