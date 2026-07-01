from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class DictConfig:
    def __init__(self, values: dict | None = None) -> None:
        self._values = values or {}

    def get(self, key, default=None):
        return self._values.get(key, default)


def _write_encoded_image(path: Path) -> None:
    success, encoded = cv2.imencode(".jpg", np.zeros((24, 24, 3), dtype=np.uint8))
    assert success
    path.write_bytes(encoded.tobytes())


def _create_dataset(root: Path, suffix: str = ".RAWIMG") -> Path:
    images = root / "images"
    labels = root / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    image_path = images / f"sample{suffix}"
    _write_encoded_image(image_path)
    (labels / "sample.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    return image_path


def test_media_and_rtsp_classification_use_shared_image_extensions(monkeypatch) -> None:
    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", "RAWIMG")

    from yolov8.core.rtsp_stream_manager import _is_static_image
    from yolov8.utils.media_sources import is_image_source

    assert is_image_source("capture.RAWIMG") is True
    assert _is_static_image("capture.RAWIMG") is True


def test_media_and_core_loader_discover_shared_image_extensions(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")
    image_path = tmp_path / "nested" / "capture.RAWIMG"
    image_path.parent.mkdir()
    image_path.write_bytes(b"image")

    from yolov8.core.data.image_data_loader import ImageDataLoader
    from yolov8.utils.media_sources import iter_image_files

    loader = ImageDataLoader(tmp_path, config=DictConfig())

    assert iter_image_files(tmp_path) == [image_path]
    assert loader.get_file_list() == [str(image_path)]


def test_result_image_path_uses_shared_extension_for_suffixless_source(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")

    from yolov8.utils.media_sources import result_image_path

    assert result_image_path("capture", tmp_path) == tmp_path / "capture_pred.rawimg"


def test_input_validator_uses_shared_extensions_for_files_and_datasets(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", "rawimg")
    image_path = _create_dataset(tmp_path)

    from yolov8.utils.data.input_validator import InputValidator

    validator = InputValidator()

    assert validator.validate_image_file(image_path) == (True, "")
    assert validator.validate_dataset_structure(tmp_path / "images", tmp_path / "labels") == (True, [])


def test_training_cache_policy_counts_shared_image_extensions(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")
    train_dir = tmp_path / "images" / "train"
    train_dir.mkdir(parents=True)
    for index in range(2):
        (train_dir / f"sample_{index}.rawimg").write_bytes(b"image")
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("path: .\ntrain: images/train\n", encoding="utf-8")

    from yolov8.utils.training_cache_policy import analyze_disk_cache_policy

    policy = analyze_disk_cache_policy(
        "disk",
        data_yaml,
        min_images_for_fallback=1,
    )

    assert policy.image_count == 2
    assert policy.fallback_applied is True


def test_primary_dataset_validator_uses_shared_image_extensions(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")
    _create_dataset(tmp_path)

    from yolov8.data.validators.dataset_validator import DatasetValidator

    report = DatasetValidator(
        DictConfig({"data.dataset_path": str(tmp_path), "data.num_classes": 1})
    ).validate()

    assert report["total_images"] == 1


def test_purity_dataset_validator_uses_shared_image_extensions(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")
    _create_dataset(tmp_path)

    from yolov8.data.dataset_validator import DatasetPurityValidator

    report = DatasetPurityValidator(
        cfg=DictConfig({"data.dataset_path": str(tmp_path), "data.num_classes": 1})
    ).validate_strict()

    assert report["total_images"] == 1


def test_utility_dataset_validator_uses_shared_image_extensions(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", ".rawimg")
    _create_dataset(tmp_path)

    from yolov8.utils.data.dataset_validator import DatasetValidator

    report = DatasetValidator(DictConfig()).validate_dataset(str(tmp_path))

    assert report.summary["total_images"] == 1
