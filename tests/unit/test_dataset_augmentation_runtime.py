from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from yolov8.data.dataset_augmentation_config import DatasetAugmentationSettings
from yolov8.data.dataset_augmentation_store import DatasetAugmentationStore
from yolov8.data.dataset_augmenter import DatasetAugmenter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATHS = (
    PROJECT_ROOT / "config.yaml",
    PROJECT_ROOT / "config.example.yaml",
    PROJECT_ROOT / "config.yaml.stable",
    PROJECT_ROOT / "yolov8" / "config.yaml",
    PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
)


def _cfg(**values) -> dict:
    return {"data_augmentation": values}


def _write_sample(
    images: Path,
    labels: Path,
    relative: str,
    label: str = "0 0.250000 0.500000 0.200000 0.300000\n",
) -> tuple[Path, Path]:
    image_path = images / relative
    label_path = labels / Path(relative).with_suffix(".txt")
    image_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    frame = np.zeros((20, 30, 3), dtype=np.uint8)
    frame[:, :15] = (255, 0, 0)
    frame[:, 15:] = (0, 255, 0)
    assert cv2.imwrite(str(image_path), frame)
    label_path.write_text(label, encoding="utf-8")
    return image_path, label_path


def _disabled_operations(**enabled: bool) -> dict[str, bool]:
    operations = {
        "flip_h": False,
        "flip_v": False,
        "rotate": False,
        "bright": False,
        "hsv": False,
        "noise": False,
        "blur": False,
        "scale": False,
        "cutout": False,
        "mosaic": False,
    }
    operations.update(enabled)
    return operations


def test_augmentation_config_is_synchronized_and_constructor_has_no_side_effects(
    tmp_path,
) -> None:
    blocks = [
        yaml.safe_load(path.read_text(encoding="utf-8"))["data_augmentation"]
        for path in CONFIG_PATHS
    ]
    assert all(block == blocks[0] for block in blocks[1:])
    for invalid in ("..", "CON", "bad:name.json", "trailing."):
        with pytest.raises(ValueError, match="safe filename"):
            DatasetAugmentationSettings.from_config(
                _cfg(manifest_filename=invalid)
            )

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    augmenter = DatasetAugmenter(str(images), str(labels))
    assert augmenter.output_images_dir.exists() is False
    assert augmenter.output_labels_dir.exists() is False


def test_augmentation_preserves_nested_paths_and_reuses_verified_output(tmp_path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    _write_sample(images, labels, "line-a/same.jpg")
    _write_sample(images, labels, "line-b/same.jpg", label="")
    output = tmp_path / "generated"
    progress: list[tuple[int, int]] = []
    cfg = _cfg(flip_h_probability=1.0)
    augmenter = DatasetAugmenter(
        str(images),
        str(labels),
        output_dir=str(output),
        operations=_disabled_operations(flip_h=True),
        cfg=cfg,
    )

    result = augmenter.augment_dataset(
        num_augmentations_per_image=1,
        copy_original=True,
        progress=lambda current, total: progress.append((current, total)),
    )

    assert result["success"] is True
    assert result["augmented_images"] == 2
    assert result["copied_images"] == 2
    assert (output / "images" / "line-a" / "same.jpg").is_file()
    assert (output / "images" / "line-b" / "same_aug0.jpg").is_file()
    flipped = (output / "labels" / "line-a" / "same_aug0.txt").read_text(
        encoding="utf-8"
    )
    assert flipped.split() == ["0", "0.750000", "0.500000", "0.200000", "0.300000"]
    assert (output / "labels" / "line-b" / "same_aug0.txt").read_bytes() == b""
    assert progress == [(1, 4), (2, 4), (3, 4), (4, 4)]
    manifest = json.loads(
        (output / "labels" / "augmentation_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(manifest["artifacts"]) == 8

    reused = augmenter.augment_dataset(1, True)
    assert reused["success"] is True
    assert reused["status"] == "unchanged"


def test_augmentation_rejects_collisions_missing_and_invalid_labels(tmp_path) -> None:
    images = tmp_path / "collision_images"
    labels = tmp_path / "collision_labels"
    _write_sample(images, labels, "same.jpg")
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    assert cv2.imwrite(str(images / "same.png"), frame)
    collision_output = tmp_path / "collision_output"
    collision = DatasetAugmenter(
        str(images), str(labels), output_dir=str(collision_output)
    ).augment_dataset(1, False)
    assert collision["success"] is False
    assert "colliding" in collision["error"].casefold()
    assert not collision_output.exists()

    missing_images = tmp_path / "missing_images"
    missing_labels = tmp_path / "missing_labels"
    image, label = _write_sample(missing_images, missing_labels, "sample.jpg")
    label.unlink()
    missing_output = tmp_path / "missing_output"
    missing = DatasetAugmenter(
        str(missing_images), str(missing_labels), output_dir=str(missing_output)
    ).augment_dataset(1, False)
    assert missing["success"] is False
    assert "missing" in missing["error"].casefold()
    assert image.is_file()
    assert not missing_output.exists()

    invalid_images = tmp_path / "invalid_images"
    invalid_labels = tmp_path / "invalid_labels"
    _write_sample(invalid_images, invalid_labels, "sample.jpg", "0 1.5 0.5 0.2 0.2\n")
    invalid_output = tmp_path / "invalid_output"
    invalid = DatasetAugmenter(
        str(invalid_images), str(invalid_labels), output_dir=str(invalid_output)
    ).augment_dataset(1, False)
    assert invalid["success"] is False
    assert "invalid yolo" in invalid["error"].casefold()
    assert not invalid_output.exists()


def test_augmentation_encoding_failure_source_mutation_and_cancel_are_clean(
    monkeypatch, tmp_path
) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    _, label = _write_sample(images, labels, "a.jpg")
    _write_sample(images, labels, "b.jpg")

    encode_output = tmp_path / "encode_output"
    monkeypatch.setattr(cv2, "imencode", lambda *_args, **_kwargs: (False, None))
    encoded = DatasetAugmenter(
        str(images), str(labels), output_dir=str(encode_output)
    ).augment_dataset(1, False)
    assert encoded["success"] is False
    assert "encode" in encoded["error"].casefold()
    assert not encode_output.exists()
    monkeypatch.undo()

    mutation_output = tmp_path / "mutation_output"
    augmenter = DatasetAugmenter(
        str(images), str(labels), output_dir=str(mutation_output)
    )
    original = augmenter._apply_operations
    calls = 0

    def mutate(*args, **kwargs):
        nonlocal calls
        calls += 1
        result = original(*args, **kwargs)
        if calls == 1:
            label.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        return result

    monkeypatch.setattr(augmenter, "_apply_operations", mutate)
    changed = augmenter.augment_dataset(1, False)
    assert changed["success"] is False
    assert "changed before commit" in changed["error"].casefold()
    assert not mutation_output.exists()

    label.write_text("0 0.250000 0.500000 0.200000 0.300000\n", encoding="utf-8")
    cancel_output = tmp_path / "cancel_output"
    cancelled = False

    def on_progress(_current: int, _total: int) -> None:
        nonlocal cancelled
        cancelled = True

    result = DatasetAugmenter(
        str(images), str(labels), output_dir=str(cancel_output)
    ).augment_dataset(
        1,
        False,
        progress=on_progress,
        should_cancel=lambda: cancelled,
    )
    assert result["success"] is False
    assert "cancelled" in result["error"].casefold()
    assert not cancel_output.exists()


def test_augmentation_tamper_requires_overwrite_and_removes_stale(tmp_path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    _write_sample(images, labels, "sample.jpg")
    output = tmp_path / "generated"
    augmenter = DatasetAugmenter(str(images), str(labels), output_dir=str(output))
    assert augmenter.augment_dataset(1, False)["success"] is True
    generated = output / "images" / "sample_aug0.jpg"
    generated.write_bytes(b"tampered")
    stale = output / "labels" / "stale.txt"
    stale.write_text("stale", encoding="utf-8")

    blocked = augmenter.augment_dataset(1, False)
    assert blocked["success"] is False
    assert generated.read_bytes() == b"tampered"

    repaired = augmenter.augment_dataset(1, False, overwrite=True)
    assert repaired["success"] is True
    assert generated.read_bytes() != b"tampered"
    assert not stale.exists()


class _FailLabelInstallStore(DatasetAugmentationStore):
    @classmethod
    def _replace_with_retry(
        cls,
        source: Path,
        destination: Path,
        *,
        attempts: int,
        delay_seconds: float,
    ) -> None:
        if source.name == "labels" and destination.name == "out_labels":
            raise OSError("injected augmentation label install failure")
        super()._replace_with_retry(
            source,
            destination,
            attempts=attempts,
            delay_seconds=delay_seconds,
        )


def test_augmentation_install_failure_restores_both_existing_outputs(tmp_path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    _write_sample(images, labels, "sample.jpg")
    output_images = tmp_path / "out_images"
    output_labels = tmp_path / "out_labels"
    output_images.mkdir()
    output_labels.mkdir()
    image_marker = output_images / "original.jpg"
    label_marker = output_labels / "original.txt"
    image_marker.write_bytes(b"original-image")
    label_marker.write_text("original-label", encoding="utf-8")
    augmenter = DatasetAugmenter(
        str(images),
        str(labels),
        output_images_dir=str(output_images),
        output_labels_dir=str(output_labels),
        store=_FailLabelInstallStore(),
    )

    result = augmenter.augment_dataset(1, False, overwrite=True)

    assert result["success"] is False
    assert "injected augmentation label install failure" in result["error"]
    assert list(output_images.iterdir()) == [image_marker]
    assert list(output_labels.iterdir()) == [label_marker]
    assert image_marker.read_bytes() == b"original-image"
    assert label_marker.read_text(encoding="utf-8") == "original-label"


def test_augmentation_scale_and_mosaic_keep_valid_detection_geometry(tmp_path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    for index in range(4):
        _write_sample(
            images,
            labels,
            f"sample-{index}.jpg",
            "0 0.500000 0.500000 0.200000 0.200000\n",
        )

    scale_output = tmp_path / "scaled"
    scaled = DatasetAugmenter(
        str(images),
        str(labels),
        output_dir=str(scale_output),
        operations=_disabled_operations(scale=True),
        cfg=_cfg(scale_min=0.5, scale_max=0.5),
    ).augment_dataset(1, False)
    assert scaled["success"] is True
    scaled_values = (
        scale_output / "labels" / "sample-0_aug0.txt"
    ).read_text(encoding="utf-8").split()
    assert scaled_values == ["0", "0.500000", "0.500000", "0.100000", "0.100000"]

    mosaic_output = tmp_path / "mosaic"
    mosaic = DatasetAugmenter(
        str(images),
        str(labels),
        output_dir=str(mosaic_output),
        operations=_disabled_operations(mosaic=True),
    ).augment_dataset(1, False)
    assert mosaic["success"] is True
    rows = (
        mosaic_output / "labels" / "sample-0_aug0.txt"
    ).read_text(encoding="utf-8").splitlines()
    assert len(rows) == 4
    for row in rows:
        _, center_x, center_y, width, height = row.split()
        assert 0.0 < float(center_x) < 1.0
        assert 0.0 < float(center_y) < 1.0
        assert float(width) == pytest.approx(0.1)
        assert float(height) == pytest.approx(0.1)
