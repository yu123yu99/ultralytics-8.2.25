from pathlib import Path

import pytest

from yolov8.core.hard_example_export import (
    collect_validation_images,
    image_to_label_path,
    resolve_validation_image_samples,
)


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fixture")
    return path


def test_resolve_samples_preserves_nested_labels_and_avoids_duplicate_names(tmp_path):
    config_path = tmp_path / "data.yaml"
    config_path.write_text("names: [item]\n", encoding="utf-8")
    first = _touch(tmp_path / "dataset" / "images" / "val" / "cam_a" / "frame.jpg")
    second = _touch(tmp_path / "dataset" / "images" / "val" / "cam_b" / "frame.jpg")
    _touch(tmp_path / "dataset" / "labels" / "val" / "cam_a" / "frame.txt")
    _touch(tmp_path / "dataset" / "labels" / "val" / "cam_b" / "frame.txt")

    samples = resolve_validation_image_samples(
        config_path,
        dataset_checker=lambda *_args, **_kwargs: {
            "val": str(tmp_path / "dataset" / "images" / "val")
        },
    )

    assert [sample.image_path for sample in samples] == [first.resolve(), second.resolve()]
    assert all(sample.label_path.is_file() for sample in samples)
    assert len({sample.output_relative_path for sample in samples}) == 2
    assert all(sample.output_relative_path.name == "frame.jpg" for sample in samples)


def test_collect_validation_images_supports_relative_manifest_and_deduplicates(tmp_path):
    image = _touch(tmp_path / "images" / "sample.png")
    manifest = tmp_path / "splits" / "val.txt"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("../images/sample.png\n../images/sample.png\n", encoding="utf-8")

    assert collect_validation_images([manifest]) == [image.resolve()]


def test_image_to_label_path_replaces_only_images_directory_segment(tmp_path):
    image = tmp_path / "images_project" / "dataset" / "images" / "val" / "sample.jpg"

    assert image_to_label_path(image) == (
        tmp_path / "images_project" / "dataset" / "labels" / "val" / "sample.txt"
    )
    assert image_to_label_path(tmp_path / "plain" / "sample.jpg") == (
        tmp_path / "plain" / "sample.txt"
    )


def test_collect_validation_images_rejects_missing_entry(tmp_path):
    with pytest.raises(FileNotFoundError, match="验证集路径不存在"):
        collect_validation_images([tmp_path / "missing"])
