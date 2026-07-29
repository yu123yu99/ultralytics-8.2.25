from __future__ import annotations

import json
from pathlib import Path

import pytest


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)

    def save(self, path: str | Path) -> None:
        Path(path).write_text("deployment: {}\n", encoding="utf-8")


class TestLogger:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.infos: list[str] = []
        self.warnings: list[str] = []

    def error(self, message, *args, **_kwargs) -> None:
        self.errors.append(str(message) % args if args else str(message))

    def info(self, message, *args, **_kwargs) -> None:
        self.infos.append(str(message) % args if args else str(message))

    def warning(self, message, *args, **_kwargs) -> None:
        self.warnings.append(str(message) % args if args else str(message))


def test_packager_validate_and_compress_bad_inputs(monkeypatch, tmp_path):
    from yolov8.deployment import packaging_utils
    from yolov8.deployment.packaging_utils import DeploymentPackager

    packager = DeploymentPackager(DictConfig(), TestLogger())

    invalid = packager.validate_package(None)
    missing = packager.validate_package(tmp_path / "missing")
    plain_file = tmp_path / "not-dir.txt"
    plain_file.write_text("not a package", encoding="utf-8")
    not_dir = packager.validate_package(plain_file)

    assert invalid["critical_issues"] == ["Package path is invalid"]
    assert missing["critical_issues"] == ["Package path does not exist"]
    assert not_dir["critical_issues"] == ["Package path is not a directory"]

    def fail_after_partial_archive(base_name, *_args, **_kwargs):
        Path(f"{base_name}.zip").write_bytes(b"partial")
        raise RuntimeError("zip failed")

    monkeypatch.setattr(
        packaging_utils.shutil,
        "make_archive",
        fail_after_partial_archive,
    )
    old_archive = tmp_path / "pkg.zip"
    old_archive.write_bytes(b"stable archive")
    with pytest.raises(RuntimeError, match="compression failed"):
        packager._compress_package(tmp_path / "pkg", tmp_path, "pkg")
    assert old_archive.read_bytes() == b"stable archive"
    assert not list(tmp_path.glob(".pkg.archive-staging-*.zip"))

    packager._report_validation_issues({"critical_issues": ["bad"]})
    assert " - bad" in packager.logger.errors


def test_coco_converter_preserves_nested_label_paths_and_skips_unknown_image(
    tmp_path,
) -> None:
    from yolov8.data.coco_converter import COCOToYOLOConverter

    coco_path = tmp_path / "instances.json"
    image_dir = tmp_path / "images"
    output_dir = tmp_path / "converted"
    (image_dir / "site-a").mkdir(parents=True)
    (image_dir / "site-b").mkdir(parents=True)
    (image_dir / "site-a" / "same.jpg").write_bytes(b"a")
    (image_dir / "site-b" / "same.jpg").write_bytes(b"b")
    coco_path.write_text(
        json.dumps(
            {
                "categories": [{"id": 1, "name": "person"}],
                "images": [
                    {
                        "id": 1,
                        "file_name": "site-a/same.jpg",
                        "width": 100,
                        "height": 100,
                    },
                    {
                        "id": 2,
                        "file_name": "site-b/same.jpg",
                        "width": 200,
                        "height": 100,
                    },
                ],
                "annotations": [
                    {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]},
                    {"image_id": 2, "category_id": 1, "bbox": [0, 0, 20, 10]},
                    {"image_id": 99, "category_id": 1, "bbox": [0, 0, 5, 5]},
                ],
            }
        ),
        encoding="utf-8",
    )

    converter = COCOToYOLOConverter(str(coco_path))
    converter.logger = TestLogger()
    converter.convert_all(str(output_dir), str(image_dir))

    label_a = output_dir / "labels" / "site-a" / "same.txt"
    label_b = output_dir / "labels" / "site-b" / "same.txt"

    assert 99 not in converter.annotations
    assert label_a.read_text(encoding="utf-8").strip().startswith("0 ")
    assert label_b.read_text(encoding="utf-8").strip().startswith("0 ")
    assert (output_dir / "images" / "site-a" / "same.jpg").read_bytes() == b"a"
    assert (output_dir / "images" / "site-b" / "same.jpg").read_bytes() == b"b"
    assert not (output_dir / "labels" / "same.txt").exists()


def test_voc_class_loaders_dedupe_and_reject_empty_classes(tmp_path) -> None:
    from yolov8.data.voc_converter import (
        VOCToYOLOConverter,
        load_classes_from_txt,
        load_classes_from_yaml,
    )

    yaml_path = tmp_path / "classes.yaml"
    yaml_path.write_text(
        "names:\n  0: person\n  1: person\n  2: forklift\n",
        encoding="utf-8",
    )
    txt_path = tmp_path / "classes.txt"
    txt_path.write_text(
        "person\n person \n# ignored\nforklift\n\n",
        encoding="utf-8",
    )
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("# comments only\n\n", encoding="utf-8")

    assert load_classes_from_yaml(str(yaml_path)) == ["person", "forklift"]
    assert load_classes_from_txt(str(txt_path)) == ["person", "forklift"]

    converter = VOCToYOLOConverter([" person ", "person", "", "forklift"])
    assert converter.classes == ["person", "forklift"]
    assert converter.class_to_id == {"person": 0, "forklift": 1}

    with pytest.raises(ValueError, match="classes"):
        VOCToYOLOConverter([])
    with pytest.raises(ValueError, match="classes"):
        load_classes_from_txt(str(empty_txt))
