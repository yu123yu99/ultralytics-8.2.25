from __future__ import annotations

import json


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)


def test_coco_converter_skips_bad_records_and_sanitizes_file_names(tmp_path):
    from yolov8.data.coco_converter import COCOToYOLOConverter

    coco_path = tmp_path / "instances.json"
    image_dir = tmp_path / "images"
    output_dir = tmp_path / "converted"
    image_dir.mkdir()
    (image_dir / "escape.jpg").write_bytes(b"image")
    coco_path.write_text(
        json.dumps(
            {
                "categories": [
                    {"id": "7", "name": " person "},
                    {"id": "bad", "name": "broken"},
                    {"id": 8, "name": ""},
                    "not-a-category",
                ],
                "images": [
                    {
                        "id": "1",
                        "file_name": "../escape.jpg",
                        "width": "100",
                        "height": "50",
                    },
                    {
                        "id": "bad",
                        "file_name": "bad.jpg",
                        "width": 10,
                        "height": 10,
                    },
                    {"id": 2, "file_name": "", "width": 10, "height": 10},
                    {
                        "id": 3,
                        "file_name": "zero.jpg",
                        "width": 0,
                        "height": 10,
                    },
                    "not-an-image",
                ],
                "annotations": [
                    {
                        "image_id": "1",
                        "category_id": "7",
                        "bbox": [0, 0, 10, 10],
                    },
                    {
                        "image_id": "1",
                        "category_id": "bad",
                        "bbox": [0, 0, 5, 5],
                    },
                    {"category_id": "7", "bbox": [0, 0, 5, 5]},
                    "not-an-annotation",
                ],
            }
        ),
        encoding="utf-8",
    )

    converter = COCOToYOLOConverter(str(coco_path))
    converter.convert_all(str(output_dir), str(image_dir))

    assert converter.get_classes() == ["person"]
    assert converter.images[1]["file_name"] == "escape.jpg"
    assert (output_dir / "labels" / "escape.txt").read_text(
        encoding="utf-8"
    ).strip() == "0 0.050000 0.100000 0.100000 0.200000"
    assert (output_dir / "images" / "escape.jpg").read_bytes() == b"image"
    assert not (output_dir / "escape.jpg").exists()


def test_coco_converter_rejects_non_object_json_root(tmp_path):
    import pytest

    from yolov8.data.coco_converter import COCOToYOLOConverter

    coco_path = tmp_path / "bad.json"
    coco_path.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="COCO JSON root"):
        COCOToYOLOConverter(str(coco_path))


def test_dataset_validator_falls_back_for_bad_config_values(tmp_path):
    from yolov8.data.validators.dataset_validator import DatasetValidator

    root = tmp_path / "dataset"
    images = root / "images"
    labels = root / "labels"
    images.mkdir(parents=True)
    labels.mkdir()
    (images / "frame.jpg").write_bytes(b"x" * 1200)
    (labels / "frame.txt").write_text(
        "79 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )

    validator = DatasetValidator(
        DictConfig(
            {
                "data_pipeline.dataset_validation.max_workers": 0,
                "data_pipeline.dataset_validation.image_extensions": "jpg",
                "data_pipeline.dataset_validation.check_empty_images": False,
                "data.num_classes": "bad",
            }
        )
    )

    report = validator.validate(str(root))

    assert validator._max_workers == 4
    assert validator._img_exts == {".jpg"}
    assert report["total_images"] == 1
    assert report["errors"] == []
