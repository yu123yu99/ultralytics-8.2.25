from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

import yolov8.data.validators.dataset_validator as primary_module
import yolov8.utils.data.dataset_validator as compatibility_module
from yolov8.data.validators.dataset_validator import (
    DatasetValidator as PrimaryDatasetValidator,
)
from yolov8.utils.data.dataset_validator import (
    DatasetValidator as CompatibilityDatasetValidator,
)


class DictConfig:
    def __init__(self, values=None):
        self.values = values or {}

    def get(self, key, default=None):
        return self.values.get(key, default)


def _config(**overrides):
    values = {
        "data.num_classes": 3,
        "data_pipeline.image.extensions": [".jpg", ".png"],
        "data_pipeline.dataset_validation.check_label_bounds": True,
        "data_pipeline.dataset_validation.check_empty_images": True,
        "data_pipeline.dataset_validation.check_orphan_files": True,
        "data_pipeline.dataset_validation.max_workers": 2,
        "data_pipeline.dataset_validation.min_image_size_bytes": 1,
    }
    values.update(overrides)
    return DictConfig(values)


def _write_image(path: Path, value: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((12, 16, 3), value, dtype=np.uint8)
    success, encoded = cv2.imencode(path.suffix, image)
    assert success
    encoded.tofile(path)


def _write_label(path: Path, text: str = "0 0.5 0.5 0.2 0.2\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_primary_validator_pairs_nested_relative_paths_and_unicode(tmp_path) -> None:
    root = tmp_path / "数据集"
    _write_image(root / "images" / "train" / "shared.jpg", 10)
    _write_image(root / "images" / "val" / "shared.jpg", 20)
    _write_label(root / "labels" / "train" / "shared.txt")
    _write_label(root / "labels" / "test" / "shared.txt")

    report = PrimaryDatasetValidator(_config()).validate(str(root), num_classes=3)

    assert report["total_images"] == 2
    assert any(
        "labels" in item["issue"] and "val" in item["issue"]
        for item in report["errors"]
    )
    assert any(
        Path(item["file"]).parts[-2:] == ("test", "shared.txt")
        for item in report["warnings"]
    )
    assert sorted(report["size_stats"]["widths"]) == [16, 16]
    assert sorted(report["size_stats"]["heights"]) == [12, 12]


def test_primary_validator_accepts_nested_mapping_config(tmp_path) -> None:
    root = tmp_path / "dataset"
    _write_image(root / "images" / "frame.jpg")
    _write_label(root / "labels" / "frame.txt", "1 0.5 0.5 0.2 0.2\n")
    config = {
        "data": {"dataset_path": str(root), "num_classes": 2},
        "data_pipeline": {
            "image": {"extensions": [".jpg"]},
            "dataset_validation": {
                "check_label_bounds": True,
                "check_empty_images": True,
                "check_orphan_files": True,
                "max_workers": 1,
                "min_image_size_bytes": 1,
            },
        },
    }

    report = PrimaryDatasetValidator(config).validate()

    assert report["total_images"] == 1
    assert report["errors"] == []


def test_primary_validator_rejects_nonfinite_zero_area_and_bad_class(tmp_path) -> None:
    root = tmp_path / "dataset"
    _write_image(root / "images" / "frame.jpg")
    _write_label(
        root / "labels" / "frame.txt",
        "\n".join(
            (
                "0 nan 0.5 0.2 0.2",
                "0 0.5 0.5 0 0.2",
                "9 0.5 0.5 0.2 0.2",
                "0 0.05 0.5 0.2 0.2",
            )
        ),
    )

    report = PrimaryDatasetValidator(_config()).validate(str(root), num_classes=3)
    issues = [item["issue"] for item in report["errors"]]

    assert any("有限" in issue for issue in issues)
    assert any("必须为正数" in issue for issue in issues)
    assert any("class_id=9" in issue for issue in issues)
    assert any("坐标越界" in issue for issue in issues)


@pytest.mark.parametrize("invalid_child", ["images", "labels"])
def test_primary_validator_rejects_non_directory_children(
    tmp_path,
    invalid_child,
) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    (root / invalid_child).write_text("not a directory", encoding="utf-8")
    other = "labels" if invalid_child == "images" else "images"
    (root / other).mkdir()

    report = PrimaryDatasetValidator(_config()).validate(str(root))

    assert report["total_images"] == 0
    assert len(report["errors"]) == 1
    assert "不是目录" in report["errors"][0]["issue"]


def test_primary_validator_rejects_file_root_and_empty_dataset(tmp_path) -> None:
    file_root = tmp_path / "dataset.txt"
    file_root.write_text("x", encoding="utf-8")
    validator = PrimaryDatasetValidator(_config())

    file_report = validator.validate(str(file_root))

    assert file_report["errors"]
    root = tmp_path / "empty"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    empty_report = validator.validate(str(root))
    assert any("未找到" in item["issue"] for item in empty_report["errors"])


def test_primary_validator_supports_flat_dataset_and_all_label_failures(
    tmp_path,
) -> None:
    root = tmp_path / "flat"
    _write_image(root / "frame.jpg")
    labels = root / "labels"
    _write_label(labels / "frame.txt", "\n")
    validator = PrimaryDatasetValidator(_config())

    empty_report = validator.validate(str(root))
    assert any("空标签" in item["issue"] for item in empty_report["warnings"])

    (labels / "frame.txt").write_bytes(b"\xff\xfe")
    unreadable_report = validator.validate(str(root))
    assert any("读取失败" in item["issue"] for item in unreadable_report["errors"])

    _write_label(labels / "frame.txt", "bad row\n0 x 0.5 0.2 0.2\n")
    malformed_report = validator.validate(str(root))
    assert len(malformed_report["errors"]) == 2
    assert any("格式非法" in item["issue"] for item in malformed_report["errors"])
    assert any("数值解析失败" in item["issue"] for item in malformed_report["errors"])


def test_primary_validator_can_skip_missing_labels_and_reports_corrupt_image(
    tmp_path,
) -> None:
    root = tmp_path / "dataset"
    image = root / "images" / "broken.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"broken")
    (root / "labels").mkdir()
    validator = PrimaryDatasetValidator(
        _config(
            **{
                "data_pipeline.dataset_validation.check_orphan_files": False,
            }
        )
    )

    report = validator.validate(str(root))

    assert len(report["errors"]) == 1
    assert "无法读取" in report["errors"][0]["issue"]


def test_primary_helper_boundaries_and_suggestions(monkeypatch, tmp_path) -> None:
    assert primary_module._cfg_get({"value": 1}, "value", 0) == 1
    assert primary_module._cfg_get(
        {"nested": {"value": 2}},
        "nested.value",
        0,
    ) == 2
    assert primary_module._cfg_get({"nested": {}}, "nested.value", 3) == 3
    assert primary_module._cfg_get(object(), "value", 4) == 4

    class PositionalConfig:
        def get(self, key, default, /):
            return {"value": 5}.get(key, default)

    assert primary_module._cfg_get(PositionalConfig(), "value", 0) == 5
    assert isinstance(PrimaryDatasetValidator(), PrimaryDatasetValidator)
    assert primary_module._positive_int("2", 4) == 2
    assert primary_module._positive_int("2.5", 4) == 4
    assert primary_module._positive_int(object(), 4) == 4
    assert primary_module._positive_int(0, 4) == 4
    assert primary_module._cfg_bool(None, False) is False
    assert primary_module._cfg_bool(1, False) is True
    assert primary_module._cfg_bool(float("nan"), False) is False
    assert primary_module._cfg_bool(10**10000, False) is False
    assert primary_module._cfg_bool("yes", False) is True
    assert primary_module._cfg_bool("off", True) is False
    assert primary_module._cfg_bool("unknown", True) is True

    path = tmp_path / "image.jpg"
    path.write_bytes(b"x")
    monkeypatch.setattr(
        primary_module.np,
        "fromfile",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("read")),
    )
    assert primary_module._decode_image(path) is None
    monkeypatch.setattr(
        primary_module.np,
        "fromfile",
        lambda *_args, **_kwargs: np.array([], dtype=np.uint8),
    )
    assert primary_module._decode_image(path) is None
    monkeypatch.setattr(
        primary_module.np,
        "fromfile",
        lambda *_args, **_kwargs: np.array([1], dtype=np.uint8),
    )
    monkeypatch.setattr(
        primary_module.cv2,
        "imdecode",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            cv2.error("decode failure")
        ),
    )
    assert primary_module._decode_image(path) is None

    validator = PrimaryDatasetValidator(_config())
    suggestions = validator.fix_suggestions(
        {
            "errors": [
                {"file": "a.jpg", "issue": "无法读取"},
                {"file": "b.jpg", "issue": "标签文件缺失"},
                {"file": "c.txt", "issue": "坐标越界"},
                {"file": "d.txt", "issue": "class_id invalid"},
                {"file": "e.txt", "issue": "标签格式非法"},
            ],
            "warnings": [
                {"file": "f.jpg", "issue": "文件过小"},
                {"file": "g.txt", "issue": "空标签"},
                {"file": "h.txt", "issue": "孤立标签"},
                {"file": "i.txt", "issue": "unclassified warning"},
            ],
        }
    )
    assert len(suggestions) == 8
    assert validator.fix_suggestions({"errors": [], "warnings": []}) == [
        "[OK] 数据集通过所有检查，无需修复。"
    ]


def test_primary_validate_single_tolerates_stat_failure(monkeypatch, tmp_path) -> None:
    root = tmp_path / "dataset"
    image = root / "images" / "frame.jpg"
    label = root / "labels" / "frame.txt"
    _write_image(image)
    _write_label(label)
    validator = PrimaryDatasetValidator(
        _config(
            **{
                "data_pipeline.dataset_validation.check_empty_images": False,
            }
        )
    )
    original_stat = Path.stat

    def fail_target(path, *args, **kwargs):
        if path == image:
            raise OSError("stat failure")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", fail_target)

    errors, warnings, _infos, _width, _height = validator._validate_single(
        image,
        root / "images",
        root / "labels",
        3,
    )
    assert errors == []
    assert warnings == []


def test_primary_validate_single_skips_missing_label_when_orphans_off(
    tmp_path,
) -> None:
    root = tmp_path / "dataset"
    image = root / "images" / "frame.jpg"
    _write_image(image)
    (root / "labels").mkdir()
    validator = PrimaryDatasetValidator(
        _config(
            **{
                "data_pipeline.dataset_validation.check_empty_images": False,
                "data_pipeline.dataset_validation.check_orphan_files": False,
            }
        )
    )

    errors, warnings, infos, width, height = validator._validate_single(
        image,
        root / "images",
        root / "labels",
        3,
    )

    assert (errors, warnings, infos, width, height) == ([], [], [], None, None)


def test_compatibility_validator_pairs_relative_paths_and_counts_orphans(
    tmp_path,
) -> None:
    root = tmp_path / "dataset"
    _write_image(root / "images" / "train" / "shared.jpg")
    _write_image(root / "images" / "val" / "shared.jpg")
    _write_label(root / "labels" / "train" / "shared.txt")
    _write_label(root / "labels" / "test" / "shared.txt")

    report = CompatibilityDatasetValidator(_config()).validate_dataset(root)

    assert report.is_valid is False
    assert report.summary["total_images"] == 2
    assert report.summary["total_labels"] == 2
    assert report.summary["orphan_images"] == 1
    assert report.summary["orphan_labels"] == 1
    orphan_paths = {
        Path(error.file_path).relative_to(root).as_posix()
        for error in report.errors
        if error.error_type == "ORPHAN"
    }
    assert orphan_paths == {
        "images/val/shared.jpg",
        "labels/test/shared.txt",
    }


def test_compatibility_validator_rejects_every_invalid_label_category(
    tmp_path,
) -> None:
    root = tmp_path / "dataset"
    _write_image(root / "images" / "frame.jpg")
    _write_label(
        root / "labels" / "frame.txt",
        "\n".join(
            (
                "0 0.5 0.5 0.2 0.2 extra",
                "0 x 0.5 0.2 0.2",
                "9 0.5 0.5 0.2 0.2",
                "0 nan 0.5 0.2 0.2",
                "0 0.5 0.5 0 0.2",
                "0 0.05 0.5 0.2 0.2",
            )
        ),
    )

    report = CompatibilityDatasetValidator(_config()).validate_dataset(root)

    assert report.summary["invalid_labels"] == 3
    assert report.summary["invalid_classes"] == 1
    assert report.summary["out_of_bound_labels"] == 2
    assert {
        error.error_type for error in report.errors
    } == {"INVALID_FORMAT", "INVALID_CLASS", "OUT_OF_BOUNDS"}
    assert {error.line_no for error in report.errors} == {1, 2, 3, 4, 5, 6}


def test_compatibility_validator_keeps_syntax_and_class_checks_when_bounds_off(
    tmp_path,
) -> None:
    root = tmp_path / "dataset"
    _write_image(root / "images" / "frame.jpg")
    _write_label(
        root / "labels" / "frame.txt",
        "0 8 8 8 8\nbad row\n9 0.5 0.5 0.2 0.2\n",
    )
    config = _config(
        **{
            "data_pipeline.dataset_validation.check_label_bounds": "off",
            "data_pipeline.dataset_validation.check_empty_images": "false",
            "data_pipeline.dataset_validation.check_orphan_files": "no",
        }
    )

    report = CompatibilityDatasetValidator(config).validate_dataset(root)

    assert report.summary["out_of_bound_labels"] == 0
    assert report.summary["invalid_labels"] == 1
    assert report.summary["invalid_classes"] == 1
    assert report.summary["corrupt_images"] == 0


def test_compatibility_validator_reports_corrupt_images_and_label_read_errors(
    tmp_path,
) -> None:
    root = tmp_path / "dataset"
    image_path = root / "images" / "broken.jpg"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"not an image")
    label_path = root / "labels" / "broken.txt"
    label_path.parent.mkdir(parents=True)
    label_path.write_bytes(b"\xff\xfe")

    report = CompatibilityDatasetValidator(_config()).validate_dataset(root)

    assert report.summary["corrupt_images"] == 1
    assert report.summary["invalid_labels"] == 1
    assert {error.error_type for error in report.errors} == {
        "CORRUPT",
        "INVALID_FORMAT",
    }


def test_compatibility_validator_rejects_duplicate_image_keys(tmp_path) -> None:
    root = tmp_path / "dataset"
    _write_image(root / "images" / "frame.jpg")
    _write_image(root / "images" / "frame.png")
    _write_label(root / "labels" / "frame.txt")

    report = CompatibilityDatasetValidator(_config()).validate_dataset(root)

    assert report.summary["duplicate_images"] == 1
    assert any(error.error_type == "DUPLICATE" for error in report.errors)


def test_compatibility_validator_validates_structure_and_empty_input(tmp_path) -> None:
    validator = CompatibilityDatasetValidator(_config())
    with pytest.raises(ValueError, match="must not be empty"):
        validator.validate_dataset("")

    missing_report = validator.validate_dataset(tmp_path / "missing")
    assert missing_report.is_valid is False
    assert missing_report.errors[0].error_type == "INVALID_FORMAT"

    root = tmp_path / "empty"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    empty_report = validator.validate_dataset(root)
    assert empty_report.summary["total_images"] == 0
    assert any("No supported" in error.detail for error in empty_report.errors)


def test_compatibility_config_and_decode_helper_boundaries(
    monkeypatch,
    tmp_path,
) -> None:
    nested = {
        "data_pipeline": {
            "dataset_validation": {
                "check_label_bounds": False,
            }
        }
    }
    assert (
        compatibility_module._read_mapping(
            nested,
            "data_pipeline.dataset_validation.check_label_bounds",
        )
        is False
    )
    assert compatibility_module._read_mapping(nested, "missing.key") is (
        compatibility_module._MISSING
    )
    assert compatibility_module._read_config(nested, "missing") is (
        compatibility_module._MISSING
    )
    assert compatibility_module._read_config(object(), "missing") is (
        compatibility_module._MISSING
    )

    class PositionalConfig:
        def get(self, key, default, /):
            return {"value": 7}.get(key, default)

    assert compatibility_module._read_config(PositionalConfig(), "value") == 7
    assert compatibility_module._configured_value({}, {"value": 8}, "value") == 8
    assert compatibility_module._configured_value({}, {}, "value") is (
        compatibility_module._MISSING
    )
    assert compatibility_module._configured_bool({}, {}, "missing", True) is True
    assert compatibility_module._configured_bool(
        {"flag": 1}, {}, "flag", False
    ) is True
    assert compatibility_module._configured_bool(
        {"flag": 10**10000}, {}, "flag", False
    ) is False
    assert compatibility_module._configured_bool(
        {"flag": "yes"}, {}, "flag", False
    ) is True
    assert compatibility_module._configured_bool(
        {"flag": "off"}, {}, "flag", True
    ) is False
    assert compatibility_module._configured_bool(
        {"flag": "invalid"}, {}, "flag", False
    ) is False
    assert compatibility_module._configured_positive_int(
        {"count": "bad"}, {}, "count", 4
    ) == 4
    assert compatibility_module._configured_positive_int(
        {"count": 1.5}, {}, "count", 4
    ) == 4
    assert compatibility_module._configured_positive_int(
        {"count": 3}, {}, "count", 4
    ) == 3

    path = tmp_path / "image.jpg"
    path.write_bytes(b"x")
    monkeypatch.setattr(
        compatibility_module.np,
        "fromfile",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("read")),
    )
    assert compatibility_module._decode_image(path) is None
    monkeypatch.setattr(
        compatibility_module.np,
        "fromfile",
        lambda *_args, **_kwargs: np.array([], dtype=np.uint8),
    )
    assert compatibility_module._decode_image(path) is None
    monkeypatch.setattr(
        compatibility_module.np,
        "fromfile",
        lambda *_args, **_kwargs: np.array([1], dtype=np.uint8),
    )
    monkeypatch.setattr(
        compatibility_module.cv2,
        "imdecode",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            cv2.error("decode failure")
        ),
    )
    assert compatibility_module._decode_image(path) is None


def test_compatibility_validator_accepts_blank_rows_and_valid_dataset(
    tmp_path,
) -> None:
    root = tmp_path / "dataset"
    _write_image(root / "images" / "frame.jpg")
    _write_label(root / "labels" / "frame.txt", "\n0 0.5 0.5 0.2 0.2\n\n")

    report = CompatibilityDatasetValidator(_config()).validate_dataset(root)

    assert report.is_valid is True
    assert report.errors == []
