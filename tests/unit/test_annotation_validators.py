from __future__ import annotations

from pathlib import Path

import pytest

from yolov8.data.validators import _label_validation as common_module
from yolov8.data.validators import keypoint_validator as keypoint_module
from yolov8.data.validators import segment_validator as segment_module
from yolov8.data.validators.keypoint_validator import KeypointValidator
from yolov8.data.validators.segment_validator import SegmentValidator


def _pose_row(
    *,
    class_id=0,
    bbox=(0.5, 0.5, 0.4, 0.4),
    keypoints=((0.25, 0.25, 2), (0.75, 0.75, 1)),
) -> str:
    values = [class_id, *bbox]
    for keypoint in keypoints:
        values.extend(keypoint)
    return " ".join(str(value) for value in values)


def test_common_label_helpers_validate_paths_and_scan_recursively(tmp_path):
    with pytest.raises(ValueError, match="must not be empty"):
        common_module.normalize_labels_directory(" ")

    normalized = common_module.normalize_labels_directory(tmp_path)
    assert normalized == tmp_path

    missing_files, missing_errors = common_module.collect_label_files(
        tmp_path / "missing"
    )
    assert missing_files == []
    assert "不存在" in missing_errors[0]

    file_path = tmp_path / "file.txt"
    file_path.write_text("", encoding="utf-8")
    files, errors = common_module.collect_label_files(file_path)
    assert files == []
    assert "不是目录" in errors[0]

    nested = tmp_path / "nested"
    nested.mkdir()
    label = nested / "sample.TXT"
    label.write_text("", encoding="utf-8")
    files, errors = common_module.collect_label_files(tmp_path)
    assert files == [file_path, label]
    assert errors == []


def test_common_label_scan_reports_os_error(tmp_path, monkeypatch):
    monkeypatch.setattr(
        Path,
        "rglob",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("denied")),
    )

    files, errors = common_module.collect_label_files(tmp_path)

    assert files == []
    assert "denied" in errors[0]


def test_atomic_write_lines_replaces_file_and_cleans_failed_temporary(
    tmp_path,
    monkeypatch,
):
    destination = tmp_path / "labels.txt"
    destination.write_text("old\n", encoding="utf-8")
    common_module.atomic_write_lines(destination, ["new", "line"])
    assert destination.read_text(encoding="utf-8") == "new\nline\n"
    assert list(tmp_path.glob(".*.tmp")) == []

    def fail_replace(_source, _destination):
        raise OSError("replace failed")

    monkeypatch.setattr(common_module.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        common_module.atomic_write_lines(destination, ["unpublished"])
    assert destination.read_text(encoding="utf-8") == "new\nline\n"
    assert list(tmp_path.glob(".*.tmp")) == []


@pytest.mark.parametrize(
    ("first_start", "first_end", "second_start", "second_end", "expected"),
    [
        ((0, 0), (1, 1), (0, 1), (1, 0), True),
        ((0, 0), (1, 0), (0.5, 0), (2, 0), True),
        ((0, 0), (1, 0), (2, 0), (3, 0), False),
        ((0, 0), (1, 0), (0, 1), (1, 1), False),
        ((0, 0), (1, 0), (2, -1), (2, 1), False),
    ],
)
def test_segment_intersection_geometry(
    first_start,
    first_end,
    second_start,
    second_end,
    expected,
):
    assert segment_module._segments_intersect(
        first_start,
        first_end,
        second_start,
        second_end,
    ) is expected


def test_segment_polygon_self_intersection_detection():
    assert segment_module._polygon_self_intersects(
        [(0, 0), (1, 1), (0, 1), (1, 0)]
    )
    assert not segment_module._polygon_self_intersects(
        [(0, 0), (1, 0), (1, 1), (0, 1)]
    )


def test_segment_validator_constructor_and_empty_directory(tmp_path):
    with pytest.raises(TypeError, match="classes"):
        SegmentValidator(tmp_path, classes="person")
    with pytest.raises(TypeError, match="boolean"):
        SegmentValidator(tmp_path).validate(auto_fix="yes")

    report = SegmentValidator(tmp_path).validate()
    assert report["total_files"] == 0
    assert report["is_valid"] is True
    assert "未发现" in report["warnings"][0]


def test_segment_validator_reports_bad_path(tmp_path):
    report = SegmentValidator(tmp_path / "missing").validate()
    assert report["is_valid"] is False
    assert "不存在" in report["errors"][0]

    label_file = tmp_path / "labels.txt"
    label_file.write_text("", encoding="utf-8")
    report = SegmentValidator(label_file).validate()
    assert report["is_valid"] is False
    assert "不是目录" in report["errors"][0]


def test_segment_validator_reports_all_invalid_shapes(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "bad.txt").write_text(
        "\n".join(
            [
                "0 0 0 1 0",
                "0 0 0 1 0 broken 1",
                "0 nan 0 1 0 1 1",
                "-1 0 0 1 0 1 1",
                "2 0 0 1 0 1 1",
                "0 -0.1 0 1 0 1 1",
                "0 0 0 1 1 0 1 1 0",
                "0 0 0 0.5 0.5 1 1",
                "0 0 0 1 0 1 1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    report = SegmentValidator(tmp_path, classes=["person"]).validate()

    assert report["total_files"] == 1
    assert report["total_polygons"] == 6
    assert report["simple_polygons"] == 6
    assert report["is_valid"] is False
    joined_errors = "\n".join(report["errors"])
    assert "格式错误" in joined_errors
    assert "数值解析失败" in joined_errors
    assert "NaN 或 Inf" in joined_errors
    assert "class_id=-1" in joined_errors
    assert "class_id=2" in joined_errors
    assert "超出 [0,1]" in joined_errors
    assert "自相交" in joined_errors
    assert any("面积近似为零" in item for item in report["warnings"])


def test_segment_validator_accepts_detailed_simple_polygon(tmp_path):
    (tmp_path / "pentagon.txt").write_text(
        "0 0 0 0.5 0 1 0.5 0.75 1 0.25 1\n",
        encoding="utf-8",
    )

    report = SegmentValidator(tmp_path).validate()

    assert report["is_valid"] is True
    assert report["total_polygons"] == 1
    assert report["simple_polygons"] == 0
    assert report["warnings"] == []


def test_segment_auto_fix_is_atomic_and_preserves_unfixable_rows(tmp_path):
    first = tmp_path / "first.txt"
    first.write_text(
        "0 -0.1 0 1.2 0 1 1\ninvalid row\n\n",
        encoding="utf-8",
    )
    second = tmp_path / "second.txt"
    second_original = "0  0 0  1 0  1 1\n"
    second.write_text(second_original, encoding="utf-8")

    report = SegmentValidator(tmp_path).validate(auto_fix=True)

    first_lines = first.read_text(encoding="utf-8").splitlines()
    assert first_lines == [
        "0 0.000000 0.000000 1.000000 0.000000 1.000000 1.000000",
        "invalid row",
        "",
    ]
    assert second.read_text(encoding="utf-8") == second_original
    assert report["fixed"] == ["first.txt:1 坐标裁剪至 [0,1]"]
    assert any("格式错误" in item for item in report["errors"])


def test_segment_auto_fix_does_not_claim_failed_write(
    tmp_path,
    monkeypatch,
):
    label = tmp_path / "labels.txt"
    original = "0 -1 0 1 0 1 1\n"
    label.write_text(original, encoding="utf-8")
    monkeypatch.setattr(
        segment_module,
        "atomic_write_lines",
        lambda *_args: (_ for _ in ()).throw(OSError("denied")),
    )

    report = SegmentValidator(tmp_path).validate(auto_fix=True)

    assert report["fixed"] == []
    assert "写入失败" in report["errors"][0]
    assert label.read_text(encoding="utf-8") == original


def test_segment_validator_reports_read_failure(tmp_path, monkeypatch):
    label = tmp_path / "labels.txt"
    label.write_text("0 0 0 1 0 1 1\n", encoding="utf-8")
    original_read_text = Path.read_text

    def fail_label_read(path, *args, **kwargs):
        if path == label:
            raise UnicodeError("invalid encoding")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_label_read)
    report = SegmentValidator(tmp_path).validate()
    assert "读取失败" in report["errors"][0]


@pytest.mark.parametrize("num_keypoints", [True, 1.5])
def test_keypoint_validator_rejects_non_integer_count(
    tmp_path,
    num_keypoints,
):
    with pytest.raises(TypeError, match="integer"):
        KeypointValidator(tmp_path, num_keypoints=num_keypoints)


def test_keypoint_validator_constructor_and_empty_directory(tmp_path):
    with pytest.raises(ValueError, match="greater than zero"):
        KeypointValidator(tmp_path, num_keypoints=0)
    with pytest.raises(TypeError, match="classes"):
        KeypointValidator(tmp_path, classes="person")
    with pytest.raises(TypeError, match="boolean"):
        KeypointValidator(tmp_path, num_keypoints=2).validate(
            auto_fix="yes"
        )

    report = KeypointValidator(tmp_path, num_keypoints=2).validate()
    assert report["total_files"] == 0
    assert report["is_valid"] is True
    assert "未发现" in report["warnings"][0]


def test_keypoint_validator_reports_bad_path(tmp_path):
    report = KeypointValidator(
        tmp_path / "missing",
        num_keypoints=2,
    ).validate()
    assert report["is_valid"] is False
    assert "不存在" in report["errors"][0]


def test_keypoint_validator_reports_invalid_rows(tmp_path):
    (tmp_path / "labels.txt").write_text(
        "\n".join(
            [
                "0 0 0",
                "0 bad 0.5 0.4 0.4 0 0 0 0 0 0",
                _pose_row(bbox=(float("nan"), 0.5, 0.4, 0.4)),
                _pose_row(class_id=-1),
                _pose_row(class_id=2),
                _pose_row(bbox=(1.2, 0.5, 0.0, 0.4)),
                _pose_row(
                    keypoints=((1.2, 0.2, 2), (0.5, 0.5, 1.4))
                ),
                _pose_row(
                    keypoints=((5, 5, 0), (-2, -2, 0))
                ),
                _pose_row(),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    report = KeypointValidator(
        tmp_path,
        num_keypoints=2,
        classes=["person"],
    ).validate()

    assert report["total_instances"] == 6
    assert report["all_occluded_instances"] == 1
    assert report["is_valid"] is False
    joined_errors = "\n".join(report["errors"])
    assert "字段数错误" in joined_errors
    assert "数值解析失败" in joined_errors
    assert "NaN 或 Inf" in joined_errors
    assert "class_id=-1" in joined_errors
    assert "class_id=2" in joined_errors
    assert "BBox 坐标超出" in joined_errors
    assert "宽高必须大于零" in joined_errors
    assert "关键点 1 坐标超出" in joined_errors
    assert "可见性值 1.4 不合法" in joined_errors
    assert any("所有关键点" in item for item in report["warnings"])


def test_keypoint_auto_fix_is_atomic_and_preserves_unfixable_rows(tmp_path):
    first = tmp_path / "first.txt"
    first.write_text(
        _pose_row(
            bbox=(1.2, 0.5, 0.4, 0.4),
            keypoints=((-0.2, 0.25, 2), (0.75, 1.4, 1)),
        )
        + "\ninvalid row\n\n",
        encoding="utf-8",
    )
    second = tmp_path / "second.txt"
    second_original = _pose_row() + "\n"
    second.write_text(second_original, encoding="utf-8")

    report = KeypointValidator(
        tmp_path,
        num_keypoints=2,
    ).validate(auto_fix=True)

    first_lines = first.read_text(encoding="utf-8").splitlines()
    assert first_lines[0] == (
        "0 1.000000 0.500000 0.400000 0.400000 "
        "0.000000 0.250000 2.000000 "
        "0.750000 1.000000 1.000000"
    )
    assert first_lines[1:] == ["invalid row", ""]
    assert second.read_text(encoding="utf-8") == second_original
    assert report["fixed"] == [
        "first.txt:1 BBox 坐标裁剪",
        "first.txt:1 kp1 坐标裁剪",
        "first.txt:1 kp2 坐标裁剪",
    ]
    assert any("字段数错误" in item for item in report["errors"])


def test_keypoint_auto_fix_does_not_claim_failed_write(
    tmp_path,
    monkeypatch,
):
    label = tmp_path / "labels.txt"
    original = _pose_row(bbox=(-1, 0.5, 0.4, 0.4)) + "\n"
    label.write_text(original, encoding="utf-8")
    monkeypatch.setattr(
        keypoint_module,
        "atomic_write_lines",
        lambda *_args: (_ for _ in ()).throw(OSError("denied")),
    )

    report = KeypointValidator(
        tmp_path,
        num_keypoints=2,
    ).validate(auto_fix=True)

    assert report["fixed"] == []
    assert "写入失败" in report["errors"][0]
    assert label.read_text(encoding="utf-8") == original


def test_keypoint_validator_reports_read_failure(tmp_path, monkeypatch):
    label = tmp_path / "labels.txt"
    label.write_text(_pose_row() + "\n", encoding="utf-8")
    original_read_text = Path.read_text

    def fail_label_read(path, *args, **kwargs):
        if path == label:
            raise OSError("denied")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_label_read)
    report = KeypointValidator(tmp_path, num_keypoints=2).validate()
    assert "读取失败" in report["errors"][0]
