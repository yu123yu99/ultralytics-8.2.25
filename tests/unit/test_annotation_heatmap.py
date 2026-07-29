from __future__ import annotations

import copy
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from yolov8.data.annotation_heatmap import AnnotationHeatmap
from yolov8.data.annotation_heatmap_config import AnnotationHeatmapSettings


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)
BASE_CONFIG = {
    "data": {
        "annotation_heatmap": {
            "canvas_size": 128,
            "canvas_size_min": 64,
            "canvas_size_max": 256,
            "canvas_size_step": 32,
            "sigma": 4.0,
            "sigma_min": 1.0,
            "sigma_max": 20.0,
            "center_min": 0.25,
            "center_max": 0.75,
            "edge_margin": 0.2,
            "split_position": 0.5,
            "center_bias_threshold": 0.7,
            "edge_bias_threshold": 0.3,
            "directional_bias_threshold": 0.15,
            "annotation_format": "auto",
            "max_error_records": 3,
        }
    }
}


def _config(**overrides):
    config = copy.deepcopy(BASE_CONFIG)
    config["data"]["annotation_heatmap"].update(overrides)
    return config


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_heatmap_config_is_synchronized_and_valid() -> None:
    sections = []
    for relative_path in CONFIG_FILES:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        sections.append(document["data"]["annotation_heatmap"])

    assert sections == [sections[0]] * len(sections)
    settings = AnnotationHeatmapSettings.from_config(BASE_CONFIG)
    assert settings.resolve_canvas_size(None) == 128
    assert settings.resolve_canvas_size(64.0) == 64
    assert settings.resolve_sigma(None) == 4.0
    assert settings.resolve_sigma("2.5") == 2.5
    assert settings.thresholds() == {
        "center_bias": 0.7,
        "edge_bias": 0.3,
        "directional_bias": 0.15,
    }
    assert AnnotationHeatmapSettings.from_config().canvas_size == 512


@pytest.mark.parametrize("config", [{}, object()])
def test_missing_heatmap_configuration_is_rejected(config) -> None:
    with pytest.raises(ValueError, match="缺少标注热力图配置"):
        AnnotationHeatmapSettings.from_config(config)


def test_configuration_getter_failure_is_reported_as_missing() -> None:
    class BrokenConfig:
        @staticmethod
        def get(*_args):
            raise RuntimeError("unavailable")

    with pytest.raises(ValueError, match="缺少标注热力图配置"):
        AnnotationHeatmapSettings.from_config(BrokenConfig())


@pytest.mark.parametrize(
    "overrides",
    [
        {"canvas_size": True},
        {"canvas_size": "bad"},
        {"canvas_size": 12.5},
        {"canvas_size_min": 300},
        {"canvas_size": 300},
        {"canvas_size_step": 0},
        {"sigma": False},
        {"sigma": "bad"},
        {"sigma_min": 30.0},
        {"sigma": 30.0},
        {"center_min": 0.8},
        {"edge_margin": 0.5},
        {"split_position": 0.0},
        {"center_bias_threshold": 1.1},
        {"directional_bias_threshold": 0.6},
        {"annotation_format": 1},
        {"annotation_format": "obb"},
        {"max_error_records": 0},
    ],
)
def test_invalid_heatmap_settings_are_rejected(overrides) -> None:
    with pytest.raises(ValueError):
        AnnotationHeatmapSettings.from_config(_config(**overrides))


def test_runtime_parameter_ranges_are_enforced(tmp_path) -> None:
    analyzer = AnnotationHeatmap(tmp_path, _config())

    with pytest.raises(ValueError, match="canvas_size"):
        analyzer.compute_heatmap(canvas_size=63)
    with pytest.raises(ValueError, match="sigma"):
        analyzer.compute_heatmap(sigma=21)
    with pytest.raises(ValueError, match="annotation_format"):
        analyzer.compute_heatmap(annotation_format="obb")
    for invalid_filter in (True, -1, 1.5):
        with pytest.raises(ValueError, match="class_filter"):
            analyzer.compute_heatmap(class_filter=invalid_filter)


def test_recursive_detection_scan_keeps_valid_rows_after_bad_rows(tmp_path) -> None:
    _write(
        tmp_path / "root.TXT",
        "0 0.5 0.5 0.2 0.2\n"
        "not-a-class 0.1 0.1 0.2 0.2\n"
        "0 nan 0.5 0.2 0.2\n"
        "1 0.9 0.9 0.1 0.1\n",
    )
    _write(tmp_path / "nested" / "next.txt", "0 0.1 0.1 0.1 0.1\n")

    result = AnnotationHeatmap(tmp_path, _config()).compute_heatmap(
        class_filter=0,
    )

    assert result["scanned_files"] == 2
    assert result["total_annotations"] == 2
    assert result["invalid_annotations"] == 2
    assert result["failed_files"] == 0
    assert len(result["errors"]) == 2
    assert result["heatmap_bgr"].shape == (128, 128, 3)
    assert result["heatmap_bgr"].dtype == np.uint8
    assert result["center_bias"] == pytest.approx(0.5)
    assert result["edge_bias"] == pytest.approx(0.5)
    assert result["horizontal_bias"] == pytest.approx(-0.5)
    assert result["vertical_bias"] == pytest.approx(-0.5)


@pytest.mark.parametrize(
    ("annotation_format", "row", "expected_center_bias"),
    [
        ("detect", "0 0.5 0.5 0.2 0.2\n", 1.0),
        ("pose", "0 0.5 0.5 0.2 0.2 0.4 0.6 2\n", 1.0),
        ("segment", "0 0.0 0.0 0.2 0.0 0.2 0.2\n", 0.0),
        ("auto", "0 0.5 0.5 0.2 0.2 0.4 0.6 2\n", 1.0),
        ("auto", "0 0.0 0.0 0.2 0.0 0.2 0.2\n", 0.0),
    ],
)
def test_supported_annotation_formats(
    tmp_path,
    annotation_format,
    row,
    expected_center_bias,
) -> None:
    _write(tmp_path / "labels.txt", row)

    result = AnnotationHeatmap(tmp_path, _config()).compute_heatmap(
        annotation_format=annotation_format,
    )

    assert result["annotation_format"] == annotation_format
    assert result["total_annotations"] == 1
    assert result["invalid_annotations"] == 0
    assert result["center_bias"] == expected_center_bias


@pytest.mark.parametrize(
    ("annotation_format", "row"),
    [
        ("detect", "-1 0.5 0.5 0.2 0.2"),
        ("detect", "0 0.5 0.5 0 0.2"),
        ("detect", "0 1.2 0.5 0.2 0.2"),
        ("detect", "0 bad 0.5 0.2 0.2"),
        ("detect", "0 0.5 0.5 0.2"),
        ("detect", "0 0.5 0.5 0.2 0.2 extra"),
        ("segment", "0 0 0 1 0"),
        ("segment", "0 0 0 1 0 1"),
        ("segment", "0 0 0 1 0 2 1"),
        ("pose", "0 0.5 0.5 0.2 0.2 0.5"),
        ("pose", "0 0.5 0.5 0.2 0.2 1.5 0.5 2"),
        ("pose", "0 0.5 0.5 0.2 0.2 0.5 0.5 1.5"),
        ("auto", "0 0.1 0.2 0.3 0.4 0.5"),
        ("auto", "0 0.5 0.5 0.2 0.2 0.4 0.6 bad"),
    ],
)
def test_invalid_annotation_rows_are_reported(
    tmp_path,
    annotation_format,
    row,
) -> None:
    _write(tmp_path / "labels.txt", row)

    result = AnnotationHeatmap(tmp_path, _config()).compute_heatmap(
        annotation_format=annotation_format,
    )

    assert result["total_annotations"] == 0
    assert result["invalid_annotations"] == 1
    assert len(result["errors"]) == 1


def test_error_records_are_bounded_and_blank_lines_are_ignored(
    tmp_path,
    monkeypatch,
) -> None:
    label_path = tmp_path / "labels.txt"
    unreadable_path = tmp_path / "unreadable.txt"
    _write(label_path, "\ninvalid\ninvalid\ninvalid\ninvalid\n")
    _write(unreadable_path, "0 0.5 0.5 0.2 0.2\n")
    original_read_text = Path.read_text

    def fail_last_file(self, *args, **kwargs):
        if self == unreadable_path:
            raise OSError("denied")
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_last_file)

    result = AnnotationHeatmap(
        tmp_path,
        _config(max_error_records=2),
    ).compute_heatmap()

    assert result["invalid_annotations"] == 4
    assert result["failed_files"] == 1
    assert len(result["errors"]) == 2


def test_directory_and_file_read_failures_are_visible(tmp_path, monkeypatch) -> None:
    missing = AnnotationHeatmap(tmp_path / "missing", _config()).compute_heatmap()
    assert missing["total_annotations"] == 0
    assert missing["errors"]

    label_path = tmp_path / "labels.txt"
    _write(label_path, "0 0.5 0.5 0.2 0.2\n")
    not_directory = AnnotationHeatmap(label_path, _config()).compute_heatmap()
    assert not_directory["errors"]

    original_read_text = Path.read_text

    def fail_label_read(self, *args, **kwargs):
        if self == label_path:
            raise UnicodeError("bad encoding")
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_label_read)
    failed = AnnotationHeatmap(tmp_path, _config()).compute_heatmap()
    assert failed["failed_files"] == 1
    assert "bad encoding" in failed["errors"][0]


def test_empty_directory_and_empty_constructor_path(tmp_path) -> None:
    result = AnnotationHeatmap(tmp_path, _config()).compute_heatmap()

    assert result["warnings"]
    assert result["errors"] == []
    with pytest.raises(ValueError, match="labels_dir"):
        AnnotationHeatmap(" ", _config())


def test_zero_blur_output_still_produces_a_valid_image(tmp_path, monkeypatch) -> None:
    _write(tmp_path / "labels.txt", "0 0.5 0.5 0.2 0.2\n")
    monkeypatch.setattr(
        cv2,
        "GaussianBlur",
        lambda density, *_args, **_kwargs: np.zeros_like(density),
    )

    result = AnnotationHeatmap(tmp_path, _config()).compute_heatmap()

    assert result["total_annotations"] == 1
    assert result["heatmap_bgr"].shape == (128, 128, 3)


def test_save_heatmap_creates_parent_and_checks_writer(tmp_path, monkeypatch) -> None:
    _write(tmp_path / "labels" / "sample.txt", "0 0.5 0.5 0.2 0.2\n")
    analyzer = AnnotationHeatmap(tmp_path / "labels", _config())
    output = tmp_path / "nested" / "heatmap.png"

    assert analyzer.save_heatmap(output) == str(output)
    assert output.is_file()

    with pytest.raises(ValueError, match="output_path"):
        analyzer.save_heatmap(" ")
    monkeypatch.setattr(cv2, "imwrite", lambda *_args, **_kwargs: False)
    with pytest.raises(OSError, match="保存热力图失败"):
        analyzer.save_heatmap(tmp_path / "false.png")

    def raise_cv_error(*_args, **_kwargs):
        raise cv2.error("write failed")

    monkeypatch.setattr(cv2, "imwrite", raise_cv_error)
    with pytest.raises(OSError, match="保存热力图失败"):
        analyzer.save_heatmap(tmp_path / "error.png")


def test_save_heatmap_rejects_missing_label_directory(tmp_path) -> None:
    analyzer = AnnotationHeatmap(tmp_path / "missing", _config())

    with pytest.raises(RuntimeError):
        analyzer.save_heatmap(tmp_path / "heatmap.png")


def test_report_uses_configured_thresholds_and_includes_diagnostics(tmp_path) -> None:
    _write(
        tmp_path / "labels.txt",
        "0 0.9 0.9 0.1 0.1\n"
        "0 0.6 0.6 0.2 0.2\n"
        "invalid\n",
    )
    analyzer = AnnotationHeatmap(
        tmp_path,
        _config(
            center_bias_threshold=0.0,
            edge_bias_threshold=0.0,
            directional_bias_threshold=0.0,
        ),
    )

    report = analyzer.generate_report()

    assert "存在中心偏见" in report
    assert "存在边缘偏见" in report
    assert report.count("偏差过大") == 2
    assert "无效标注数量: 1" in report
    assert "错误:" in report
    assert "建议:" in report


def test_report_includes_empty_directory_warning(tmp_path) -> None:
    report = AnnotationHeatmap(tmp_path, _config()).generate_report()

    assert "警告:" in report
    assert "正常" in report
