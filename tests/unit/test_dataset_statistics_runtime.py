from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest

import yolov8.utils.data.dataset_statistics as statistics_module
import yolov8.utils.data.dataset_statistics_config as config_module
from yolov8.utils.data.dataset_statistics import (
    DatasetStatistics,
    DatasetStatisticsAnalyzer,
    create_dataset_statistics_analyzer,
)
from yolov8.utils.data.dataset_statistics_config import DatasetStatisticsSettings


def _config(**overrides):
    values = {
        "recursive": True,
        "small_object_area_threshold": 0.01,
        "max_reported_issues": 100,
        "max_workers": 2,
        "chart_dpi": 72,
        "aspect_ratio_bins": 5,
        "class_chart_size": [4, 3],
        "image_size_chart_size": [4, 3],
        "aspect_ratio_chart_size": [4, 3],
    }
    values.update(overrides)
    return {
        "data_pipeline": {
            "image": {"extensions": [".jpg", ".png"]},
            "dataset_statistics": values,
        }
    }


def _write_image(path: Path, width: int, height: int, value: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((height, width, 3), value, dtype=np.uint8)
    success, encoded = cv2.imencode(path.suffix, image)
    assert success
    encoded.tofile(path)


def _write_label(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _empty_stats() -> DatasetStatistics:
    return DatasetStatistics(
        total_images=0,
        total_annotations=0,
        classes=[],
        class_distribution={},
        image_sizes=[],
        aspect_ratios=[],
        annotation_density=0.0,
        average_objects_per_image=0.0,
    )


def test_analysis_uses_nested_keys_and_separates_density_from_small_objects(
    tmp_path,
) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    _write_image(images / "train" / "shared.jpg", 20, 10, 10)
    _write_image(images / "val" / "shared.jpg", 10, 20, 20)
    _write_image(images / "val" / "unlabeled.png", 12, 12, 30)
    broken = images / "train" / "broken.jpg"
    broken.parent.mkdir(parents=True, exist_ok=True)
    broken.write_bytes(b"broken")
    _write_label(
        labels / "train" / "shared.txt",
        "\n".join(
            (
                "0 0.5 0.5 0.05 0.1",
                "1 0.5 0.5 0.2 0.2",
                "",
                "-1 0.5 0.5 0.2 0.2",
                "0 nan 0.5 0.2 0.2",
                "0 x 0.5 0.2 0.2",
                "0 0.5 0.5 0.2 0.2 extra",
            )
        ),
    )
    _write_label(labels / "val" / "shared.txt", "1 0.5 0.5 0.2 0.2\n")
    _write_label(labels / "test" / "ghost.txt", "0 0.5 0.5 0.2 0.2\n")

    stats = DatasetStatisticsAnalyzer(config=_config()).analyze_dataset(
        images,
        labels,
        classes=["person", "defect"],
    )

    assert stats.total_images == 4
    assert stats.total_annotations == 3
    assert stats.class_distribution == {"defect": 2, "person": 1}
    assert sorted(stats.image_sizes) == [(10, 20), (12, 12), (20, 10)]
    assert sorted(stats.aspect_ratios) == [0.5, 1.0, 2.0]
    assert stats.labeled_images == 2
    assert stats.unlabeled_images == 2
    assert stats.annotation_density == 0.5
    assert stats.average_objects_per_image == 0.75
    assert stats.small_object_ratio == pytest.approx(1 / 3)
    assert stats.invalid_images == 1
    assert stats.invalid_annotations == 4
    assert stats.missing_labels == 2
    assert stats.orphan_labels == 1
    assert stats.total_label_files == 3
    assert {issue["kind"] for issue in stats.validation_issues} >= {
        "invalid_image",
        "invalid_annotation",
        "missing_label",
        "orphan_label",
    }


def test_analysis_discovers_classes_and_reports_duplicate_image_keys(
    tmp_path,
) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    _write_image(images / "frame.jpg", 8, 8)
    _write_image(images / "frame.png", 8, 8)
    _write_label(labels / "frame.txt", "2 0.5 0.5 0.2 0.2\n")

    stats = DatasetStatisticsAnalyzer(config=_config()).analyze_dataset(
        images,
        labels,
    )

    assert stats.classes == ["class_2"]
    assert stats.class_distribution == {"class_2": 1}
    assert stats.duplicate_images == 1
    assert stats.labeled_images == 2
    assert any(
        issue["kind"] == "duplicate_image"
        for issue in stats.validation_issues
    )


def test_analysis_caps_issues_and_handles_unreadable_labels(tmp_path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    _write_image(images / "one.jpg", 8, 8)
    _write_image(images / "two.jpg", 8, 8)
    bad_label = labels / "one.txt"
    bad_label.parent.mkdir(parents=True)
    bad_label.write_bytes(b"\xff\xfe")
    _write_label(labels / "ghost.txt", "0 0.5 0.5 0.2 0.2\n")
    analyzer = DatasetStatisticsAnalyzer(
        config=_config(max_reported_issues=1),
    )

    stats = analyzer.analyze_dataset(images, labels, classes=["object"])

    assert len(stats.validation_issues) == 1
    assert stats.omitted_issue_count >= 2
    assert stats.invalid_annotations == 1
    assert stats.total_annotations == 0


def test_nonrecursive_analysis_ignores_nested_files(tmp_path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    _write_image(images / "top.jpg", 8, 8)
    _write_image(images / "nested" / "hidden.jpg", 8, 8)
    _write_label(labels / "top.txt", "0 0.5 0.5 0.2 0.2\n")
    _write_label(labels / "nested" / "hidden.txt", "0 0.5 0.5 0.2 0.2\n")

    stats = DatasetStatisticsAnalyzer(
        config=_config(recursive=False),
    ).analyze_dataset(images, labels)

    assert stats.total_images == 1
    assert stats.total_label_files == 1
    assert stats.total_annotations == 1


def test_empty_dataset_and_invalid_decoded_dimensions(monkeypatch, tmp_path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    analyzer = DatasetStatisticsAnalyzer(config=_config())

    empty = analyzer.analyze_dataset(images, labels)

    assert empty.total_images == 0
    assert empty.annotation_density == 0.0
    assert empty.small_object_ratio == 0.0

    image_path = images / "frame.jpg"
    _write_image(image_path, 8, 8)
    _write_label(labels / "frame.txt", "0 0.5 0.5 0.2 0.2\n")
    class InvalidDimensions:
        size = 1
        shape = (0, 1, 3)

    monkeypatch.setattr(
        statistics_module,
        "_decode_image",
        lambda _path: InvalidDimensions(),
    )
    invalid = analyzer.analyze_dataset(images, labels)

    assert invalid.invalid_images == 1
    assert invalid.image_sizes == []


def test_duplicate_label_reporting_uses_relative_index_evidence(
    monkeypatch,
    tmp_path,
) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    _write_image(images / "frame.jpg", 8, 8)
    label = labels / "frame.txt"
    _write_label(label, "0 0.5 0.5 0.2 0.2\n")
    original_index = statistics_module._index_paths

    def duplicate_label_index(paths, root):
        indexed, duplicates = original_index(paths, root)
        if root == labels.resolve():
            duplicates = [label.resolve()]
        return indexed, duplicates

    monkeypatch.setattr(statistics_module, "_index_paths", duplicate_label_index)

    stats = DatasetStatisticsAnalyzer(config=_config()).analyze_dataset(
        images,
        labels,
    )

    assert stats.duplicate_labels == 1
    assert any(
        issue["kind"] == "duplicate_label"
        for issue in stats.validation_issues
    )


@pytest.mark.parametrize(
    ("classes", "match"),
    [
        ("object", "sequence"),
        ([""], "unique"),
        (["same", "same"], "unique"),
    ],
)
def test_analysis_rejects_invalid_classes(tmp_path, classes, match) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    analyzer = DatasetStatisticsAnalyzer(config=_config())

    with pytest.raises(ValueError, match=match):
        analyzer.analyze_dataset(images, labels, classes=classes)

    lifecycle = analyzer.get_statistics()
    assert lifecycle["total_analyses"] == 1
    assert lifecycle["failed_analyses"] == 1


def test_analysis_rejects_invalid_directories_and_reset_statistics(
    tmp_path,
) -> None:
    analyzer = DatasetStatisticsAnalyzer(config=_config())
    existing_file = tmp_path / "file"
    existing_file.write_text("x", encoding="utf-8")

    with pytest.raises(ValueError, match="non-empty"):
        analyzer.analyze_dataset("", tmp_path)
    with pytest.raises(FileNotFoundError):
        analyzer.analyze_dataset(tmp_path / "missing", tmp_path)
    with pytest.raises(NotADirectoryError):
        analyzer.analyze_dataset(existing_file, tmp_path)

    assert analyzer.get_statistics()["failed_analyses"] == 3
    analyzer.reset_statistics()
    assert analyzer.get_statistics() == {
        "total_analyses": 0,
        "successful_analyses": 0,
        "failed_analyses": 0,
        "total_images_analyzed": 0,
        "total_annotations_analyzed": 0,
        "visualization_attempts": 0,
        "successful_visualizations": 0,
        "failed_visualizations": 0,
        "generated_charts": 0,
        "successful_exports": 0,
        "failed_exports": 0,
        "last_analysis": None,
    }


def test_shared_analyzer_tracks_concurrent_successes(tmp_path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    _write_image(images / "frame.jpg", 8, 8)
    _write_label(labels / "frame.txt", "0 0.5 0.5 0.2 0.2\n")
    analyzer = DatasetStatisticsAnalyzer(config=_config(max_workers=1))

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(
            executor.map(
                lambda _index: analyzer.analyze_dataset(images, labels),
                range(8),
            )
        )

    assert all(stats.total_annotations == 1 for stats in results)
    lifecycle = analyzer.get_statistics()
    assert lifecycle["total_analyses"] == 8
    assert lifecycle["successful_analyses"] == 8
    assert lifecycle["total_images_analyzed"] == 8
    assert lifecycle["last_analysis"]["total_annotations"] == 1


def test_visualization_generates_real_charts_and_handles_failures(
    monkeypatch,
    tmp_path,
) -> None:
    stats = DatasetStatistics(
        total_images=2,
        total_annotations=3,
        classes=["a", "b"],
        class_distribution={"a": 1, "b": 2},
        image_sizes=[(10, 20), (20, 10)],
        aspect_ratios=[0.5, 2.0],
        annotation_density=1.0,
        average_objects_per_image=1.5,
    )
    analyzer = DatasetStatisticsAnalyzer(config=_config())

    charts = analyzer.generate_visualization(stats, tmp_path / "charts")

    assert set(charts) == {"class_distribution", "image_size", "aspect_ratio"}
    assert all(Path(path).stat().st_size > 0 for path in charts.values())
    assert analyzer.generate_visualization(_empty_stats(), tmp_path / "empty") == {}

    monkeypatch.setattr(statistics_module, "MATPLOTLIB_AVAILABLE", False)
    assert analyzer.generate_visualization(stats, tmp_path / "missing") == {}
    monkeypatch.setattr(statistics_module, "MATPLOTLIB_AVAILABLE", True)
    assert analyzer.generate_visualization(object(), tmp_path / "bad") == {}

    lifecycle = analyzer.get_statistics()
    assert lifecycle["visualization_attempts"] == 4
    assert lifecycle["successful_visualizations"] == 2
    assert lifecycle["failed_visualizations"] == 2
    assert lifecycle["generated_charts"] == 3


def test_visualization_cleans_up_after_save_failure(monkeypatch, tmp_path) -> None:
    analyzer = DatasetStatisticsAnalyzer(config=_config())
    stats = DatasetStatistics(
        total_images=1,
        total_annotations=1,
        classes=["a"],
        class_distribution={"a": 1},
        image_sizes=[],
        aspect_ratios=[],
        annotation_density=1.0,
        average_objects_per_image=1.0,
    )
    existing_figure = statistics_module.plt.figure()
    monkeypatch.setattr(
        statistics_module.matplotlib.figure.Figure,
        "savefig",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("save")),
    )

    assert analyzer.generate_visualization(stats, tmp_path / "charts") == {}
    assert analyzer.get_statistics()["failed_visualizations"] == 1
    assert existing_figure.number in statistics_module.plt.get_fignums()
    statistics_module.plt.close(existing_figure)


def test_visualization_handles_empty_aspect_ratios_and_missing_output(
    monkeypatch,
    tmp_path,
) -> None:
    analyzer = DatasetStatisticsAnalyzer(config=_config())
    class_only = DatasetStatistics(
        total_images=1,
        total_annotations=1,
        classes=["a"],
        class_distribution={"a": 1},
        image_sizes=[],
        aspect_ratios=[],
        annotation_density=1.0,
        average_objects_per_image=1.0,
    )

    charts = analyzer.generate_visualization(class_only, tmp_path / "class-only")
    assert set(charts) == {"class_distribution"}
    assert analyzer.generate_visualization(class_only, "") == {}

    monkeypatch.setattr(
        statistics_module.matplotlib.figure.Figure,
        "savefig",
        lambda *_args, **_kwargs: None,
    )
    assert analyzer.generate_visualization(class_only, tmp_path / "not-saved") == {}


def test_export_is_complete_atomic_and_reports_failures(monkeypatch, tmp_path) -> None:
    stats = DatasetStatistics(
        total_images=2,
        total_annotations=1,
        classes=["object"],
        class_distribution={"object": 1},
        image_sizes=[(10, 20), (30, 40)],
        aspect_ratios=[0.5, 0.75],
        annotation_density=0.5,
        average_objects_per_image=0.5,
        small_object_ratio=1.0,
    )
    analyzer = DatasetStatisticsAnalyzer(config=_config())
    output = tmp_path / "nested" / "statistics.json"

    assert analyzer.export_statistics(stats, output) is True
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["small_object_ratio"] == 1.0
    assert payload["image_size_stats"] == {
        "min": [10.0, 20.0],
        "max": [30.0, 40.0],
        "average": [20.0, 30.0],
    }
    assert payload["aspect_ratio_stats"]["average"] == pytest.approx(0.625)
    assert analyzer.export_statistics(_empty_stats(), tmp_path / "empty.json")
    empty_payload = json.loads(
        (tmp_path / "empty.json").read_text(encoding="utf-8")
    )
    assert empty_payload["image_size_stats"]["average"] is None

    assert analyzer.export_statistics(object(), tmp_path / "bad.json") is False
    assert analyzer.export_statistics(stats, "") is False
    monkeypatch.setattr(
        statistics_module.os,
        "replace",
        lambda *_args: (_ for _ in ()).throw(OSError("publish")),
    )
    failed_output = tmp_path / "failed.json"
    assert analyzer.export_statistics(stats, failed_output) is False
    assert not failed_output.exists()
    assert not list(tmp_path.glob(".*.tmp"))
    lifecycle = analyzer.get_statistics()
    assert lifecycle["successful_exports"] == 2
    assert lifecycle["failed_exports"] == 3


def test_decode_image_handles_filesystem_and_opencv_failures(
    monkeypatch,
    tmp_path,
) -> None:
    path = tmp_path / "image.jpg"
    path.write_bytes(b"x")
    monkeypatch.setattr(
        statistics_module.np,
        "fromfile",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("read")),
    )
    assert statistics_module._decode_image(path) is None
    monkeypatch.setattr(
        statistics_module.np,
        "fromfile",
        lambda *_args, **_kwargs: np.array([], dtype=np.uint8),
    )
    assert statistics_module._decode_image(path) is None
    monkeypatch.setattr(
        statistics_module.np,
        "fromfile",
        lambda *_args, **_kwargs: np.array([1], dtype=np.uint8),
    )
    monkeypatch.setattr(
        statistics_module.cv2,
        "imdecode",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            cv2.error("decode")
        ),
    )
    assert statistics_module._decode_image(path) is None


def test_factory_preserves_falsey_logger_and_config() -> None:
    class FalseyLogger:
        def __bool__(self):
            return False

        def info(self, *_args, **_kwargs):
            return None

        def warning(self, *_args, **_kwargs):
            return None

        def exception(self, *_args, **_kwargs):
            return None

    logger = FalseyLogger()
    analyzer = create_dataset_statistics_analyzer(
        logger,
        config=_config(max_workers=3),
    )

    assert analyzer.logger is logger
    assert analyzer.settings.max_workers == 3


def test_config_parsers_accept_supported_sources_and_reject_bad_values() -> None:
    settings = DatasetStatisticsSettings.from_config(_config())
    assert settings.recursive is True
    assert settings.small_object_area_threshold == 0.01
    assert settings.class_chart_size == (4.0, 3.0)
    assert config_module._read({"flat.key": 1}, "flat.key") == 1
    assert config_module._read({"nested": {"key": 2}}, "nested.key") == 2
    assert config_module._read({"nested": {}}, "nested.key") is config_module._MISSING
    assert config_module._read(object(), "key") is config_module._MISSING

    class PositionalConfig:
        def get(self, key, default, /):
            return {"value": 3}.get(key, default)

    assert config_module._read(PositionalConfig(), "value") == 3
    assert config_module._boolean("yes", "flag") is True
    assert config_module._boolean("off", "flag") is False
    assert config_module._boolean(1, "flag") is True
    assert config_module._positive_integer("3", "count") == 3
    assert config_module._unit_float("0.5", "threshold") == 0.5
    assert config_module._figure_size([2, 3], "size") == (2.0, 3.0)


@pytest.mark.parametrize(
    ("function", "value"),
    [
        (config_module._boolean, "maybe"),
        (config_module._boolean, 10**10000),
        (config_module._boolean, 2),
        (config_module._positive_integer, True),
        (config_module._positive_integer, "bad"),
        (config_module._positive_integer, 1.5),
        (config_module._unit_float, True),
        (config_module._unit_float, "bad"),
        (config_module._unit_float, 2),
        (config_module._figure_size, "2x3"),
        (config_module._figure_size, [1]),
        (config_module._figure_size, ["bad", 2]),
        (config_module._figure_size, [0, 2]),
    ],
    ids=[
        "bool-text",
        "bool-overflow",
        "bool-number",
        "int-bool",
        "int-text",
        "int-fraction",
        "float-bool",
        "float-text",
        "float-range",
        "size-text",
        "size-length",
        "size-value",
        "size-range",
    ],
)
def test_config_parsers_reject_invalid_values(function, value) -> None:
    with pytest.raises(ValueError):
        function(value, "setting")
