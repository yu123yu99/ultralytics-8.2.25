from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np


class DictConfig:
    def __init__(self, values: dict[str, object]) -> None:
        self.values = values

    def get(self, key: str, default=None):
        return self.values.get(key, default)


def test_inference_proxy_handles_string_redirect_levels_and_encode_failure(monkeypatch) -> None:
    from yolov8.deployment.inference_proxy import InferenceProxy

    proxy = InferenceProxy(
        config_manager=DictConfig(
            {
                "api.inference_proxy.url": "http://edge/infer",
                "api.inference_proxy.timeout_sec": 1.0,
                "api.inference_proxy.redirect_levels": "critical, high;medium",
            }
        )
    )

    assert proxy.redirect_levels == {"critical", "high", "medium"}
    assert proxy.should_redirect("high") is True
    assert proxy.should_redirect("low") is False

    monkeypatch.setattr(
        "yolov8.deployment.inference_proxy.requests.post",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("request should not be sent")),
    )
    monkeypatch.setattr(cv2, "imencode", lambda *_args, **_kwargs: (False, np.array([], dtype=np.uint8)))

    assert proxy.forward_request(np.zeros((4, 4, 3), dtype=np.uint8), {"risk": "high"}) is None


def test_inference_proxy_returns_none_for_non_200_response(monkeypatch) -> None:
    from yolov8.deployment.inference_proxy import InferenceProxy

    monkeypatch.setattr(cv2, "imencode", lambda *_args, **_kwargs: (True, np.array([1, 2, 3], dtype=np.uint8)))
    monkeypatch.setattr(
        "yolov8.deployment.inference_proxy.requests.post",
        lambda *_args, **_kwargs: SimpleNamespace(status_code=503, json=lambda: {"ok": False}),
    )

    proxy = InferenceProxy(
        remote_url="http://edge/infer",
        timeout_sec=1.0,
        redirect_levels=["critical"],
        config_manager=DictConfig({}),
    )

    assert proxy.forward_request(np.zeros((4, 4, 3), dtype=np.uint8), {}) is None


def test_quality_checker_empty_directory_sampling_does_not_crash(tmp_path) -> None:
    from yolov8.data.quality_checker import DatasetQualityChecker, check_dataset_quality

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()

    checker = DatasetQualityChecker(str(images), str(labels))
    image_result = checker._check_image_quality(sample_ratio=0.5, parallel=False)
    full_result = check_dataset_quality(
        str(images),
        str(labels),
        check_annotations=False,
        check_images=True,
        check_distribution=False,
        check_anomalies=False,
        sample_ratio=0.5,
        parallel=False,
    )

    assert image_result["total_images"] == 0
    assert image_result["checked_images"] == 0
    assert image_result["errors"] == []
    assert full_result["checks"]["images"]["checked_images"] == 0
    assert full_result["statistics"]["total_images"] == 0


def test_quality_checker_reports_annotations_distribution_anomalies_and_report(tmp_path) -> None:
    from yolov8.data.quality_checker import DatasetQualityChecker

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    classes = tmp_path / "classes.txt"
    classes.write_text("person\nforklift\nhelmet\n", encoding="utf-8")

    cv2.imwrite(str(images / "a.jpg"), np.full((16, 16, 3), 32, dtype=np.uint8))
    cv2.imwrite(str(images / "b.png"), np.full((64, 64, 3), 180, dtype=np.uint8))
    (labels / "a.txt").write_text("0 0.5 0.5 0.005 0.2\n", encoding="utf-8")
    (labels / "b.txt").write_text("1 1.2 0.5 0.2 0.2\n", encoding="utf-8")
    (labels / "orphan.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    checker = DatasetQualityChecker(str(images), str(labels), classes_file=str(classes))
    result = checker.check_dataset_quality(sample_ratio=1.0, parallel=False)
    report = checker.generate_report()
    stats = checker.get_statistics()
    sampled = checker._stratified_sample_images([images / "a.jpg", images / "b.png"], sample_ratio=0.5)

    assert result["checks"]["annotations"]["unmatched_labels"] == 1
    assert result["checks"]["images"]["checked_images"] == 2
    assert result["checks"]["distribution"]["statistics"]["helmet"]["count"] == 0
    assert result["checks"]["anomalies"]["total_anomalies"] >= 1
    assert result["overall_score"] < 100.0
    assert stats["total_checks"] >= 2
    assert f"{result['overall_score']:.1f}/100" in report
    assert sampled


def test_image_extension_config_normalizes_values_and_prefers_env(monkeypatch) -> None:
    from yolov8.utils.data.image_extensions import get_configured_image_extensions

    config = {"data_pipeline": {"image": {"extensions": ["JPEG", " .TIF", "jpeg"]}}}

    monkeypatch.setenv("YOLOV8_IMAGE_EXTENSIONS", "JPG; .BMP jpg WEBP")
    assert get_configured_image_extensions(config) == (".jpg", ".bmp", ".webp")

    monkeypatch.delenv("YOLOV8_IMAGE_EXTENSIONS")
    assert get_configured_image_extensions(config) == (".jpeg", ".tif")


def test_quality_checker_matches_non_jpg_png_image_suffixes(tmp_path) -> None:
    from yolov8.data.quality_checker import DatasetQualityChecker

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()

    cv2.imwrite(str(images / "jpeg_sample.jpeg"), np.full((20, 20, 3), 64, dtype=np.uint8))
    cv2.imwrite(str(images / "bmp_sample.bmp"), np.full((24, 16, 3), 96, dtype=np.uint8))
    (images / "webp_sample.webp").write_bytes(b"placeholder")
    for name in ("jpeg_sample", "bmp_sample", "webp_sample"):
        (labels / f"{name}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    checker = DatasetQualityChecker(str(images), str(labels))
    annotation_result = checker._check_annotation_consistency()
    image_result = checker._check_image_quality(parallel=False)
    full_result = checker.check_dataset_quality(
        check_annotations=True,
        check_images=False,
        check_distribution=False,
        check_anomalies=False,
    )

    assert annotation_result["matched_pairs"] == 3
    assert annotation_result["unmatched_labels"] == 0
    assert image_result["total_images"] == 3
    assert image_result["checked_images"] == 3
    assert full_result["statistics"]["total_images"] == 3


def test_dataset_statistics_counts_configured_image_suffixes(tmp_path) -> None:
    from yolov8.utils.data.dataset_statistics import DatasetStatisticsAnalyzer

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()

    cv2.imwrite(str(images / "jpeg_sample.jpeg"), np.full((20, 20, 3), 64, dtype=np.uint8))
    cv2.imwrite(str(images / "bmp_sample.bmp"), np.full((24, 16, 3), 96, dtype=np.uint8))
    (images / "webp_sample.webp").write_bytes(b"placeholder")
    for name in ("jpeg_sample", "bmp_sample", "webp_sample"):
        (labels / f"{name}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    stats = DatasetStatisticsAnalyzer().analyze_dataset(str(images), str(labels), classes=["defect"])

    assert stats.total_images == 3
    assert stats.total_annotations == 3
    assert stats.average_objects_per_image == 1.0
    assert stats.class_distribution == {"defect": 3}
    assert sorted(stats.image_sizes) == [(16, 24), (20, 20)]


def test_label_cleaner_skips_invalid_yolo_label_rows(tmp_path) -> None:
    from yolov8.data.label_cleaner import LabelCleaner

    label_file = tmp_path / "sample.txt"
    label_file.write_text(
        "\n".join(
            [
                "0 0.5 0.5 0.2 0.4",
                "bad 0.5 0.5 0.2 0.4",
                "1 0.1 nope 0.2 0.2",
                "2 0.25 0.75 0.1 0.2",
            ]
        ),
        encoding="utf-8",
    )

    cleaner = object.__new__(LabelCleaner)
    labels = cleaner._read_yolo_labels(str(label_file), img_w=100, img_h=200)

    assert labels == [
        (0, 40.0, 60.0, 60.0, 140.0),
        (2, 20.0, 130.0, 30.0, 170.0),
    ]


def test_label_cleaner_audit_dataset_counts_teacher_findings(tmp_path) -> None:
    from yolov8.data.label_cleaner import LabelCleaner

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    cv2.imwrite(str(images / "sample.jpg"), np.full((100, 100, 3), 96, dtype=np.uint8))
    (labels / "sample.txt").write_text("0 0.5 0.5 0.2 0.2\ninvalid row\n", encoding="utf-8")

    class Scalar:
        def __init__(self, value):
            self.value = value

        def item(self):
            return self.value

    class ArrayValue:
        def __init__(self, values):
            self.values = np.array(values, dtype=np.float32)

        def cpu(self):
            return self

        def numpy(self):
            return self.values

    class Box:
        def __init__(self, cls, xyxy, conf=0.9):
            self.cls = Scalar(cls)
            self.conf = Scalar(conf)
            self.xyxy = [ArrayValue(xyxy)]

    class Result:
        boxes = [
            Box(1, [40, 40, 60, 60]),
            Box(0, [45, 45, 65, 65]),
            Box(2, [5, 5, 15, 15]),
        ]

    cleaner = object.__new__(LabelCleaner)
    cleaner.model = lambda *_args, **_kwargs: [Result()]

    report = cleaner.audit_dataset(str(images), str(labels), conf_thres=0.5, iou_shift_thres=0.6)

    assert report["class_confusion"] == 1
    assert report["bounding_shift"] == 1
    assert report["missing_labels"] == 1
    assert str(images / "sample.jpg") in report["findings_by_file"]
