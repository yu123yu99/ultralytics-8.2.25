from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import yaml

import yolov8.utils.ai.intelligent_detection_analyzer as analyzer_module
import yolov8.utils.ai.intelligent_detection_reports as report_module
from yolov8.utils.ai.intelligent_detection_analyzer import (
    IntelligentDetectionAnalyzer,
    create_intelligent_detection_analyzer,
)
from yolov8.utils.ai.intelligent_detection_config import (
    CONFIG_PREFIX,
    IntelligentDetectionSettings,
)
from yolov8.utils.ai.intelligent_detection_records import (
    DetectionRecord,
    describe,
    histogram,
    normalize_detection_results,
)
from yolov8.utils.ai.intelligent_detection_reports import (
    render_html_report,
    render_json_report,
    render_text_report,
    to_json_compatible,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATHS = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)
BASE_CONFIG = {
    "confidence_bins": [0.0, 0.3, 0.5, 0.7, 0.9, 1.0],
    "low_confidence_threshold": 0.5,
    "confidence_anomaly_zscore": 2.0,
    "bbox_anomaly_zscore": 3.0,
    "class_imbalance_threshold": 0.5,
    "low_confidence_ratio_threshold": 0.3,
    "cluster_min_detections": 10,
    "cluster_relative_std_threshold": 0.3,
    "burst_min_detections": 20,
    "burst_class_percentage_threshold": 80.0,
    "burst_confidence_threshold": 0.4,
    "unusual_class_percentage_threshold": 5.0,
    "temporal_bin_count": 10,
    "temporal_trend_ratio_threshold": 0.2,
}


def config(**overrides):
    return {CONFIG_PREFIX: {**BASE_CONFIG, **overrides}}


def settings(**overrides) -> IntelligentDetectionSettings:
    return replace(
        IntelligentDetectionSettings.from_config(config()),
        **overrides,
    )


def analyzer(**overrides) -> IntelligentDetectionAnalyzer:
    return IntelligentDetectionAnalyzer(settings=settings(**overrides))


def detection(
    index: int,
    *,
    class_label: str | int = "person",
    confidence: float = 0.8,
    timestamp: float | None = None,
    bbox: list[float] | None = None,
) -> dict:
    result = {"class": class_label, "confidence": confidence}
    if timestamp is not None:
        result["timestamp"] = timestamp
    if bbox is not None:
        result["bbox"] = bbox
    return result


class FalseyLogger:
    def __init__(self) -> None:
        self.info_messages = []
        self.error_messages = []

    def __bool__(self) -> bool:
        return False

    def info(self, message, *args) -> None:
        self.info_messages.append(message % args if args else message)

    def error(self, message, *args) -> None:
        self.error_messages.append(message % args if args else message)


def test_configuration_is_synchronized_and_default_factory_loads_it() -> None:
    sections = []
    for relative_path in CONFIG_PATHS:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        sections.append(document[CONFIG_PREFIX])

    assert all(section == sections[0] for section in sections[1:])
    instance = create_intelligent_detection_analyzer()
    assert instance.settings.confidence_bins == (0.0, 0.3, 0.5, 0.7, 0.9, 1.0)


def test_settings_support_dotted_mapping_and_keyword_getter() -> None:
    dotted = {
        f"{CONFIG_PREFIX}.{name}": value for name, value in BASE_CONFIG.items()
    }
    assert IntelligentDetectionSettings.from_config(
        dotted
    ).temporal_bin_count == 10

    class KeywordGetter:
        def get(self, key, *, default):
            return dotted.get(key, default)

    assert IntelligentDetectionSettings.from_config(
        KeywordGetter()
    ).low_confidence_threshold == 0.5


def test_settings_reject_invalid_source_and_missing_values() -> None:
    with pytest.raises(TypeError, match="provide get"):
        IntelligentDetectionSettings.from_config(object())
    with pytest.raises(ValueError, match="Missing"):
        IntelligentDetectionSettings.from_config({CONFIG_PREFIX: {}})


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("confidence_bins", "invalid", "six values"),
        ("confidence_bins", [0, 0.5, 1], "six values"),
        ("confidence_bins", [0, 0.3, 0.5, 0.7, 0.9, 0.9], "from 0 to 1"),
        ("confidence_bins", [0, 0.3, 0.5, 0.5, 0.9, 1], "increasing"),
        ("low_confidence_threshold", True, "finite number"),
        ("low_confidence_threshold", 1.1, "between 0 and 1"),
        ("confidence_anomaly_zscore", 0, "greater than zero"),
        ("bbox_anomaly_zscore", float("inf"), "finite number"),
        ("class_imbalance_threshold", -0.1, "between 0 and 1"),
        ("low_confidence_ratio_threshold", "bad", "finite number"),
        ("cluster_min_detections", 2.5, "positive integer"),
        ("cluster_relative_std_threshold", 2, "between 0 and 1"),
        ("burst_min_detections", False, "finite number"),
        ("burst_class_percentage_threshold", 101, "between 0 and 100"),
        ("burst_confidence_threshold", -1, "between 0 and 1"),
        ("unusual_class_percentage_threshold", -1, "between 0 and 100"),
        ("temporal_bin_count", 0, "greater than zero"),
        ("temporal_trend_ratio_threshold", float("nan"), "finite number"),
    ],
)
def test_settings_reject_invalid_values(field, value, message) -> None:
    with pytest.raises(ValueError, match=message):
        IntelligentDetectionSettings.from_config(config(**{field: value}))


def test_detection_record_properties_and_statistic_helpers() -> None:
    empty = DetectionRecord(0, None, None, None, None)
    assert empty.bbox_area is None
    assert empty.bbox_center is None

    populated = DetectionRecord(1, "car", 0.9, (1.0, 2.0, 5.0, 8.0), 10.0)
    assert populated.bbox_area == 24.0
    assert populated.bbox_center == (3.0, 5.0)
    assert describe([]) == {
        "mean": 0.0,
        "median": 0.0,
        "std": 0.0,
        "min": 0.0,
        "max": 0.0,
    }
    assert describe([1.0, 3.0]) == {
        "mean": 2.0,
        "median": 2.0,
        "std": 1.0,
        "min": 1.0,
        "max": 3.0,
    }
    assert histogram([0.0, 0.3, 1.0], [0.0, 0.3, 0.5, 1.0]) == [1, 1, 1]
    assert histogram([-1.0, 2.0], [0.0, 0.5, 1.0]) == [0, 0]


def test_normalization_accepts_numpy_scalars_and_datetimes_without_mutation() -> None:
    timestamp = datetime(2026, 1, 2, 3, 4, 5)
    source = [
        {
            "class": np.int64(2),
            "confidence": np.float32(0.75),
            "bbox": [np.float32(1), 2, 4, 8],
            "timestamp": timestamp,
        }
    ]
    snapshot = list(source[0]["bbox"])

    records = normalize_detection_results(source)

    assert records[0].class_label == 2
    assert records[0].confidence == pytest.approx(0.75)
    assert records[0].bbox == (1.0, 2.0, 4.0, 8.0)
    assert records[0].timestamp == timestamp.timestamp()
    assert source[0]["bbox"] == snapshot

    float_class = normalize_detection_results([{"class": 1.5}])
    assert float_class[0].class_label == 1.5


def test_normalization_handles_scalar_and_datetime_conversion_failures() -> None:
    class BrokenScalar:
        def item(self):
            raise ValueError("broken")

    class InfiniteDatetime(datetime):
        def timestamp(self):
            return float("inf")

    with pytest.raises(TypeError, match="string or finite number"):
        normalize_detection_results([{"class": BrokenScalar()}])
    with pytest.raises(ValueError, match="timestamp must be finite"):
        normalize_detection_results([{"timestamp": InfiniteDatetime(2026, 1, 1)}])


@pytest.mark.parametrize(
    ("results", "error", "message"),
    [
        ("bad", TypeError, "sequence"),
        ([None], TypeError, "mapping"),
        ([{"class": ""}], ValueError, "must not be empty"),
        ([{"class": True}], TypeError, "string or finite number"),
        ([{"class": object()}], TypeError, "string or finite number"),
        ([{"class": float("nan")}], ValueError, "finite"),
        ([{"confidence": "bad"}], TypeError, "finite number"),
        ([{"confidence": float("nan")}], ValueError, "finite"),
        ([{"confidence": -0.1}], ValueError, "between 0 and 1"),
        ([{"confidence": 1.1}], ValueError, "between 0 and 1"),
        ([{"bbox": "bad"}], TypeError, "four-value sequence"),
        ([{"bbox": [1, 2, 3]}], ValueError, "four values"),
        ([{"bbox": [1, 2, "x", 4]}], TypeError, "finite number"),
        ([{"bbox": [1, 2, 1, 4]}], ValueError, "positive width"),
        ([{"bbox": [1, 4, 2, 4]}], ValueError, "positive width"),
        ([{"timestamp": True}], TypeError, "finite number"),
        ([{"timestamp": float("inf")}], ValueError, "finite"),
    ],
)
def test_normalization_rejects_corrupt_records(results, error, message) -> None:
    with pytest.raises(error, match=message):
        normalize_detection_results(results)


def test_empty_and_partial_results_have_deterministic_native_outputs() -> None:
    instance = analyzer()
    assert instance.analyze_detection_results([]) == {"error": "无检测结果"}

    analysis = instance.analyze_detection_results(
        [
            {},
            {"class": 1},
            {"confidence": 1.0},
            {"bbox": [0, 0, 2, 3]},
        ]
    )
    assert analysis["summary"] == {
        "total_detections": 4,
        "unique_classes": 1,
        "class_list": [1],
        "avg_confidence": 1.0,
        "min_confidence": 1.0,
        "max_confidence": 1.0,
    }
    assert analysis["class_analysis"]["statistics"][1]["percentage"] == 100.0
    assert analysis["confidence_analysis"]["distribution"]["excellent (0.9-1.0)"] == 1
    assert analysis["spatial_analysis"]["analyzed_bboxes"] == 1
    assert analysis["temporal_analysis"] == {}
    json.dumps(analysis, allow_nan=False)

    no_confidence = instance.analyze_detection_results([{"class": "person"}])
    assert no_confidence["confidence_analysis"] == {}
    assert no_confidence["anomaly_detection"]["low_confidence_detections"] == []


def test_complete_analysis_covers_class_confidence_and_spatial_recommendations() -> None:
    records = [
        detection(
            index,
            class_label="major" if index < 11 else "minor",
            confidence=0.2 if index < 5 else 0.8,
            bbox=[10.0, 10.0, 12.0, 12.0],
        )
        for index in range(12)
    ]
    instance = analyzer(
        cluster_min_detections=10,
        cluster_relative_std_threshold=0.3,
    )

    analysis = instance.analyze_detection_results(records)

    assert analysis["class_analysis"]["imbalance_ratio"] == pytest.approx(10 / 11)
    assert analysis["confidence_analysis"]["low_confidence_count"] == 5
    assert analysis["spatial_analysis"]["density_analysis"]["clustered"] is True
    assert any("类别不平衡" in item for item in analysis["recommendations"])
    assert any("低置信度" in item for item in analysis["recommendations"])
    assert any("聚集分布" in item for item in analysis["recommendations"])


@pytest.mark.parametrize(
    ("time_window", "error"),
    [
        (True, TypeError),
        ("1", TypeError),
        (0, ValueError),
        (-1, ValueError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
    ],
)
def test_temporal_analysis_rejects_invalid_windows(time_window, error) -> None:
    with pytest.raises(error, match="positive finite"):
        analyzer().analyze_detection_results(
            [detection(0, timestamp=1.0)],
            time_window,
        )


def test_temporal_analysis_filters_window_and_handles_equal_timestamps() -> None:
    instance = analyzer(temporal_bin_count=4)
    analysis = instance.analyze_detection_results(
        [
            detection(0, timestamp=0.0),
            detection(1, timestamp=9.0),
            detection(2, timestamp=10.0),
        ],
        time_window=2.0,
    )
    temporal = analysis["temporal_analysis"]
    assert temporal["analyzed_detections"] == 2
    assert temporal["detection_rate"] == 1.0
    assert temporal["time_span"] == 1.0
    assert temporal["distribution"]["bins"] == [1, 0, 0, 1]
    assert temporal["trend"] == "stable"

    equal = instance.analyze_detection_results(
        [detection(index, timestamp=5.0) for index in range(3)]
    )["temporal_analysis"]
    assert equal["time_span"] == 0.0
    assert equal["detection_rate"] == 3.0
    assert equal["distribution"]["bins"] == [3, 0, 0, 0]
    assert equal["trend"] == "stable"


def test_temporal_trend_uses_bucket_density_not_input_order() -> None:
    instance = analyzer(temporal_bin_count=4, temporal_trend_ratio_threshold=0.2)
    increasing = [0.0, 8.0, 8.1, 8.2, 9.0]
    decreasing = [0.0, 0.1, 0.2, 1.0, 9.0]

    increasing_analysis = instance.analyze_detection_results(
        [detection(index, timestamp=value) for index, value in enumerate(reversed(increasing))]
    )
    decreasing_analysis = instance.analyze_detection_results(
        [detection(index, timestamp=value) for index, value in enumerate(decreasing)]
    )

    assert increasing_analysis["temporal_analysis"]["trend"] == "increasing"
    assert decreasing_analysis["temporal_analysis"]["trend"] == "decreasing"


def test_statistical_anomalies_keep_original_indexes() -> None:
    records = [
        detection(
            index,
            confidence=0.0 if index == 9 else 0.9,
            bbox=[0, 0, 100, 100] if index == 9 else [0, 0, 1, 1],
        )
        for index in range(10)
    ]
    analysis = analyzer(
        confidence_anomaly_zscore=2.0,
        bbox_anomaly_zscore=2.0,
    ).analyze_detection_results(records)

    assert analysis["anomaly_detection"]["low_confidence_detections"] == [
        {"index": 9, "confidence": 0.0, "class": "person"}
    ]
    assert analysis["anomaly_detection"]["outlier_bboxes"][0]["index"] == 9
    assert any("异常低置信度" in item for item in analysis["recommendations"])
    assert any("异常边界框" in item for item in analysis["recommendations"])


def test_unusual_class_and_burst_detection_are_implemented() -> None:
    unusual_records = [
        detection(index, class_label="common", confidence=0.9)
        for index in range(19)
    ] + [detection(19, class_label="rare", confidence=0.9)]
    unusual = analyzer().analyze_detection_results(unusual_records)
    assert unusual["anomaly_detection"]["unusual_classes"] == [
        {"class": "rare", "count": 1, "percentage": 5.0}
    ]
    assert any("低频类别" in item for item in unusual["recommendations"])

    burst_records = [
        detection(index, class_label="false_alarm", confidence=0.2)
        for index in range(19)
    ] + [detection(19, class_label="other", confidence=0.9)]
    burst = analyzer().analyze_detection_results(burst_records)
    assert "false_alarm" in burst["anomaly_detection"]["burst_warning"]
    assert any("误检突发流量" in item for item in burst["recommendations"])


def test_normal_analysis_emits_only_normal_recommendation() -> None:
    analysis = analyzer().analyze_detection_results(
        [
            detection(0, class_label="a", confidence=0.8),
            detection(1, class_label="b", confidence=0.9),
        ]
    )
    assert analysis["recommendations"] == ["检测结果正常，未发现明显问题"]


def test_analysis_statistics_record_success_failure_and_reset() -> None:
    instance = analyzer()
    instance.analyze_detection_results([])
    with pytest.raises(TypeError):
        instance.analyze_detection_results("invalid")

    statistics = instance.get_statistics()
    assert statistics["total_analyses"] == 2
    assert statistics["successful_analyses"] == 1
    assert statistics["failed_analyses"] == 1
    assert statistics["analysis_success_rate"] == 0.5
    assert statistics["report_success_rate"] == 0.0

    instance.reset_statistics()
    assert instance.get_statistics()["total_analyses"] == 0

    instance._statistics.clear()
    instance.reset_statistics()


def test_json_compatibility_handles_numpy_paths_datetimes_and_sets(tmp_path) -> None:
    value = {
        1: np.float32(0.5),
        "array": np.array([1, 2]),
        "path": tmp_path,
        "time": datetime(2026, 1, 1),
        "items": {3, 4},
    }
    compatible = to_json_compatible(value)

    assert compatible["1"] == pytest.approx(0.5)
    assert compatible["array"] == [1, 2]
    assert compatible["path"] == str(tmp_path)
    assert compatible["time"] == "2026-01-01T00:00:00"
    json.loads(render_json_report(value))


def test_json_compatibility_returns_objects_when_optional_converters_fail() -> None:
    class BrokenConverters:
        item = None

        def tolist(self):
            raise TypeError("broken")

    value = BrokenConverters()
    assert to_json_compatible(value) is value


def test_report_renderers_tolerate_partial_analysis_and_escape_html() -> None:
    analysis = {
        "summary": {
            "total_detections": 1,
            "unique_classes": 1,
            "avg_confidence": 0.75,
        },
        "class_analysis": {
            "statistics": {
                "<script>alert(1)</script>": {
                    "count": 1,
                    "percentage": 100,
                    "avg_confidence": 0.75,
                }
            }
        },
        "recommendations": ["<b>unsafe</b>"],
    }
    generated_at = datetime(2026, 2, 3, 4, 5, 6)

    text = render_text_report(analysis, generated_at)
    html = render_html_report(analysis, generated_at)

    assert "生成时间: 2026-02-03 04:05:06" in text
    assert "数量: 1 (100.0%)" in text
    assert "<script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<b>unsafe</b>" not in html
    assert "&lt;b&gt;unsafe&lt;/b&gt;" in html


@pytest.mark.parametrize(
    ("report_format", "suffix", "expected"),
    [
        ("JSON", ".json", '"summary"'),
        ("text", ".txt", "检测结果智能分析报告"),
        ("html", ".html", "<!DOCTYPE html>"),
    ],
)
def test_generate_report_publishes_all_formats_atomically(
    tmp_path, report_format, suffix, expected
) -> None:
    falsey_logger = FalseyLogger()
    instance = IntelligentDetectionAnalyzer(
        logger=falsey_logger,
        settings=settings(),
    )
    analysis = instance.analyze_detection_results([detection(0)])
    target = tmp_path / "nested" / f"report{suffix}"

    assert instance.generate_report(analysis, target, report_format)
    assert expected in target.read_text(encoding="utf-8")
    assert falsey_logger.info_messages
    assert instance.get_statistics()["report_success_rate"] == 1.0


def test_generate_report_validates_contract_before_counting() -> None:
    instance = analyzer()
    with pytest.raises(TypeError, match="analysis"):
        instance.generate_report([], "report.txt")
    with pytest.raises(TypeError, match="format"):
        instance.generate_report({}, "report.txt", None)
    with pytest.raises(ValueError, match="one of"):
        instance.generate_report({}, "report.txt", "pdf")
    with pytest.raises(ValueError, match="output_path"):
        instance.generate_report({}, "", "text")
    assert instance.get_statistics()["total_reports"] == 0


def test_generate_report_records_serialization_and_publish_failures(
    tmp_path, monkeypatch
) -> None:
    falsey_logger = FalseyLogger()
    instance = IntelligentDetectionAnalyzer(
        falsey_logger,
        settings=settings(),
    )
    assert not instance.generate_report(
        {"value": float("nan")},
        tmp_path / "invalid.json",
        "json",
    )

    monkeypatch.setattr(analyzer_module, "write_report", lambda *_args: False)
    assert not instance.generate_report({}, tmp_path / "failed.txt", "text")

    statistics = instance.get_statistics()
    assert statistics["total_reports"] == 2
    assert statistics["failed_reports"] == 2
    assert statistics["successful_reports"] == 0
    assert statistics["report_success_rate"] == 0.0
    assert len(falsey_logger.error_messages) == 2


def test_report_write_helper_forwards_to_atomic_write(tmp_path, monkeypatch) -> None:
    calls = []

    def fake_atomic_write(path, content, encoding):
        calls.append((path, content, encoding))
        return True

    monkeypatch.setattr(report_module, "atomic_write", fake_atomic_write)
    target = tmp_path / "report.txt"
    assert report_module.write_report(target, "payload")
    assert calls == [(target, "payload", "utf-8")]


def test_private_report_facades_delegate_to_renderers() -> None:
    analysis = {"summary": {}, "recommendations": []}
    assert "检测结果智能分析报告" in analyzer()._generate_text_report(analysis)
    assert "<!DOCTYPE html>" in analyzer()._generate_html_report(analysis)
