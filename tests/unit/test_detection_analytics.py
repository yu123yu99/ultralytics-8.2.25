from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from yolov8.utils.detection_analytics import (
    DetectionAnalytics,
    create_detection_analytics,
)
from yolov8.utils.detection_analytics_config import DetectionAnalyticsSettings
from yolov8.utils.detection_analytics_store import write_json_atomic
from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATHS = (
    PROJECT_ROOT / "config.yaml",
    PROJECT_ROOT / "config.example.yaml",
    PROJECT_ROOT / "config.yaml.stable",
    PROJECT_ROOT / "yolov8" / "config.yaml",
    PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
)
EXPECTED_CONFIG = {
    "history_file": "data/detections/detection_history.json",
    "report_directory": "runs/reports/detection_analytics",
    "max_history_records": 10000,
    "max_trend_periods": 10000,
    "confidence_medium_threshold": 0.5,
    "confidence_high_threshold": 0.7,
    "anomaly_modified_zscore_threshold": 3.5,
    "min_anomaly_periods": 3,
    "auto_save": True,
}


class _Config:
    def __init__(self, root: Path, **overrides) -> None:
        values = {
            "detection_analytics.history_file": str(root / "history.json"),
            "detection_analytics.report_directory": str(root / "reports"),
            "detection_analytics.max_history_records": 100,
            "detection_analytics.max_trend_periods": 100,
            "detection_analytics.confidence_medium_threshold": 0.5,
            "detection_analytics.confidence_high_threshold": 0.7,
            "detection_analytics.anomaly_modified_zscore_threshold": 3.5,
            "detection_analytics.min_anomaly_periods": 3,
            "detection_analytics.auto_save": True,
        }
        values.update(overrides)
        self._values = values

    def get(self, key: str, default=None):
        return self._values.get(key, default)


def _analytics(
    tmp_path: Path,
    *,
    history_file: Path | None = None,
    clock=None,
    **overrides,
) -> DetectionAnalytics:
    return DetectionAnalytics(
        str(history_file or tmp_path / "history.json"),
        logging.getLogger("test.detection_analytics"),
        config_manager=_Config(tmp_path, **overrides),
        clock=clock,
    )


def _detections(count: int, class_name: str = "person", confidence: float = 0.8):
    return [
        {"class": class_name, "confidence": confidence, "bbox": [0, 0, 1, 1]}
        for _ in range(count)
    ]


def test_detection_analytics_config_is_identical_in_all_canonical_configs():
    for path in CONFIG_PATHS:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert data["detection_analytics"] == EXPECTED_CONFIG, path


@pytest.mark.parametrize(
    "key,value,error_pattern",
    [
        ("detection_analytics.history_file", None, "配置缺失"),
        ("detection_analytics.report_directory", ".", "路径配置"),
        ("detection_analytics.max_history_records", True, "正整数"),
        ("detection_analytics.max_history_records", 1.5, "有限正整数"),
        ("detection_analytics.max_history_records", "bad", "正整数"),
        ("detection_analytics.max_trend_periods", 0, "有限正整数"),
        ("detection_analytics.confidence_medium_threshold", True, "有限数值"),
        ("detection_analytics.confidence_medium_threshold", "bad", "有限数值"),
        ("detection_analytics.confidence_medium_threshold", float("inf"), "有限数值"),
        ("detection_analytics.confidence_high_threshold", 0.4, "阈值"),
        ("detection_analytics.anomaly_modified_zscore_threshold", 0, "大于 0"),
        ("detection_analytics.min_anomaly_periods", 2, "至少需要 3"),
        ("detection_analytics.auto_save", "true", "布尔值"),
    ],
)
def test_settings_reject_invalid_values(tmp_path, key, value, error_pattern):
    with pytest.raises(ValueError, match=error_pattern):
        DetectionAnalyticsSettings.from_config(_Config(tmp_path, **{key: value}))


def test_explicit_new_history_path_is_honored_bounded_and_round_trips(tmp_path):
    history = tmp_path / "custom" / "new_history.json"
    analytics = _analytics(
        tmp_path,
        history_file=history,
        **{"detection_analytics.max_history_records": 3},
    )
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)

    for index in range(4):
        analytics.add_detection(
            _detections(1, confidence=0.5 + index * 0.1),
            timestamp=base + timedelta(seconds=index),
            source=f"camera-{index}",
        )

    assert analytics.history_file == history.resolve()
    assert history.is_file()
    assert len(analytics.detections) == 3
    assert analytics.detections[0]["source"] == "camera-1"
    assert analytics.get_statistics() == {
        "total_records": 3,
        "total_detections": 3,
        "total_analyses": 0,
        "history_file": str(history.resolve()),
    }

    reloaded = _analytics(
        tmp_path,
        history_file=history,
        **{"detection_analytics.max_history_records": 3},
    )
    assert len(reloaded.detections) == 3
    assert reloaded.detections[-1]["source"] == "camera-3"


def test_malformed_history_is_recovered_record_by_record(tmp_path):
    history = tmp_path / "history.json"
    history.write_text(
        json.dumps(
            {
                "detections": [
                    "bad",
                    {"timestamp": "bad", "detections": []},
                    {
                        "timestamp": "2026-01-01T00:00:00",
                        "count": 999,
                        "detections": [{"class_name": "car", "conf": "0.75"}],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    analytics = _analytics(tmp_path, history_file=history)

    assert len(analytics.detections) == 1
    assert analytics.detections[0]["count"] == 1
    assert analytics.detections[0]["detections"][0]["class"] == "car"
    assert analytics.detections[0]["timestamp"].endswith("+00:00")


@pytest.mark.parametrize(
    "payload",
    ["{broken", json.dumps({"detections": "not-a-list"})],
)
def test_corrupt_or_wrong_shape_history_falls_back_to_empty(tmp_path, payload):
    history = tmp_path / "history.json"
    history.write_text(payload, encoding="utf-8")

    analytics = _analytics(tmp_path, history_file=history)

    assert analytics.detections == []


def test_statistics_filter_timezone_distribution_and_empty_range(tmp_path):
    fixed_now = datetime(2026, 1, 2, 12, tzinfo=timezone.utc)
    analytics = _analytics(tmp_path, clock=lambda: fixed_now)
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    analytics.add_detection(_detections(1, "person", 0.8), base)
    analytics.add_detection(_detections(2, "car", 0.6), base + timedelta(seconds=2))
    analytics.add_detection(_detections(1, "person", 0.2), base + timedelta(seconds=4))

    stats = analytics.analyze_statistics(base + timedelta(seconds=1), base + timedelta(seconds=4))

    assert stats.total_detections == 3
    assert stats.unique_classes == ["car", "person"]
    assert stats.class_counts == {"car": 2, "person": 1}
    assert stats.confidence_distribution == {"high": 0, "medium": 2, "low": 1}
    assert stats.average_confidence == pytest.approx((0.6 + 0.6 + 0.2) / 3)
    assert stats.detection_rate == pytest.approx(1.5)
    assert stats.time_range == (base + timedelta(seconds=2), base + timedelta(seconds=4))

    empty = analytics.analyze_statistics(base + timedelta(days=10))
    assert empty.total_detections == 0
    assert empty.time_range == (fixed_now, fixed_now)
    with pytest.raises(ValueError, match="开始时间"):
        analytics.analyze_statistics(base + timedelta(days=1), base)
    end_filtered = analytics.analyze_statistics(end_time=base + timedelta(seconds=3))
    assert end_filtered.total_detections == 3


def test_hourly_trends_align_every_class_to_every_period(tmp_path):
    analytics = _analytics(tmp_path)
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    analytics.add_detection(_detections(1, "person", 0.9), base)
    analytics.add_detection(_detections(1, "car", 0.6), base + timedelta(hours=1))
    analytics.add_detection(
        _detections(1, "person", 0.7) + _detections(1, "car", 0.5),
        base + timedelta(hours=2),
    )

    trend = analytics.analyze_trends("hour")

    assert trend.period_labels == [
        "2026-01-01 00:00Z",
        "2026-01-01 01:00Z",
        "2026-01-01 02:00Z",
    ]
    assert trend.class_trends == {"car": [0, 1, 1], "person": [1, 0, 1]}
    assert trend.confidence_trend == pytest.approx([0.9, 0.6, 0.6])
    assert trend.total_detections == 4


def test_trends_fill_missing_periods_and_enforce_span_limit(tmp_path):
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    analytics = _analytics(tmp_path)
    analytics.add_detection(_detections(1, confidence=0.8), base)
    analytics.add_detection(_detections(1, confidence=0.6), base + timedelta(hours=2))

    trend = analytics.analyze_trends("hour")

    assert trend.period_labels == [
        "2026-01-01 00:00Z",
        "2026-01-01 01:00Z",
        "2026-01-01 02:00Z",
    ]
    assert trend.class_trends == {"person": [1, 0, 1]}
    assert trend.confidence_trend == pytest.approx([0.8, 0.0, 0.6])
    assert trend.anomaly_points == [base + timedelta(hours=1)]

    limited = _analytics(
        tmp_path / "limited",
        **{"detection_analytics.max_trend_periods": 2},
    )
    limited.add_detection(_detections(1), base)
    limited.add_detection(_detections(1), base + timedelta(hours=2))
    with pytest.raises(ValueError, match="配置上限"):
        limited.analyze_trends("hour")


def test_weekly_trends_return_parseable_anomaly_timestamps(tmp_path):
    analytics = _analytics(tmp_path)
    monday = datetime(2026, 1, 5, tzinfo=timezone.utc)
    analytics.add_detection(_detections(1), monday)
    analytics.add_detection(_detections(1), monday + timedelta(weeks=1))
    analytics.add_detection(_detections(10), monday + timedelta(weeks=2))

    trend = analytics.analyze_trends("week")

    assert trend.period_labels == ["2026-W02", "2026-W03", "2026-W04"]
    assert trend.anomaly_points == [monday + timedelta(weeks=2)]
    assert all(point.tzinfo == timezone.utc for point in trend.anomaly_points)


def test_modified_zscore_detects_outlier_with_nonzero_median_deviation(tmp_path):
    analytics = _analytics(tmp_path)
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for day, count in enumerate((1, 2, 1, 2, 20)):
        analytics.add_detection(_detections(count), base + timedelta(days=day))

    trend = analytics.analyze_trends("day")

    assert trend.anomaly_points == [base + timedelta(days=4)]
    with pytest.raises(ValueError, match="周期"):
        analytics.analyze_trends("month")


@pytest.mark.parametrize(
    "detections,error_pattern",
    [
        ("bad", "列表"),
        (["bad"], "对象"),
        ([{"class": "car", "confidence": True}], "置信度"),
        ([{"class": "car", "confidence": 1.1}], "置信度"),
        ([{"class": "car", "confidence": float("nan")}], "置信度"),
        ([{"class": "car", "confidence": "bad"}], "置信度"),
    ],
)
def test_add_detection_rejects_invalid_payloads(tmp_path, detections, error_pattern):
    analytics = _analytics(tmp_path)
    with pytest.raises(ValueError, match=error_pattern):
        analytics.add_detection(detections)
    assert analytics.detections == []


def test_reports_are_atomic_unique_and_include_aligned_period_labels(tmp_path):
    fixed_now = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
    analytics = _analytics(tmp_path, clock=lambda: fixed_now)
    analytics.add_detection(_detections(1), fixed_now)

    first = Path(analytics.generate_report())
    second = Path(analytics.generate_report())
    custom = Path(analytics.generate_report(str(tmp_path / "custom.json")))

    assert first.is_file() and second.is_file() and custom.is_file()
    assert first != second
    payload = json.loads(custom.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["statistics"]["total_detections"] == 1
    assert payload["trends"]["period_labels"] == ["2026-01-01 12:00Z"]
    assert analytics.get_statistics()["total_analyses"] == 6


def test_report_and_history_write_failures_do_not_corrupt_memory(tmp_path):
    blocked = tmp_path / "blocked"
    blocked.write_text("file", encoding="utf-8")
    analytics = _analytics(tmp_path, history_file=blocked / "history.json")

    analytics.add_detection(_detections(1))

    assert len(analytics.detections) == 1
    assert analytics.save_history() is False
    with pytest.raises(OSError, match="写入失败"):
        analytics.generate_report(str(blocked / "report.json"))


def test_atomic_replace_failure_removes_temporary_file(tmp_path, monkeypatch):
    target = tmp_path / "report.json"

    def fail_replace(_self, _target):
        raise OSError("replace failed")

    monkeypatch.setattr(Path, "replace", fail_replace)

    assert (
        write_json_atomic(
            target,
            {"value": 1},
            logging.getLogger("test.atomic"),
            "写入测试 JSON",
        )
        is False
    )
    assert list(tmp_path.glob(".*.tmp")) == []
    assert target.exists() is False


def test_atomic_json_write_retries_transient_sharing_conflict(
    tmp_path,
    monkeypatch,
):
    target = tmp_path / "report.json"
    real_replace = Path.replace
    attempts = 0

    def transient_replace(self, destination):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("simulated sharing conflict")
        return real_replace(self, destination)

    monkeypatch.setattr(Path, "replace", transient_replace)

    assert write_json_atomic(
        target,
        {"value": 1},
        logging.getLogger("test.atomic.retry"),
        "write test JSON",
        FilesystemRetrySettings(2, 0),
    )
    assert attempts == 2
    assert json.loads(target.read_text(encoding="utf-8")) == {"value": 1}
    assert list(tmp_path.glob(".*.tmp")) == []


def test_disabled_auto_save_and_external_bad_record_are_handled(tmp_path):
    history = tmp_path / "manual.json"
    analytics = _analytics(
        tmp_path,
        history_file=history,
        **{"detection_analytics.auto_save": False},
    )
    analytics.add_detection(_detections(1))
    analytics.detections.append({"timestamp": "bad", "detections": []})
    analytics.detections.append(["not-a-record"])

    assert history.exists() is False
    assert analytics.get_statistics()["total_records"] == 1
    assert analytics.save_history() is True
    assert history.is_file()
    assert len(analytics.detections) == 1


def test_concurrent_additions_are_bounded_persisted_and_counted(tmp_path):
    history = tmp_path / "concurrent.json"
    analytics = _analytics(
        tmp_path,
        history_file=history,
        **{"detection_analytics.max_history_records": 40},
    )
    barrier = threading.Barrier(5)

    def add_batch(worker_id: int) -> None:
        barrier.wait()
        for index in range(10):
            analytics.add_detection(
                _detections(1, class_name=f"class-{worker_id}"),
                source=f"{worker_id}-{index}",
            )

    workers = [threading.Thread(target=add_batch, args=(index,)) for index in range(4)]
    for worker in workers:
        worker.start()
    barrier.wait()
    for worker in workers:
        worker.join(timeout=5.0)

    assert all(not worker.is_alive() for worker in workers)
    assert analytics.get_statistics()["total_records"] == 40
    assert analytics.get_statistics()["total_detections"] == 40
    reloaded = _analytics(
        tmp_path,
        history_file=history,
        **{"detection_analytics.max_history_records": 40},
    )
    assert len(reloaded.detections) == 40


def test_factory_forwards_dependencies_and_uses_canonical_aliases(tmp_path):
    fixed_now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    analytics = create_detection_analytics(
        str(tmp_path / "factory.json"),
        config_manager=_Config(tmp_path),
        clock=lambda: fixed_now,
    )

    analytics.add_detection([{"name": "vehicle", "conf": 0.9}])

    assert analytics.detections[0]["timestamp"] == fixed_now.isoformat()
    assert analytics.detections[0]["detections"][0]["class"] == "vehicle"
