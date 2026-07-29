"""Thread-safe detection history statistics, trends, anomalies, and reports."""

from __future__ import annotations

import logging
import math
import statistics
import threading
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from yolov8.utils.common.path import get_path_helper
from yolov8.utils.common.filesystem_retry import load_filesystem_retry_settings
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.config import get_config_manager
from yolov8.utils.detection_analytics_config import DetectionAnalyticsSettings
from yolov8.utils.detection_analytics_store import (
    DetectionHistoryStore,
    write_json_atomic,
)
from yolov8.utils.detection_analytics_types import DetectionStats, DetectionTrend


_SUPPORTED_PERIODS = frozenset({"hour", "day", "week"})
_MODIFIED_ZSCORE_SCALE = 0.6744897501960817


def _as_utc(value: datetime | str) -> datetime:
    try:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"检测时间戳无效: {value}") from exc
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _period_start(timestamp: datetime, period: str) -> datetime:
    if period == "hour":
        return timestamp.replace(minute=0, second=0, microsecond=0)
    day_start = timestamp.replace(hour=0, minute=0, second=0, microsecond=0)
    if period == "week":
        return day_start - timedelta(days=day_start.weekday())
    return day_start


def _period_label(timestamp: datetime, period: str) -> str:
    if period == "hour":
        return timestamp.strftime("%Y-%m-%d %H:00Z")
    if period == "week":
        iso_year, iso_week, _ = timestamp.isocalendar()
        return f"{iso_year}-W{iso_week:02d}"
    return timestamp.strftime("%Y-%m-%d")


def _period_step(period: str) -> timedelta:
    if period == "hour":
        return timedelta(hours=1)
    if period == "week":
        return timedelta(weeks=1)
    return timedelta(days=1)


class DetectionAnalytics:
    """Analyze a bounded, persisted stream of normalized detection records."""

    def __init__(
        self,
        detection_history_file: str | None = None,
        logger: logging.Logger | None = None,
        *,
        config_manager: Any | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.logger = logger or get_logger(__name__)
        self._config = (
            config_manager if config_manager is not None else get_config_manager()
        )
        self.settings = DetectionAnalyticsSettings.from_config(self._config)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._lock = threading.RLock()
        self.history_file = self._resolve_path(
            detection_history_file or self.settings.history_file
        )
        self._store = DetectionHistoryStore(
            self.history_file,
            self.settings.max_history_records,
            self.logger,
            load_filesystem_retry_settings(self._config),
        )
        self.detections: list[dict[str, Any]] = []
        self._total_analyses = 0
        self._load_history()

    @staticmethod
    def _resolve_path(value: str | Path) -> Path:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = get_path_helper().base_dir / path
        return path.resolve()

    def _now(self) -> datetime:
        return _as_utc(self._clock())

    @staticmethod
    def _normalize_detection(detection: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(detection, Mapping):
            raise ValueError("每条检测结果必须为对象")
        normalized = {str(key): value for key, value in detection.items()}
        class_value = normalized.get(
            "class",
            normalized.get("class_name", normalized.get("name", "unknown")),
        )
        class_name = str(class_value).strip() or "unknown"
        confidence_value = normalized.get("confidence", normalized.get("conf", 0.0))
        if isinstance(confidence_value, bool):
            raise ValueError("检测置信度必须为 0 到 1 之间的有限数值")
        try:
            confidence = float(confidence_value)
        except (TypeError, ValueError) as exc:
            raise ValueError("检测置信度必须为 0 到 1 之间的有限数值") from exc
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("检测置信度必须为 0 到 1 之间的有限数值")
        normalized["class"] = class_name
        normalized["confidence"] = confidence
        return normalized

    def _normalize_record(self, record: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(record, Mapping):
            raise ValueError("每条检测记录必须为对象")
        timestamp = _as_utc(record.get("timestamp", ""))
        raw_detections = record.get("detections", [])
        if not isinstance(raw_detections, list):
            raise ValueError("检测记录中的 detections 必须为列表")
        detections = [self._normalize_detection(item) for item in raw_detections]
        source = record.get("source")
        model_path = record.get("model_path")
        return {
            "timestamp": timestamp.isoformat(),
            "source": None if source is None else str(source),
            "model_path": None if model_path is None else str(model_path),
            "detections": detections,
            "count": len(detections),
        }

    def _load_history(self) -> None:
        loaded = self._store.load()
        normalized: list[dict[str, Any]] = []
        rejected = 0
        for record in loaded:
            try:
                normalized.append(self._normalize_record(record))
            except (TypeError, ValueError):
                rejected += 1
        with self._lock:
            self.detections = normalized[-self.settings.max_history_records :]
        if normalized:
            self.logger.info("已加载 %d 条检测记录", len(normalized))
        if rejected:
            self.logger.warning("检测历史忽略了 %d 条无效记录", rejected)

    def add_detection(
        self,
        detections: list[dict[str, Any]],
        timestamp: datetime | None = None,
        source: str | None = None,
        model_path: str | None = None,
    ) -> None:
        if not isinstance(detections, list):
            raise ValueError("detections 必须为列表")
        normalized_detections = [
            self._normalize_detection(detection) for detection in detections
        ]
        record = {
            "timestamp": _as_utc(timestamp or self._now()).isoformat(),
            "source": None if source is None else str(source),
            "model_path": None if model_path is None else str(model_path),
            "detections": normalized_detections,
            "count": len(normalized_detections),
        }
        with self._lock:
            self.detections.append(record)
            if len(self.detections) > self.settings.max_history_records:
                del self.detections[: -self.settings.max_history_records]
            if self.settings.auto_save:
                self._store.save(self.detections)

    def _save_history(self) -> bool:
        """Compatibility hook for explicitly flushing the bounded history."""
        with self._lock:
            normalized: list[dict[str, Any]] = []
            for record in self.detections:
                try:
                    normalized.append(self._normalize_record(record))
                except (TypeError, ValueError):
                    continue
            self.detections = normalized[-self.settings.max_history_records :]
            return self._store.save(self.detections)

    def save_history(self) -> bool:
        return self._save_history()

    def _filtered_records(
        self,
        start_time: datetime | None,
        end_time: datetime | None,
    ) -> list[tuple[datetime, dict[str, Any]]]:
        start = _as_utc(start_time) if start_time is not None else None
        end = _as_utc(end_time) if end_time is not None else None
        if start is not None and end is not None and start > end:
            raise ValueError("检测分析开始时间不能晚于结束时间")
        with self._lock:
            snapshot = list(self.detections)
        filtered: list[tuple[datetime, dict[str, Any]]] = []
        for record in snapshot:
            try:
                normalized = self._normalize_record(record)
                timestamp = _as_utc(normalized["timestamp"])
            except (TypeError, ValueError):
                continue
            if start is not None and timestamp < start:
                continue
            if end is not None and timestamp > end:
                continue
            filtered.append((timestamp, normalized))
        return filtered

    def _mark_analysis(self) -> None:
        with self._lock:
            self._total_analyses += 1

    def _ordered_periods(
        self,
        groups: Mapping[datetime, list[dict[str, Any]]],
        period: str,
    ) -> list[datetime]:
        if not groups:
            return []
        first = min(groups)
        last = max(groups)
        step = _period_step(period)
        period_count = int((last - first) / step) + 1
        if period_count > self.settings.max_trend_periods:
            raise ValueError(
                f"检测趋势跨度包含 {period_count} 个周期，超过配置上限 "
                f"{self.settings.max_trend_periods}"
            )
        return [first + index * step for index in range(period_count)]

    def analyze_statistics(
        self,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> DetectionStats:
        records = self._filtered_records(start_time, end_time)
        self._mark_analysis()
        class_counts: Counter[str] = Counter()
        confidences: list[float] = []
        timestamps: list[datetime] = []
        for timestamp, record in records:
            timestamps.append(timestamp)
            for detection in record["detections"]:
                class_counts[detection["class"]] += 1
                confidences.append(float(detection["confidence"]))
        total_detections = sum(class_counts.values())
        if timestamps:
            time_range = (min(timestamps), max(timestamps))
            span_seconds = (time_range[1] - time_range[0]).total_seconds()
            detection_rate = total_detections / max(span_seconds, 1.0)
        else:
            now = self._now()
            time_range = (now, now)
            detection_rate = 0.0
        medium = self.settings.confidence_medium_threshold
        high = self.settings.confidence_high_threshold
        confidence_distribution = {
            "high": sum(confidence >= high for confidence in confidences),
            "medium": sum(medium <= confidence < high for confidence in confidences),
            "low": sum(confidence < medium for confidence in confidences),
        }
        return DetectionStats(
            total_detections=total_detections,
            unique_classes=sorted(class_counts),
            class_counts=dict(sorted(class_counts.items())),
            confidence_distribution=confidence_distribution,
            time_range=time_range,
            average_confidence=(
                sum(confidences) / len(confidences) if confidences else 0.0
            ),
            detection_rate=detection_rate,
        )

    def analyze_trends(
        self,
        period: str = "hour",
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> DetectionTrend:
        normalized_period = str(period).strip().lower()
        if normalized_period not in _SUPPORTED_PERIODS:
            raise ValueError(f"不支持的检测趋势周期: {period}")
        records = self._filtered_records(start_time, end_time)
        self._mark_analysis()
        groups: dict[datetime, list[dict[str, Any]]] = defaultdict(list)
        all_classes: set[str] = set()
        for timestamp, record in records:
            groups[_period_start(timestamp, normalized_period)].append(record)
            all_classes.update(
                detection["class"] for detection in record["detections"]
            )
        ordered_periods = self._ordered_periods(groups, normalized_period)
        class_trends = {class_name: [] for class_name in sorted(all_classes)}
        confidence_trend: list[float] = []
        total_detections = 0
        for period_start in ordered_periods:
            detections = [
                detection
                for record in groups[period_start]
                for detection in record["detections"]
            ]
            counts = Counter(detection["class"] for detection in detections)
            for class_name, trend in class_trends.items():
                trend.append(counts.get(class_name, 0))
            confidences = [float(item["confidence"]) for item in detections]
            confidence_trend.append(
                sum(confidences) / len(confidences) if confidences else 0.0
            )
            total_detections += len(detections)
        complete_groups = {
            period_start: groups.get(period_start, [])
            for period_start in ordered_periods
        }
        return DetectionTrend(
            time_period=normalized_period,
            total_detections=total_detections,
            class_trends=class_trends,
            confidence_trend=confidence_trend,
            anomaly_points=self._detect_anomalies(complete_groups),
            period_labels=[
                _period_label(period_start, normalized_period)
                for period_start in ordered_periods
            ],
        )

    def _detect_anomalies(
        self,
        period_groups: Mapping[datetime, list[dict[str, Any]]],
    ) -> list[datetime]:
        if len(period_groups) < self.settings.min_anomaly_periods:
            return []
        counts = {
            period: sum(len(record["detections"]) for record in records)
            for period, records in period_groups.items()
        }
        median_count = float(statistics.median(counts.values()))
        deviations = [abs(count - median_count) for count in counts.values()]
        median_deviation = float(statistics.median(deviations))
        if median_deviation <= 0:
            return sorted(
                period for period, count in counts.items() if count != median_count
            )
        threshold = self.settings.anomaly_modified_zscore_threshold
        return sorted(
            period
            for period, count in counts.items()
            if _MODIFIED_ZSCORE_SCALE * abs(count - median_count) / median_deviation
            > threshold
        )

    def _report_path(self, output_path: str | None) -> Path:
        if output_path is not None:
            return self._resolve_path(output_path)
        report_dir = self._resolve_path(self.settings.report_directory)
        timestamp = self._now().strftime("%Y%m%d_%H%M%S_%f")
        return report_dir / f"detection_analytics_{timestamp}_{uuid.uuid4().hex[:8]}.json"

    def generate_report(self, output_path: str | None = None) -> str:
        stats = self.analyze_statistics()
        trend = self.analyze_trends()
        report_path = self._report_path(output_path)
        payload = {
            "schema_version": 1,
            "generated_at": self._now().isoformat(),
            "statistics": {
                "total_detections": stats.total_detections,
                "unique_classes": stats.unique_classes,
                "class_counts": stats.class_counts,
                "confidence_distribution": stats.confidence_distribution,
                "average_confidence": stats.average_confidence,
                "detection_rate": stats.detection_rate,
                "time_range": [item.isoformat() for item in stats.time_range],
            },
            "trends": {
                "time_period": trend.time_period,
                "period_labels": trend.period_labels,
                "total_detections": trend.total_detections,
                "class_trends": trend.class_trends,
                "confidence_trend": trend.confidence_trend,
                "anomaly_points": [item.isoformat() for item in trend.anomaly_points],
            },
        }
        if not write_json_atomic(report_path, payload, self.logger, "生成检测分析报告"):
            raise OSError(f"检测分析报告写入失败: {report_path}")
        self.logger.info("检测分析报告已生成: %s", report_path)
        return str(report_path)

    def get_statistics(self) -> dict[str, Any]:
        records = self._filtered_records(None, None)
        total_detections = sum(
            len(record["detections"]) for _timestamp, record in records
        )
        with self._lock:
            total_analyses = self._total_analyses
        return {
            "total_records": len(records),
            "total_detections": total_detections,
            "total_analyses": total_analyses,
            "history_file": str(self.history_file),
        }


def create_detection_analytics(
    detection_history_file: str | None = None,
    logger: logging.Logger | None = None,
    **kwargs: Any,
) -> DetectionAnalytics:
    return DetectionAnalytics(detection_history_file, logger, **kwargs)


__all__ = [
    "DetectionAnalytics",
    "DetectionStats",
    "DetectionTrend",
    "create_detection_analytics",
]
