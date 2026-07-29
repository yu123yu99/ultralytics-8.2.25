"""Validated detection analytics, anomaly detection, and report generation."""

from __future__ import annotations

import logging
import math
import threading
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from numbers import Real
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

from yolov8.utils.ai.intelligent_detection_config import (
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
    write_report,
)


_CONFIDENCE_BAND_NAMES = ("low", "medium", "high", "very_high", "excellent")
_STATISTIC_NAMES = (
    "total_analyses",
    "successful_analyses",
    "failed_analyses",
    "total_reports",
    "successful_reports",
    "failed_reports",
)


class IntelligentDetectionAnalyzer:
    """Analyze normalized detection records without mutating caller data."""

    def __init__(
        self,
        logger: logging.Logger | None = None,
        config: Any = None,
        *,
        settings: IntelligentDetectionSettings | None = None,
    ) -> None:
        self.logger = logging.getLogger(__name__) if logger is None else logger
        self.settings = settings or IntelligentDetectionSettings.from_config(config)
        self._statistics_lock = threading.RLock()
        self._statistics = dict.fromkeys(_STATISTIC_NAMES, 0)

    def analyze_detection_results(
        self,
        results: Sequence[Mapping[str, Any]],
        time_window: float | None = None,
    ) -> dict[str, Any]:
        """Validate and analyze a sequence of detection result mappings."""
        self._increment_statistic("total_analyses")
        try:
            records = normalize_detection_results(results)
            if not records:
                analysis: dict[str, Any] = {"error": "无检测结果"}
            else:
                analysis = {
                    "summary": self._generate_summary(records),
                    "class_analysis": self._analyze_classes(records),
                    "confidence_analysis": self._analyze_confidence(records),
                    "spatial_analysis": self._analyze_spatial_distribution(records),
                    "temporal_analysis": self._analyze_temporal_patterns(
                        records, time_window
                    ),
                    "anomaly_detection": self._detect_anomalies(records),
                    "recommendations": [],
                }
                analysis["recommendations"] = self._generate_recommendations(
                    analysis
                )
        except Exception:
            self._increment_statistic("failed_analyses")
            raise

        self._increment_statistic("successful_analyses")
        return analysis

    def _generate_summary(
        self, records: Sequence[DetectionRecord]
    ) -> dict[str, Any]:
        class_labels = {
            record.class_label
            for record in records
            if record.class_label is not None
        }
        confidences = [
            record.confidence
            for record in records
            if record.confidence is not None
        ]
        confidence_stats = describe(confidences)
        return {
            "total_detections": len(records),
            "unique_classes": len(class_labels),
            "class_list": sorted(
                class_labels, key=lambda value: (type(value).__name__, str(value))
            ),
            "avg_confidence": confidence_stats["mean"],
            "min_confidence": confidence_stats["min"],
            "max_confidence": confidence_stats["max"],
        }

    def _analyze_classes(
        self, records: Sequence[DetectionRecord]
    ) -> dict[str, Any]:
        class_counts: Counter[str | int | float] = Counter()
        class_confidences: defaultdict[str | int | float, list[float]] = defaultdict(
            list
        )
        for record in records:
            if record.class_label is None:
                continue
            class_counts[record.class_label] += 1
            if record.confidence is not None:
                class_confidences[record.class_label].append(record.confidence)

        labeled_count = sum(class_counts.values())
        class_statistics: dict[str | int | float, dict[str, float | int]] = {}
        for class_label in sorted(
            class_counts, key=lambda value: (type(value).__name__, str(value))
        ):
            confidences = class_confidences[class_label]
            confidence_stats = describe(confidences)
            class_statistics[class_label] = {
                "count": class_counts[class_label],
                "percentage": (
                    class_counts[class_label] / labeled_count * 100.0
                    if labeled_count
                    else 0.0
                ),
                "avg_confidence": confidence_stats["mean"],
                "min_confidence": confidence_stats["min"],
                "max_confidence": confidence_stats["max"],
            }
        return {
            "labeled_detections": labeled_count,
            "distribution": dict(class_counts),
            "statistics": class_statistics,
            "imbalance_ratio": self._calculate_imbalance_ratio(class_counts),
        }

    def _analyze_confidence(
        self, records: Sequence[DetectionRecord]
    ) -> dict[str, Any]:
        confidences = [
            record.confidence
            for record in records
            if record.confidence is not None
        ]
        if not confidences:
            return {}

        settings = self.settings
        counts = histogram(confidences, settings.confidence_bins)
        distribution = {
            (
                f"{name} "
                f"({settings.confidence_bins[index]:g}-"
                f"{settings.confidence_bins[index + 1]:.1f})"
                if index == len(_CONFIDENCE_BAND_NAMES) - 1
                else (
                    f"{name} "
                    f"({settings.confidence_bins[index]:g}-"
                    f"{settings.confidence_bins[index + 1]:g})"
                )
            ): counts[index]
            for index, name in enumerate(_CONFIDENCE_BAND_NAMES)
        }
        confidence_stats = describe(confidences)
        return {
            **confidence_stats,
            "count": len(confidences),
            "distribution": distribution,
            "low_confidence_count": sum(
                confidence < settings.low_confidence_threshold
                for confidence in confidences
            ),
        }

    def _analyze_spatial_distribution(
        self, records: Sequence[DetectionRecord]
    ) -> dict[str, Any]:
        centers = [
            record.bbox_center
            for record in records
            if record.bbox_center is not None
        ]
        areas = [
            record.bbox_area for record in records if record.bbox_area is not None
        ]
        if not centers or not areas:
            return {}

        center_x = [center[0] for center in centers]
        center_y = [center[1] for center in centers]
        std_x = float(pstdev(center_x))
        std_y = float(pstdev(center_y))
        spatial_scale = max(
            max(center_x) - min(center_x),
            max(center_y) - min(center_y),
            math.ulp(1.0),
        )
        clustered = (
            len(centers) >= self.settings.cluster_min_detections
            and max(std_x, std_y) / spatial_scale
            <= self.settings.cluster_relative_std_threshold
        )
        return {
            "analyzed_bboxes": len(centers),
            "center_distribution": {
                "mean_x": float(fmean(center_x)),
                "mean_y": float(fmean(center_y)),
                "std_x": std_x,
                "std_y": std_y,
            },
            "size_distribution": describe(areas),
            "density_analysis": {"clustered": clustered},
        }

    def _analyze_temporal_patterns(
        self,
        records: Sequence[DetectionRecord],
        time_window: float | None,
    ) -> dict[str, Any]:
        window = self._normalize_time_window(time_window)
        timestamps = sorted(
            record.timestamp
            for record in records
            if record.timestamp is not None
        )
        if not timestamps:
            return {}

        latest = timestamps[-1]
        if window is not None:
            cutoff = latest - window
            timestamps = [timestamp for timestamp in timestamps if timestamp >= cutoff]
        earliest = timestamps[0]
        time_span = latest - earliest
        denominator = window if window is not None else max(time_span, 1.0)
        bucket_counts = self._temporal_bucket_counts(timestamps)

        trend = "stable"
        if time_span > 0 and len(bucket_counts) > 1:
            split = max(1, len(bucket_counts) // 2)
            earlier_count = sum(bucket_counts[:split])
            later_count = sum(bucket_counts[split:])
            change_ratio = (later_count - earlier_count) / max(
                earlier_count, later_count, 1
            )
            if change_ratio > self.settings.temporal_trend_ratio_threshold:
                trend = "increasing"
            elif change_ratio < -self.settings.temporal_trend_ratio_threshold:
                trend = "decreasing"

        bucket_mean = fmean(bucket_counts)
        bucket_variance = fmean(
            (count - bucket_mean) ** 2 for count in bucket_counts
        )
        return {
            "analyzed_detections": len(timestamps),
            "detection_rate": len(timestamps) / denominator,
            "time_span": time_span,
            "window_seconds": window,
            "distribution": {
                "peaks": max(bucket_counts),
                "valleys": min(bucket_counts),
                "variance": float(bucket_variance),
                "bins": bucket_counts,
            },
            "trend": trend,
        }

    def _normalize_time_window(self, time_window: float | None) -> float | None:
        if time_window is None:
            return None
        if isinstance(time_window, bool) or not isinstance(time_window, Real):
            raise TypeError("time_window must be a positive finite number")
        window = float(time_window)
        if not math.isfinite(window) or window <= 0:
            raise ValueError("time_window must be a positive finite number")
        return window

    def _temporal_bucket_counts(self, timestamps: Sequence[float]) -> list[int]:
        counts = [0] * self.settings.temporal_bin_count
        time_span = timestamps[-1] - timestamps[0]
        if time_span == 0:
            counts[0] = len(timestamps)
            return counts
        for timestamp in timestamps:
            relative_position = (timestamp - timestamps[0]) / time_span
            bucket_index = min(
                int(relative_position * self.settings.temporal_bin_count),
                self.settings.temporal_bin_count - 1,
            )
            counts[bucket_index] += 1
        return counts

    def _detect_anomalies(
        self, records: Sequence[DetectionRecord]
    ) -> dict[str, Any]:
        anomalies: dict[str, Any] = {
            "low_confidence_detections": [],
            "unusual_classes": [],
            "outlier_bboxes": [],
        }
        confidences = [
            record.confidence
            for record in records
            if record.confidence is not None
        ]
        if confidences:
            mean_confidence = fmean(confidences)
            confidence_std = pstdev(confidences)
            if confidence_std > 0:
                confidence_cutoff = (
                    mean_confidence
                    - self.settings.confidence_anomaly_zscore * confidence_std
                )
                anomalies["low_confidence_detections"] = [
                    {
                        "index": record.source_index,
                        "confidence": record.confidence,
                        "class": (
                            record.class_label
                            if record.class_label is not None
                            else "Unknown"
                        ),
                    }
                    for record in records
                    if record.confidence is not None
                    and record.confidence < confidence_cutoff
                ]

        labeled_records = [
            record for record in records if record.class_label is not None
        ]
        class_counts = Counter(record.class_label for record in labeled_records)
        if len(labeled_records) >= self.settings.burst_min_detections:
            anomalies["unusual_classes"] = [
                {
                    "class": class_label,
                    "count": count,
                    "percentage": count / len(labeled_records) * 100.0,
                }
                for class_label, count in sorted(
                    class_counts.items(),
                    key=lambda item: (item[1], type(item[0]).__name__, str(item[0])),
                )
                if count / len(labeled_records) * 100.0
                <= self.settings.unusual_class_percentage_threshold
            ]

        records_with_bbox = [
            record for record in records if record.bbox_area is not None
        ]
        areas = [record.bbox_area for record in records_with_bbox]
        if areas:
            mean_area = fmean(areas)
            area_std = pstdev(areas)
            if area_std > 0:
                distance = self.settings.bbox_anomaly_zscore * area_std
                lower_bound = mean_area - distance
                upper_bound = mean_area + distance
                anomalies["outlier_bboxes"] = [
                    {
                        "index": record.source_index,
                        "area": record.bbox_area,
                        "class": (
                            record.class_label
                            if record.class_label is not None
                            else "Unknown"
                        ),
                    }
                    for record in records_with_bbox
                    if record.bbox_area is not None
                    and (
                        record.bbox_area < lower_bound
                        or record.bbox_area > upper_bound
                    )
                ]

        if len(records) >= self.settings.burst_min_detections:
            class_analysis = self._analyze_classes(records)
            for class_label, statistic in class_analysis["statistics"].items():
                if (
                    statistic["percentage"]
                    > self.settings.burst_class_percentage_threshold
                    and statistic["avg_confidence"]
                    < self.settings.burst_confidence_threshold
                ):
                    anomalies["burst_warning"] = (
                        "Detected potential false alarm storm for class: "
                        f"{class_label}"
                    )
                    break
        return anomalies

    @staticmethod
    def _calculate_imbalance_ratio(
        class_counts: Counter[str | int | float],
    ) -> float:
        if len(class_counts) < 2:
            return 0.0
        counts = list(class_counts.values())
        maximum = max(counts)
        return (maximum - min(counts)) / maximum if maximum else 0.0

    def _generate_recommendations(self, analysis: Mapping[str, Any]) -> list[str]:
        recommendations: list[str] = []
        imbalance = analysis.get("class_analysis", {}).get("imbalance_ratio", 0.0)
        if imbalance > self.settings.class_imbalance_threshold:
            recommendations.append(
                f"检测到类别不平衡（比例: {imbalance:.2%}），"
                "建议使用数据增强或重新采样"
            )

        confidence_analysis = analysis.get("confidence_analysis", {})
        low_confidence_count = confidence_analysis.get("low_confidence_count", 0)
        confidence_count = confidence_analysis.get("count", 0)
        if (
            confidence_count > 0
            and low_confidence_count / confidence_count
            > self.settings.low_confidence_ratio_threshold
        ):
            recommendations.append(
                f"发现 {low_confidence_count} 个低置信度检测"
                f"（{low_confidence_count / confidence_count:.1%}），"
                "建议调整置信度阈值或改进模型"
            )

        anomalies = analysis.get("anomaly_detection", {})
        if anomalies.get("low_confidence_detections"):
            recommendations.append(
                "发现 "
                f"{len(anomalies['low_confidence_detections'])} "
                "个异常低置信度检测，建议检查模型性能"
            )
        if anomalies.get("outlier_bboxes"):
            recommendations.append(
                f"发现 {len(anomalies['outlier_bboxes'])} "
                "个异常边界框，建议检查标注质量"
            )
        if anomalies.get("unusual_classes"):
            recommendations.append(
                f"发现 {len(anomalies['unusual_classes'])} "
                "个低频类别，建议核对类别映射和样本覆盖"
            )
        if anomalies.get("burst_warning"):
            recommendations.append("检测到疑似误检突发流量，建议检查输入源和阈值")

        spatial = analysis.get("spatial_analysis", {})
        if spatial.get("density_analysis", {}).get("clustered"):
            recommendations.append("检测到目标聚集分布，建议检查场景覆盖和检测策略")
        if not recommendations:
            recommendations.append("检测结果正常，未发现明显问题")
        return recommendations

    def generate_report(
        self,
        analysis: Mapping[str, Any],
        output_path: str | Path,
        format: str = "text",
    ) -> bool:
        """Render and atomically publish a text, JSON, or HTML report."""
        if not isinstance(analysis, Mapping):
            raise TypeError("analysis must be a mapping")
        if not isinstance(format, str):
            raise TypeError("format must be a string")
        normalized_format = format.strip().lower()
        if normalized_format not in {"text", "json", "html"}:
            raise ValueError("format must be one of: text, json, html")
        if not isinstance(output_path, (str, Path)) or not str(output_path).strip():
            raise ValueError("output_path must not be empty")

        self._increment_statistic("total_reports")
        try:
            if normalized_format == "json":
                content = render_json_report(analysis)
            elif normalized_format == "html":
                content = self._generate_html_report(analysis)
            else:
                content = self._generate_text_report(analysis)
            if not write_report(Path(output_path), content):
                raise OSError(f"Could not publish report: {output_path}")
        except Exception as exc:
            self._increment_statistic("failed_reports")
            self.logger.error("生成报告失败: %s", exc)
            return False

        self._increment_statistic("successful_reports")
        self.logger.info("分析报告已生成: %s", output_path)
        return True

    @staticmethod
    def _generate_text_report(analysis: Mapping[str, Any]) -> str:
        return render_text_report(analysis)

    @staticmethod
    def _generate_html_report(analysis: Mapping[str, Any]) -> str:
        return render_html_report(analysis)

    def _increment_statistic(self, name: str) -> None:
        with self._statistics_lock:
            self._statistics[name] += 1

    def get_statistics(self) -> dict[str, int | float]:
        with self._statistics_lock:
            statistics = dict(self._statistics)
        statistics["analysis_success_rate"] = (
            statistics["successful_analyses"] / statistics["total_analyses"]
            if statistics["total_analyses"]
            else 0.0
        )
        statistics["report_success_rate"] = (
            statistics["successful_reports"] / statistics["total_reports"]
            if statistics["total_reports"]
            else 0.0
        )
        return statistics

    def reset_statistics(self) -> None:
        with self._statistics_lock:
            self._statistics = dict.fromkeys(_STATISTIC_NAMES, 0)


def create_intelligent_detection_analyzer(
    logger: logging.Logger | None = None,
    config: Any = None,
    *,
    settings: IntelligentDetectionSettings | None = None,
) -> IntelligentDetectionAnalyzer:
    """Create a configured intelligent detection analyzer."""
    return IntelligentDetectionAnalyzer(logger, config, settings=settings)


__all__ = ["IntelligentDetectionAnalyzer", "create_intelligent_detection_analyzer"]
