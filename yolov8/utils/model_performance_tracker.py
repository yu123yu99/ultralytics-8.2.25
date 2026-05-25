#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Persistent model performance tracking and lightweight trend analysis."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Optional

from yolov8.utils.common.env_config import get_config_manager
from yolov8.utils.common.path import get_path_helper


def _config_value(config: Any, key: str, default: Any = None) -> Any:
    getter = getattr(config, "get", None)
    if callable(getter):
        try:
            return getter(key, default=default)
        except TypeError:
            return getter(key, default)
    return default


@dataclass
class PerformanceMetrics:
    map50: float = 0.0
    map50_95: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    fps: float = 0.0
    latency: float = 0.0
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PerformanceMetrics":
        field_names = set(cls.__dataclass_fields__)
        payload = {key: data[key] for key in field_names if key in data}
        metadata = dict(payload.get("metadata") or {})
        for key, value in data.items():
            if key not in field_names:
                metadata[key] = value
        payload["metadata"] = metadata
        return cls(**payload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelPerformanceTracker:
    """Record metrics to JSON and expose trend, degradation, and report helpers."""

    def __init__(
        self,
        model_path: str,
        history_file: Optional[str] = None,
        alert_threshold: Optional[float] = None,
        logger: Optional[Any] = None,
        config: Optional[Any] = None,
    ) -> None:
        self.model_path = str(model_path)
        self.config = config or get_config_manager()
        self.logger = logger
        self.alert_threshold = float(
            alert_threshold
            if alert_threshold is not None
            else _config_value(self.config, "performance_tracking.alert_threshold")
        )
        self.history_file = str(history_file or self._default_history_file())
        self.performance_history: list[PerformanceMetrics] = self._load_history()
        self._prediction_enabled = False
        self._monitoring_enabled = False
        self._monitoring_interval = 0.0

    def _default_history_file(self) -> Path:
        configured_dir = _config_value(self.config, "performance_tracking.history_dir")
        if configured_dir:
            base_dir = get_path_helper().resolve_output_path(configured_dir, create=True)
        else:
            base_dir = get_path_helper().get_report_dir(create=True) / "performance"
            base_dir.mkdir(parents=True, exist_ok=True)
        return base_dir / f"{Path(self.model_path).stem}_history.json"

    def _load_history(self) -> list[PerformanceMetrics]:
        path = Path(self.history_file)
        if not path.exists():
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            records = payload.get("records", payload) if isinstance(payload, dict) else payload
            if not isinstance(records, list):
                return []
            return [PerformanceMetrics.from_dict(item) for item in records if isinstance(item, dict)]
        except Exception as exc:
            if self.logger:
                self.logger.warning(f"Performance history load failed: {exc} path={path}", exc_info=True)
            return []

    def _persist_history(self) -> None:
        path = Path(self.history_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_path": self.model_path,
            "updated_at": time.time(),
            "records": [record.to_dict() for record in self.performance_history],
        }
        temp_path = path.with_suffix(path.suffix + ".tmp")
        temp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        temp_path.replace(path)

    def record_metrics(self, **metrics: Any) -> PerformanceMetrics:
        payload: dict[str, Any] = {}
        metadata: dict[str, Any] = dict(metrics.pop("metadata", {}) or {})
        if "inference_time" in metrics and "latency" not in metrics:
            metrics["latency"] = metrics.pop("inference_time")
        for key, value in metrics.items():
            if key in PerformanceMetrics.__dataclass_fields__ and key != "metadata":
                payload[key] = float(value) if isinstance(value, (int, float, str)) else value
            else:
                metadata[key] = value
        payload["metadata"] = metadata
        record = PerformanceMetrics(**payload)
        self.performance_history.append(record)
        self._persist_history()
        return record

    def get_history(self) -> list[PerformanceMetrics]:
        return list(self.performance_history)

    def _filtered_records(self, days: Optional[int] = None) -> list[PerformanceMetrics]:
        if days is None or days <= 0:
            return self.get_history()
        cutoff = time.time() - days * 24 * 60 * 60
        return [record for record in self.performance_history if record.timestamp >= cutoff]

    def get_performance_trend(self, metric_name: str, days: int = 7) -> dict[str, Any]:
        records = self._filtered_records(days)
        values = [float(getattr(record, metric_name, 0.0) or 0.0) for record in records]
        if not values:
            return {"metric": metric_name, "trend": "flat", "average": 0.0, "count": 0}
        first = values[0]
        latest = values[-1]
        delta = latest - first
        tolerance = abs(first) * self.alert_threshold
        if abs(delta) <= tolerance:
            trend = "flat"
        elif metric_name in {"latency"}:
            trend = "improving" if delta < 0 else "degrading"
        else:
            trend = "improving" if delta > 0 else "degrading"
        return {
            "metric": metric_name,
            "trend": trend,
            "average": mean(values),
            "first": first,
            "latest": latest,
            "delta": delta,
            "count": len(values),
        }

    def is_degrading(self, metric_name: str = "map50") -> bool:
        trend = self.get_performance_trend(metric_name, days=0)
        return trend.get("trend") == "degrading"

    def enable_performance_prediction(self, enabled: bool = True) -> None:
        self._prediction_enabled = bool(enabled)

    def predict_performance(self, metric_name: str, days_ahead: int = 7) -> dict[str, Any]:
        values = [float(getattr(record, metric_name, 0.0) or 0.0) for record in self.performance_history]
        if not values:
            predicted = None
        elif len(values) == 1:
            predicted = values[-1]
        else:
            step = (values[-1] - values[0]) / max(len(values) - 1, 1)
            predicted = values[-1] + step * max(days_ahead, 0)
        return {
            "enabled": self._prediction_enabled,
            "metric": metric_name,
            "days_ahead": days_ahead,
            "predicted_value": predicted,
        }

    def generate_optimization_suggestions(self) -> list[str]:
        if not self.performance_history:
            return ["尚无性能记录，先完成一次验证或推理压测。"]
        latest = self.performance_history[-1]
        suggestions: list[str] = []
        if self.is_degrading("map50"):
            suggestions.append("mAP50 出现下降趋势，建议复核数据漂移、最近训练集变更和阈值配置。")
        if latest.fps < float(_config_value(self.config, "performance_tracking.min_fps")):
            suggestions.append("FPS 低于配置阈值，建议检查输入尺寸、推理后端和设备占用。")
        if latest.latency > float(_config_value(self.config, "performance_tracking.max_latency")):
            suggestions.append("推理延迟高于配置阈值，建议评估 TensorRT/ONNX 导出或批量大小配置。")
        if latest.precision < float(_config_value(self.config, "performance_tracking.min_precision")):
            suggestions.append("precision 低于配置阈值，建议检查置信度阈值和误检样本。")
        if latest.recall < float(_config_value(self.config, "performance_tracking.min_recall")):
            suggestions.append("recall 低于配置阈值，建议补充漏检类别样本或调整增强策略。")
        return suggestions or ["当前记录未触发配置阈值告警。"]

    def generate_report(self) -> dict[str, Any]:
        latest = self.performance_history[-1].to_dict() if self.performance_history else {}
        return {
            "model_path": self.model_path,
            "history_file": self.history_file,
            "total_records": len(self.performance_history),
            "latest_metrics": latest,
            "trends": {
                metric: self.get_performance_trend(metric, days=7)
                for metric in ("map50", "map50_95", "precision", "recall", "fps", "latency")
            },
            "suggestions": self.generate_optimization_suggestions(),
        }

    def export_report_json(self, path: str) -> str:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.generate_report(), indent=2, ensure_ascii=False), encoding="utf-8")
        return str(target)

    def export_report_html(self, path: str) -> str:
        report = self.generate_report()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        latest_rows = "".join(
            f"<tr><th>{key}</th><td>{value}</td></tr>" for key, value in report.get("latest_metrics", {}).items()
        )
        suggestions = "".join(f"<li>{item}</li>" for item in report.get("suggestions", []))
        html = (
            "<!doctype html><html><head><meta charset='utf-8'><title>Performance Report</title></head>"
            "<body><h1>Performance Report</h1>"
            f"<p>Model: {report['model_path']}</p>"
            f"<p>Total records: {report['total_records']}</p>"
            f"<table>{latest_rows}</table><h2>Suggestions</h2><ul>{suggestions}</ul></body></html>"
        )
        target.write_text(html, encoding="utf-8")
        return str(target)

    def start_realtime_monitoring(self, interval: float = 1.0) -> None:
        self._monitoring_enabled = True
        self._monitoring_interval = float(interval)

    def stop_realtime_monitoring(self) -> None:
        self._monitoring_enabled = False

    def get_realtime_dashboard_data(self) -> dict[str, Any]:
        return {
            "status": "running" if self._monitoring_enabled else "stopped",
            "interval": self._monitoring_interval,
            "records": len(self.performance_history),
            "latest": self.performance_history[-1].to_dict() if self.performance_history else {},
        }


def create_performance_tracker(
    model_path: str,
    history_file: Optional[str] = None,
    history_dir: Optional[str] = None,
    alert_threshold: Optional[float] = None,
    logger: Optional[Any] = None,
    config: Optional[Any] = None,
) -> ModelPerformanceTracker:
    resolved_history_file = history_file
    if resolved_history_file is None and history_dir is not None:
        resolved_history_file = str(Path(history_dir) / f"{Path(model_path).stem}_history.json")
    return ModelPerformanceTracker(
        model_path=model_path,
        history_file=resolved_history_file,
        alert_threshold=alert_threshold,
        logger=logger,
        config=config,
    )


__all__ = ["ModelPerformanceTracker", "PerformanceMetrics", "create_performance_tracker"]
