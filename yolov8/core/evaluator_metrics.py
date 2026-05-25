#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Metric payload helpers for ModelEvaluator."""

from __future__ import annotations

from typing import Any

from yolov8.utils.yolo_family_adapter import (
    build_validation_metric_cards,
    primary_metric_value_from_metrics,
)


def _build_speed_payload(metrics) -> dict[str, float]:
    speed = getattr(metrics, "speed", {}) if metrics is not None else {}
    return {
        "preprocess": float(speed.get("preprocess", 0.0)) if isinstance(speed, dict) else 0.0,
        "inference": float(speed.get("inference", 0.0)) if isinstance(speed, dict) else 0.0,
        "postprocess": float(speed.get("postprocess", 0.0)) if isinstance(speed, dict) else 0.0,
    }


def _build_metric_payload(extracted_metrics: dict[str, Any]) -> dict[str, Any]:
    metrics = dict(extracted_metrics)
    metrics["precision"] = float(metrics.get("Precision", metrics.get("precision", 0.0)))
    metrics["recall"] = float(metrics.get("Recall", metrics.get("recall", 0.0)))
    metrics["map50"] = float(metrics.get("mAP50", metrics.get("map50", 0.0)))
    metrics["map5095"] = float(metrics.get("mAP50-95", metrics.get("map5095", 0.0)))
    metrics["primary_metric_value"] = primary_metric_value_from_metrics(metrics)
    return metrics


def _iter_display_metrics(result: dict[str, Any]) -> list[tuple[str, float | None]]:
    cards = result.get("display_metrics", [])
    if isinstance(cards, list):
        return [(str(label), None if value is None else float(value)) for label, value in cards]
    return []


def _resolve_metric_rows(result: dict[str, Any]) -> list[tuple[str, float | None]]:
    rows = _iter_display_metrics(result)
    if rows:
        return rows
    metrics = dict(result.get("metrics", {}) or {})
    if "task_type" not in metrics and result.get("task_type"):
        metrics["task_type"] = result.get("task_type")
    return build_validation_metric_cards(metrics, metrics.get("task_type"))


__all__ = [
    "_build_speed_payload",
    "_build_metric_payload",
    "_iter_display_metrics",
    "_resolve_metric_rows",
]
