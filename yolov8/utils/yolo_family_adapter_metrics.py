#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validation metric helpers for YOLO family adaptation."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from yolov8.utils.yolo_family_adapter_common import _metric_float, _normalize_task, task_type_to_label

def _branch_for_task(metrics_obj: Any, task_type: str) -> Any:
    normalized = _normalize_task(task_type)
    if normalized == "segment":
        return getattr(metrics_obj, "seg", None) or getattr(metrics_obj, "box", None)
    if normalized == "pose":
        return getattr(metrics_obj, "pose", None) or getattr(metrics_obj, "box", None)
    if normalized == "obb":
        return getattr(metrics_obj, "obb", None) or getattr(metrics_obj, "box", None)
    if normalized == "detect":
        return getattr(metrics_obj, "box", None)
    return metrics_obj


def default_validation_metric_cards(task_type: str | None) -> list[tuple[str, float | None]]:
    normalized = _normalize_task(task_type)
    if normalized == "segment":
        return [("Seg mAP50", None), ("Seg mAP50-95", None), ("Box mAP50", None), ("Seg Recall", None)]
    if normalized == "pose":
        return [("Pose mAP50", None), ("Pose mAP50-95", None), ("Box mAP50", None), ("Pose Recall", None)]
    if normalized == "obb":
        return [("OBB mAP50", None), ("OBB mAP50-95", None), ("Precision", None), ("Recall", None)]
    if normalized == "classify":
        return [("Top1", None), ("Top5", None), ("备用指标1", None), ("备用指标2", None)]
    return [("mAP50", None), ("mAP50-95", None), ("Precision", None), ("Recall", None)]


def build_validation_metric_cards(metrics: dict[str, Any], task_type: str | None) -> list[tuple[str, float | None]]:
    normalized = _normalize_task(task_type)
    if normalized == "segment":
        return [
            ("Seg mAP50", _metric_float(metrics.get("mAP50", 0.0))),
            ("Seg mAP50-95", _metric_float(metrics.get("mAP50-95", 0.0))),
            ("Box mAP50", _metric_float(metrics.get("Box/mAP50", 0.0))),
            ("Seg Recall", _metric_float(metrics.get("Recall", 0.0))),
        ]
    if normalized == "pose":
        return [
            ("Pose mAP50", _metric_float(metrics.get("mAP50", 0.0))),
            ("Pose mAP50-95", _metric_float(metrics.get("mAP50-95", 0.0))),
            ("Box mAP50", _metric_float(metrics.get("Box/mAP50", 0.0))),
            ("Pose Recall", _metric_float(metrics.get("Recall", 0.0))),
        ]
    if normalized == "obb":
        return [
            ("OBB mAP50", _metric_float(metrics.get("mAP50", 0.0))),
            ("OBB mAP50-95", _metric_float(metrics.get("mAP50-95", 0.0))),
            ("Precision", _metric_float(metrics.get("Precision", 0.0))),
            ("Recall", _metric_float(metrics.get("Recall", 0.0))),
        ]
    if normalized == "classify":
        return [
            ("Top1", _metric_float(metrics.get("Top1", 0.0))),
            ("Top5", _metric_float(metrics.get("Top5", 0.0))),
            ("备用指标1", None),
            ("备用指标2", None),
        ]
    return [
        ("mAP50", _metric_float(metrics.get("mAP50", 0.0))),
        ("mAP50-95", _metric_float(metrics.get("mAP50-95", 0.0))),
        ("Precision", _metric_float(metrics.get("Precision", 0.0))),
        ("Recall", _metric_float(metrics.get("Recall", 0.0))),
    ]


def primary_metric_value_from_metrics(metrics: dict[str, Any]) -> float:
    label = str(metrics.get("primary_metric_label", "mAP50") or "mAP50")
    if label in metrics:
        return _metric_float(metrics.get(label))
    alias_map = {
        "mAP50": metrics.get("mAP50", metrics.get("map50", 0.0)),
        "mAP50-95": metrics.get("mAP50-95", metrics.get("map5095", 0.0)),
        "Precision": metrics.get("Precision", metrics.get("precision", 0.0)),
        "Recall": metrics.get("Recall", metrics.get("recall", 0.0)),
        "Top1": metrics.get("Top1", 0.0),
        "Top5": metrics.get("Top5", 0.0),
        "Box/mAP50": metrics.get("Box/mAP50", 0.0),
        "Box/mAP50-95": metrics.get("Box/mAP50-95", 0.0),
    }
    return _metric_float(alias_map.get(label, alias_map["mAP50"]))


def extract_validation_metrics(
    metrics_obj: Any,
    *,
    task_type: str,
    family: str = "",
    version: str = "",
) -> dict[str, Any]:
    normalized = _normalize_task(task_type)
    branch = _branch_for_task(metrics_obj, normalized)
    result: dict[str, Any] = {
        "task_type": normalized,
        "task_label": task_type_to_label(normalized),
        "family": family,
        "version": version,
    }

    if normalized == "classify":
        top1 = _metric_float(getattr(metrics_obj, "top1", 0.0))
        top5 = _metric_float(getattr(metrics_obj, "top5", top1))
        result.update(
            {
                "Top1": round(top1, 4),
                "Top5": round(top5, 4),
                "mAP50": round(top1, 4),
                "mAP50-95": round(top5, 4),
                "Precision": round(top1, 4),
                "Recall": round(top5, 4),
                "primary_metric_label": "Top1",
            }
        )
    else:
        primary50 = _metric_float(getattr(branch, "map50", 0.0))
        primary95 = _metric_float(getattr(branch, "map", 0.0))
        precision = _metric_float(getattr(branch, "mp", 0.0))
        recall = _metric_float(getattr(branch, "mr", 0.0))
        result.update(
            {
                "mAP50": round(primary50, 4),
                "mAP50-95": round(primary95, 4),
                "Precision": round(precision, 4),
                "Recall": round(recall, 4),
                "primary_metric_label": "mAP50",
            }
        )
        if normalized in {"segment", "pose"}:
            box_branch = getattr(metrics_obj, "box", None)
            result["Box/mAP50"] = round(_metric_float(getattr(box_branch, "map50", 0.0)), 4)
            result["Box/mAP50-95"] = round(_metric_float(getattr(box_branch, "map", 0.0)), 4)

    result["primary_metric_value"] = round(primary_metric_value_from_metrics(result), 4)
    result["display_metrics"] = build_validation_metric_cards(result, normalized)
    return result


def format_validation_summary(metrics: dict[str, Any]) -> str:
    task_type = _normalize_task(metrics.get("task_type"))
    if task_type == "classify":
        return (
            f"Top1={_metric_float(metrics.get('Top1', 0.0)):.4f} / "
            f"Top5={_metric_float(metrics.get('Top5', 0.0)):.4f}"
        )
    primary_label = str(metrics.get("primary_metric_label", "mAP50") or "mAP50")
    primary_value = primary_metric_value_from_metrics(metrics)
    return (
        f"{primary_label}={primary_value:.4f} / "
        f"Precision={_metric_float(metrics.get('Precision', 0.0)):.4f} / "
        f"Recall={_metric_float(metrics.get('Recall', 0.0)):.4f}"
    )


def profile_from_metrics(metrics: dict[str, Any]) -> SimpleNamespace:
    task_type = _normalize_task(metrics.get("task_type"))
    family = str(metrics.get("family", "") or "")
    version = str(metrics.get("version", "") or "")
    primary_metric_label = str(metrics.get("primary_metric_label", "mAP50") or "mAP50")
    return SimpleNamespace(
        family=family,
        version=version,
        task_type=task_type,
        task_label=task_type_to_label(task_type),
        display_metrics=build_validation_metric_cards(metrics, task_type),
        primary_metric_label=primary_metric_label,
        primary_metric_value=primary_metric_value_from_metrics(metrics),
    )


__all__ = [
    "_branch_for_task",
    "build_validation_metric_cards",
    "default_validation_metric_cards",
    "extract_validation_metrics",
    "format_validation_summary",
    "primary_metric_value_from_metrics",
    "profile_from_metrics",
]
