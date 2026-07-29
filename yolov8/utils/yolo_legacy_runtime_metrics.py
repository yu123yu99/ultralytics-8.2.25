#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Metric parsing helpers for legacy YOLO validation output."""
from __future__ import annotations

import re

_METRIC_LINE_RE = re.compile(
    r"\ball\b.*?([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)\s*$"
)
_COCO_SUMMARY_RE = re.compile(
    r"Average\s+(Precision|Recall)\s+\((AP|AR)\)\s+@\[\s+IoU=([0-9:.]+)\s+\|\s+area=\s+all\s+\|\s+maxDets=\s*(\d+)\s*\]\s*=\s*([\-0-9.]+)",
    re.IGNORECASE,
)
_NAMED_METRIC_RE = {
    "Precision": re.compile(r"(?:precision|P)\s*[:=]\s*([0-9]*\.?[0-9]+)", re.IGNORECASE),
    "Recall": re.compile(r"(?:recall|R)\s*[:=]\s*([0-9]*\.?[0-9]+)", re.IGNORECASE),
    "mAP50": re.compile(r"(?:map50|mAP@?0\.?5)\s*[:=]\s*([0-9]*\.?[0-9]+)", re.IGNORECASE),
    "mAP50-95": re.compile(
        r"(?:map50-95|map50_95|mAP@?0\.5:0\.95)\s*[:=]\s*([0-9]*\.?[0-9]+)",
        re.IGNORECASE,
    ),
}
_CLASSIFY_ALL_RE = re.compile(
    r"^\s*all\s+\d+\s+([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)\s*$",
    re.IGNORECASE,
)
_SEGMENT_ALL_RE = re.compile(
    r"^\s*all\s+\d+\s+\d+\s+([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)\s*$",
    re.IGNORECASE,
)


def _normalize_legacy_task(task_type: str | None) -> str:
    normalized = str(task_type or "").strip().lower().replace("-", "_")
    return normalized if normalized in {"detect", "classify", "segment"} else "detect"


def parse_legacy_validation_metrics(output_text: str, task_type: str = "detect") -> dict[str, float]:
    normalized_task = _normalize_legacy_task(task_type)
    metrics = {
        "mAP50": 0.0,
        "mAP50-95": 0.0,
        "Precision": 0.0,
        "Recall": 0.0,
    }
    if normalized_task == "classify":
        for line in output_text.splitlines():
            match = _CLASSIFY_ALL_RE.search(line.strip())
            if match:
                top1 = round(float(match.group(1)), 4)
                top5 = round(float(match.group(2)), 4)
                return {
                    "Top1": top1,
                    "Top5": top5,
                    "Accuracy": top1,
                }
        return {"Top1": 0.0, "Top5": 0.0, "Accuracy": 0.0}

    if normalized_task == "segment":
        for line in output_text.splitlines():
            match = _SEGMENT_ALL_RE.search(line.strip())
            if match:
                values = [round(float(match.group(index)), 4) for index in range(1, 9)]
                return {
                    "Precision": values[0],
                    "Recall": values[1],
                    "mAP50": values[2],
                    "mAP50-95": values[3],
                    "Box/Precision": values[0],
                    "Box/Recall": values[1],
                    "Box/mAP50": values[2],
                    "Box/mAP50-95": values[3],
                    "Mask/Precision": values[4],
                    "Mask/Recall": values[5],
                    "Mask/mAP50": values[6],
                    "Mask/mAP50-95": values[7],
                }
    last_table_match = None
    for line in output_text.splitlines():
        match = _METRIC_LINE_RE.search(line.strip())
        if match:
            last_table_match = match
    if last_table_match is not None:
        metrics.update(
            {
                "Precision": round(float(last_table_match.group(1)), 4),
                "Recall": round(float(last_table_match.group(2)), 4),
                "mAP50": round(float(last_table_match.group(3)), 4),
                "mAP50-95": round(float(last_table_match.group(4)), 4),
            }
        )
        return metrics

    for line in output_text.splitlines():
        match = _COCO_SUMMARY_RE.search(line.strip())
        if not match:
            continue
        metric_kind = match.group(1).lower()
        iou_range = match.group(3)
        max_dets = match.group(4)
        value = max(float(match.group(5)), 0.0)
        if metric_kind == "precision" and iou_range == "0.50:0.95" and max_dets == "100":
            metrics["mAP50-95"] = round(value, 4)
        elif metric_kind == "precision" and iou_range == "0.50" and max_dets == "100":
            metrics["mAP50"] = round(value, 4)
            if metrics["Precision"] == 0.0:
                metrics["Precision"] = round(value, 4)
        elif metric_kind == "recall" and iou_range == "0.50:0.95" and max_dets == "100":
            metrics["Recall"] = round(value, 4)

    for key, pattern in _NAMED_METRIC_RE.items():
        match = pattern.search(output_text)
        if match:
            metrics[key] = round(float(match.group(1)), 4)
    return metrics


__all__ = ["parse_legacy_validation_metrics"]
