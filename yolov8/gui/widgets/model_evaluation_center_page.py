#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified model evaluation center page."""
from __future__ import annotations

from pathlib import Path

from yolov8.gui.widgets.lazy_tab_center_page import LazyTabCenterPage
from yolov8.utils.ops_feature_hub import list_validation_report_records


class ModelEvaluationCenterPage(LazyTabCenterPage):
    """Container for validation, comparison, and profiling workflows."""

    TITLE = "\u6a21\u578b\u8bc4\u4f30\u4e2d\u5fc3"
    SUBTITLE = (
        "\u628a\u6a21\u578b\u9a8c\u8bc1\u3001\u591a\u6a21\u578b\u5bf9\u6bd4\u548c\u6027\u80fd"
        "\u5206\u6790\u6536\u675f\u5230\u540c\u4e00\u6761\u8bc4\u4f30\u94fe\u8def\u4e2d\u3002"
    )
    CONTEXT_KEYS = ("model_evaluation_tab", "target_tab", "target_page", "page_id")
    SUMMARY_ITEMS = (
        ("\u8bc4\u4f30\u94fe\u8def", "\u9a8c\u8bc1 -> \u5bf9\u6bd4 -> \u5206\u6790", "\u9002\u5408\u4ece\u7ed3\u679c\u53ef\u7528\u6027\u8d70\u5230\u6027\u80fd\u74f6\u9888"),
    )
    TAB_DEFS = (
        ("validate", "\u6a21\u578b\u9a8c\u8bc1", "yolov8.gui.widgets.validate_page", "ValidatePage"),
        ("compare", "\u591a\u6a21\u578b\u5bf9\u6bd4", "yolov8.gui.widgets.compare_eval_page", "CompareEvalPage"),
        ("profiler", "\u6027\u80fd\u5206\u6790", "yolov8.gui.widgets.profiler_page", "ProfilerPage"),
    )

    def _overview_status_items(self):
        items = list(super()._overview_status_items())
        try:
            records = list_validation_report_records(limit=1)
        except Exception:
            records = []
        if records:
            latest = records[0]
            metric = latest.metrics.get("map50", latest.metrics.get("accuracy", ""))
            metric_text = f" | 指标 {float(metric):.3f}" if isinstance(metric, (int, float)) else ""
            items.append((
                "最近验证",
                Path(latest.model_path).name or latest.title,
                f"{latest.generated_at}{metric_text}",
            ))
        else:
            items.append(("最近验证", "暂无记录", "完成一次模型验证后自动更新"))
        return tuple(items)


__all__ = ["ModelEvaluationCenterPage"]
