#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared imports and lookup helpers for ValidatePage mixins."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog

from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.yolo_support_panel import populate_yolo_support_panel
from yolov8.utils.model_artifacts import (
    find_preferred_trained_model,
    record_model_validation_result,
    resolve_unified_model_dir,
)
from yolov8.utils.ops_feature_hub import (
    build_validation_report_preview,
    check_training_resource_guard,
    export_validation_report_digest,
    generate_validation_report_bundle,
    list_validation_report_records,
    recommend_model_for_dataset,
    record_active_learning_batch,
    resolve_validation_report_dir,
)
from yolov8.utils.yolo_family_adapter import (
    build_capability_hint,
    build_model_profile,
    build_yolo_support_matrix,
    default_validation_metric_cards,
    format_validation_summary,
    infer_model_task_type,
    profile_from_metrics,
    task_prefers_directory_dataset,
)

logger = logging.getLogger(__name__)


def _page_attr(name: str):
    return getattr(sys.modules["yolov8.gui.widgets.validate_page"], name)


__all__ = [
    "QDesktopServices",
    "QFileDialog",
    "Qt",
    "QUrl",
    "Path",
    "ToastNotification",
    "_page_attr",
    "build_capability_hint",
    "build_model_profile",
    "build_validation_report_preview",
    "build_yolo_support_matrix",
    "check_training_resource_guard",
    "default_validation_metric_cards",
    "export_validation_report_digest",
    "find_preferred_trained_model",
    "format_validation_summary",
    "generate_validation_report_bundle",
    "infer_model_task_type",
    "list_validation_report_records",
    "logger",
    "profile_from_metrics",
    "populate_yolo_support_panel",
    "recommend_model_for_dataset",
    "record_active_learning_batch",
    "record_model_validation_result",
    "resolve_unified_model_dir",
    "resolve_validation_report_dir",
    "task_prefers_directory_dataset",
]
