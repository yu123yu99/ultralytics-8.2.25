#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility facade for legacy YOLO runtimes."""
# Split runtime modules resolve testable command and runner hooks from this module.
# ruff: noqa: F401
from __future__ import annotations

import shutil
import sys

from yolov8.utils.yolo_legacy_runtime_adapter import LegacyPredictAdapter, create_legacy_predict_adapter
from yolov8.utils.yolo_legacy_runtime_bridge import (
    _collect_legacy_prediction_images,
    _legacy_prediction_payload_to_results,
    _resolve_legacy_export_script,
    _resolve_legacy_predict_script,
    _write_legacy_classify_predict_runner,
    _write_legacy_detect_like_predict_runner,
    _write_legacy_export_runner,
)
from yolov8.utils.yolo_legacy_runtime_capabilities import (
    build_legacy_bridge_reason,
    build_legacy_export_reason,
    build_legacy_predict_reason,
    legacy_export_bridge_ready,
    legacy_predict_bridge_ready,
    legacy_supported_tasks,
    legacy_task_bridge_ready,
    list_legacy_runtime_condition_snapshots,
)
from yolov8.utils.yolo_legacy_runtime_commands import build_legacy_train_command, build_legacy_val_command
from yolov8.utils.yolo_legacy_runtime_constants import LEGACY_YOLO_FAMILIES
from yolov8.utils.yolo_legacy_runtime_discovery import discover_legacy_runtime, list_legacy_runtimes
from yolov8.utils.yolo_legacy_runtime_execution import (
    _run_streaming_subprocess,
    run_legacy_export,
    run_legacy_prediction,
    run_legacy_training,
    run_legacy_validation,
)
from yolov8.utils.yolo_legacy_runtime_install import _run_capture_command
from yolov8.utils.yolo_legacy_runtime_install_facade import install_all_legacy_runtimes, install_legacy_runtime
from yolov8.utils.yolo_legacy_runtime_metrics import parse_legacy_validation_metrics
from yolov8.utils.yolo_legacy_runtime_results import (
    LegacyExportResult,
    LegacyPredictResult,
    LegacyRuntimeConditionSnapshot,
    LegacyRuntimeInfo,
    LegacyRuntimeInstallResult,
    LegacyTrainResult,
    LegacyValResult,
    _LegacyPredictFrameResult,
)

__all__ = [
    "LEGACY_YOLO_FAMILIES",
    "LegacyExportResult",
    "LegacyPredictAdapter",
    "LegacyPredictResult",
    "LegacyRuntimeConditionSnapshot",
    "LegacyRuntimeInfo",
    "LegacyRuntimeInstallResult",
    "LegacyTrainResult",
    "LegacyValResult",
    "build_legacy_bridge_reason",
    "build_legacy_export_reason",
    "build_legacy_predict_reason",
    "build_legacy_train_command",
    "build_legacy_val_command",
    "create_legacy_predict_adapter",
    "discover_legacy_runtime",
    "install_all_legacy_runtimes",
    "install_legacy_runtime",
    "legacy_export_bridge_ready",
    "legacy_predict_bridge_ready",
    "legacy_supported_tasks",
    "legacy_task_bridge_ready",
    "list_legacy_runtime_condition_snapshots",
    "list_legacy_runtimes",
    "parse_legacy_validation_metrics",
    "run_legacy_export",
    "run_legacy_prediction",
    "run_legacy_training",
    "run_legacy_validation",
]
