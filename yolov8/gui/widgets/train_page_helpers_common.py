#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared imports and helpers for TrainPage helper modules."""

from __future__ import annotations

import io
import logging
import re
import sys
import threading
from importlib import import_module
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QEasingCurve, QObject, QPropertyAnimation, QThread, Qt, Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from yolov8.config.config_utils import GUIConfigManager
from yolov8.core.train import (
    apply_training_stop_request,
    build_training_params,
    build_ultralytics_training_kwargs,
)
from yolov8.utils.common.path import get_path_helper
from yolov8.utils.model_artifacts import sync_training_run_models
from yolov8.utils.training_amp_guard import DEFAULT_AMP_PROBE_WEIGHTS, prepare_amp_for_training
from yolov8.utils.training_cache_policy import analyze_disk_cache_policy
from yolov8.utils.training_resume_checkpoint import (
    format_non_resumable_reason,
    preserve_resume_checkpoint,
    resolve_resume_checkpoint,
)
from yolov8.utils.yolo_family_adapter import (
    infer_model_family,
    infer_model_task_type,
    load_yolo_family_model,
    task_type_to_label,
)
from yolov8.utils.yolo_legacy_runtime import (
    LEGACY_YOLO_FAMILIES,
    build_legacy_bridge_reason,
    discover_legacy_runtime,
    legacy_task_bridge_ready,
    run_legacy_training,
)
from yolov8.adapters.yolo_ecosystem_bridge import run_ecosystem_training
from yolov8.utils.yolo_ecosystem_runtime import (
    EXTERNAL_YOLO_FAMILIES,
    discover_ecosystem_runtime,
)

logger = logging.getLogger(__name__)

def _helper_attr(name: str):
    return getattr(import_module("yolov8.gui.widgets.train_page_helpers"), name)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[mGKJHABCDEFsuTSr]")
_CYAN    = "#00E5FF"
_SUCCESS = "#10B981"
_WARN    = "#F59E0B"
_INDIGO  = "#6366F1"
_BORDER  = "#1A2035"
_BG_CARD = "#0F1629"
_BG_SURF = "#131B2E"
_TXT_MUT = "#6B7280"
_TXT_PRI = "#E2E8F0"


def _is_windows_platform() -> bool:
    return sys.platform == "win32"


def _normalize_training_cache(value):
    if isinstance(value, bool):
        return "disk" if value else False
    text = str(value or "").strip().lower()
    if text in {"", "off", "false", "none", "0", "disabled"}:
        return False
    if text in {"disk", "ram"}:
        return text
    return "disk"


__all__ = [
    'io',
    'logging',
    're',
    'sys',
    'threading',
    'Path',
    'Optional',
    'QEasingCurve',
    'QObject',
    'QPropertyAnimation',
    'QThread',
    'Qt',
    'Signal',
    'QDoubleSpinBox',
    'QGridLayout',
    'QHBoxLayout',
    'QLabel',
    'QPushButton',
    'QSlider',
    'QToolButton',
    'QVBoxLayout',
    'QWidget',
    'GUIConfigManager',
    'build_training_params',
    'build_ultralytics_training_kwargs',
    'apply_training_stop_request',
    'get_path_helper',
    'sync_training_run_models',
    'DEFAULT_AMP_PROBE_WEIGHTS',
    'prepare_amp_for_training',
    'analyze_disk_cache_policy',
    'format_non_resumable_reason',
    'preserve_resume_checkpoint',
    'resolve_resume_checkpoint',
    'infer_model_family',
    'infer_model_task_type',
    'load_yolo_family_model',
    'task_type_to_label',
    'LEGACY_YOLO_FAMILIES',
    'build_legacy_bridge_reason',
    'discover_legacy_runtime',
    'legacy_task_bridge_ready',
    'run_legacy_training',
    'run_ecosystem_training',
    'EXTERNAL_YOLO_FAMILIES',
    'discover_ecosystem_runtime',
    'logger',
    '_helper_attr',
    '_ANSI_RE',
    '_CYAN',
    '_SUCCESS',
    '_WARN',
    '_INDIGO',
    '_BORDER',
    '_BG_CARD',
    '_BG_SURF',
    '_TXT_MUT',
    '_TXT_PRI',
    '_is_windows_platform',
    '_normalize_training_cache',
]
