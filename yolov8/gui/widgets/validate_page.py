#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型验证页面 (ValidatePage)

功能：
  - 在后台 QThread 中调用 model.val() 评估 mAP50/mAP50-95/Precision/Recall
  - 🆕 阶段二支持：「导出漏检图片」— 对每张验证图推理后与 GT 对比，
    将 IoU 低于阈值（漏检/误检）的图片复制到指定目录，
    供难例复核页和气象增强面板继续处理。
"""
# Split modules resolve injected dependencies through this host module.
# ruff: noqa: F401
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QFileDialog,
    QLabel,
    QPushButton,
    QWidget,
)

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.utils.dataset_registry import resolve_active_dataset_config
from yolov8.gui.widgets.validate_page_helpers import (
    _MisDetectExportThread,
    _ValidateThread,
)
from yolov8.gui.widgets.validate_page_sections import (
    install_validate_page_sections,
)
from yolov8.gui.widgets.validate_page_mixins import ValidatePageBehaviorMixin
from yolov8.utils.model_artifacts import (
    find_preferred_trained_model,
    record_model_validation_result,
    resolve_available_model_path,
    resolve_unified_model_dir,
)
from yolov8.utils.yolo_family_adapter import (
    build_capability_hint,
    build_yolo_support_matrix,
    build_model_profile,
    default_validation_metric_cards,
    format_validation_summary,
    infer_model_family,
    infer_model_task_type,
    profile_from_metrics,
    task_prefers_directory_dataset,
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

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 模型验证页面
# ─────────────────────────────────────────────


class ValidatePage(ValidatePageBehaviorMixin, QWidget):
    """Model validation page with hard-sample export workflow."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._thread:        Optional[_ValidateThread]        = None
        self._export_thread: Optional[_MisDetectExportThread] = None
        self._preferred_model_path = self._resolve_preferred_model_path()
        self._model_path = self._preferred_model_path
        self._data_path  = resolve_active_dataset_config(config=self._config)
        self._last_report_bundle = None
        self._report_center_dialog = None
        self._report_records = []
        self._filtered_report_records = []
        self._report_record_lookup = {}
        self._navigation_context: dict = {}
        self._capability_profile = build_model_profile(self._model_path or self._config.get_model_path(), config=self._config)
        self._build_ui()
        self._refresh_support_panel()
        self._refresh_model_capability_state()


install_validate_page_sections(ValidatePage)


__all__ = ["ValidatePage"]
