#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""统一模型目录的可视化管理页面。"""
# Split modules resolve injected dependencies through this host module.
# ruff: noqa: F401
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QMessageBox, QTableWidgetItem, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.model_library_page_helpers import (
    UnifiedModelRecord,
    build_model_compare_text,
    build_model_detail,
    build_model_detail_html,
    collect_model_tags,
    delete_unified_model,
    format_validation_count,
    format_validation_score,
    format_model_size,
    format_model_time,
    format_status_text,
    format_tags_for_edit,
    format_task_label,
    validation_record_primary_metric_value,
    group_archived_model_records,
    list_unified_models,
    parse_tags_text,
    rank_model_validation_records,
    resolve_unified_model_dir,
    select_archived_model_cleanup_records,
    source_to_color,
    update_model_library_metadata,
)
from yolov8.gui.widgets.model_library_page_actions import ModelLibraryActionMixin
from yolov8.gui.widgets.model_library_page_state import ModelLibraryStateMixin
from yolov8.gui.widgets.model_library_page_default_actions import (
    install_model_library_default_actions,
)
from yolov8.gui.widgets.model_library_page_sections import (
    install_model_library_page_sections,
)
from yolov8.gui.widgets.model_library_page_support import ModelLibrarySupportMixin
from yolov8.gui.widgets.model_library_page_workers import (
    ArchiveHistoricalModelsThread,
    EcosystemCapabilitySmokeThread,
)
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.utils.dialog_factory import DialogFactory
from yolov8.utils.model_artifacts import archive_historical_training_models
from yolov8.utils.ops_asset_ab import (
    create_model_ab_experiment,
    evaluate_model_ab_experiment,
    list_model_ab_experiments,
    mark_model_ab_experiment_applied,
    promote_model_ab_experiment,
    update_model_ab_runtime_metrics,
)
from yolov8.utils.ops_feature_hub import (
    apply_model_recommendation,
    list_model_release_records,
    publish_model_gray_release,
    recommend_model_for_dataset,
    rollback_latest_gray_release,
    run_operation_gate_check,
    summarize_model_release_status,
)
from yolov8.utils.yolo_ecosystem_capability_smoke import (
    EcosystemCapabilitySmokeResult,
    run_all_ecosystem_capability_smokes,
)
from yolov8.utils.yolo_family_adapter import build_model_profile, build_yolo_support_matrix

logger = logging.getLogger(__name__)


class ModelLibraryPage(ModelLibraryStateMixin, ModelLibraryActionMixin, ModelLibrarySupportMixin, QWidget):
    """Unified model library management page."""

    prediction_default_changed = Signal(str)
    training_default_changed = Signal(str)
    model_assets_updated = Signal(object)

    def __init__(self, parent=None, project_root: Path | None = None) -> None:
        super().__init__(parent)
        self._project_root = project_root
        self._config = GUIConfigManager()
        self._all_models: list[UnifiedModelRecord] = []
        self._visible_models: list[UnifiedModelRecord] = []
        self._all_ab_experiments = []
        self._ab_experiments = []
        self._navigation_context: dict = {}
        self._archive_thread: ArchiveHistoricalModelsThread | None = None
        self._ecosystem_smoke_thread: EcosystemCapabilitySmokeThread | None = None
        self._ecosystem_smoke_results: list[EcosystemCapabilitySmokeResult] = []
        self._ecosystem_smoke_error = ""
        self._build_ui()
        if hasattr(self, "_sort_combo") and self._sort_combo.count() >= 7:
            self._sort_combo.setItemText(6, "按最佳主指标：高到低")
        if hasattr(self, "_model_table"):
            self._model_table.setHorizontalHeaderLabels(
                ["模型名", "来源", "任务类型", "最佳主指标", "验证次数", "状态", "大小", "更新时间", "相对路径"]
            )
        self._refresh_models(show_toast=False)


install_model_library_page_sections(ModelLibraryPage)


install_model_library_default_actions(ModelLibraryPage)


__all__ = ["ModelLibraryPage"]
