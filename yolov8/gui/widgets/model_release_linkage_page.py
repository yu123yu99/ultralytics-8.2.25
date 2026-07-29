#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模型发布联动页。"""
# Split modules resolve injected dependencies through this host module.
# ruff: noqa: F401
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.model_library_page_helpers import UnifiedModelRecord, list_unified_models
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.model_release_linkage_page_actions import install_model_release_linkage_page_actions
from yolov8.gui.widgets.model_release_linkage_page_refresh import install_model_release_linkage_page_refresh
from yolov8.gui.widgets.model_release_linkage_page_sections import install_model_release_linkage_page_sections
from yolov8.gui.widgets.model_release_linkage_page_state import install_model_release_linkage_page_state
from yolov8.utils.yolo_family_adapter import build_model_profile, build_yolo_support_matrix
from yolov8.utils.ops_asset_ab import (
    evaluate_model_ab_experiment,
    list_model_ab_experiments,
    promote_model_ab_experiment,
)
from yolov8.utils.ops_feature_hub import (
    approve_model_rollback_approval,
    build_model_release_effect_review_v2,
    evaluate_model_release_observation_windows,
    list_model_release_effect_review_v2_reports,
    list_model_release_observations,
    list_model_release_records,
    list_model_rollback_approvals,
    publish_model_gray_release,
    recommend_model_for_dataset,
    reject_model_rollback_approval,
    run_operation_gate_check,
)


class ModelReleaseLinkagePage(QWidget):
    """把推荐模型、A/B 结果、灰度发布和回滚审批串成一条上线链路。"""

    prediction_default_changed = Signal(str)

    def __init__(self, parent=None, project_root: Path | None = None) -> None:
        super().__init__(parent)
        self._project_root = Path(project_root).resolve() if project_root else None
        self._config = GUIConfigManager()
        self._all_models: list[UnifiedModelRecord] = []
        self._all_ab_experiments = []
        self._all_release_records = []
        self._all_observations = []
        self._all_approvals = []
        self._all_reviews = []
        self._recommendation = None
        self._navigation_context: dict = {}
        self._updating_tables = False
        self._build_ui()
        self._refresh_page()


install_model_release_linkage_page_sections(ModelReleaseLinkagePage)
install_model_release_linkage_page_state(ModelReleaseLinkagePage)
install_model_release_linkage_page_refresh(ModelReleaseLinkagePage)
install_model_release_linkage_page_actions(ModelReleaseLinkagePage)

__all__ = ["ModelReleaseLinkagePage"]
