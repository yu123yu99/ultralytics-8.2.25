#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""运维闭环中心页面。"""
# Split modules resolve injected dependencies through this host module.
# ruff: noqa: F401
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.ops_closed_loop_page_actions import install_ops_closed_loop_page_actions
from yolov8.gui.widgets.ops_closed_loop_page_refresh import install_ops_closed_loop_page_refresh
from yolov8.gui.widgets.ops_closed_loop_page_sections import install_ops_closed_loop_page_sections
from yolov8.gui.widgets.yolo_support_panel import (
    create_yolo_support_panel,
    populate_yolo_support_panel,
)
from yolov8.utils.ops_feature_hub import (
    assess_model_release_risk,
    build_ops_closed_loop_timeline,
    build_model_data_runtime_correlation_report,
    build_multi_site_ops_overview,
    classify_log_anomalies,
    create_encrypted_diagnostic_package,
    create_offline_diagnostic_package,
    create_professional_encrypted_diagnostic_package,
    create_sanitized_diagnostic_package,
    create_tickets_from_remote_advice,
    approve_model_rollback_approval,
    evaluate_model_release_observation_windows,
    export_model_rollback_audit_report,
    generate_production_duty_daily_report,
    import_remote_assistance_advice,
    list_field_inspection_tasks,
    list_log_anomaly_reports,
    list_model_rollback_approvals,
    list_model_release_observations,
    list_model_release_risk_assessments,
    list_multi_site_ops_overview,
    list_ops_center_storage_tiering_records,
    list_ops_center_storage_restore_records,
    list_offline_diagnostic_packages,
    list_ops_correlation_reports,
    list_production_duty_daily_reports,
    list_protected_diagnostic_packages,
    list_remote_advice_sla_events,
    list_remote_assistance_advices,
    list_runtime_guard_alert_events,
    map_remote_advice_to_ticket_template,
    reject_model_rollback_approval,
    restore_ops_center_archive_bundle,
    run_due_model_release_observation_checks,
    run_field_inspection_template,
    run_ops_center_storage_tiering,
    run_ops_center_history_cleanup,
    run_remote_advice_sla_followups,
)
from yolov8.utils.yolo_family_adapter import build_model_profile



class OpsClosedLoopPage(QWidget):
    """把模型、数据、运行、日志和诊断包串成一个现场运维闭环。"""

    def __init__(self, parent=None, project_root: Path | None = None) -> None:
        super().__init__(parent)
        self._project_root = project_root
        self._config = GUIConfigManager()
        self._last_open_path = ""
        self._navigation_context: dict = {}
        self._timeline_records = []
        self._build_ui()
        self._observation_timer = QTimer(self)
        self._observation_timer.setInterval(10 * 60 * 1000)
        self._observation_timer.timeout.connect(self._auto_evaluate_release_observation)
        self._observation_timer.start()
        self._refresh_records()


    def closeEvent(self, event) -> None:
        timer = getattr(self, "_observation_timer", None)
        if timer is not None:
            timer.stop()
        super().closeEvent(event)


install_ops_closed_loop_page_sections(OpsClosedLoopPage)
install_ops_closed_loop_page_refresh(OpsClosedLoopPage)
install_ops_closed_loop_page_actions(OpsClosedLoopPage)

__all__ = ["OpsClosedLoopPage"]
