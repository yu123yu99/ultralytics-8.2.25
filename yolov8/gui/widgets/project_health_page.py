#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ruff: noqa: F401
"""Project health center page."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import QApplication, QFileDialog, QTableWidgetItem, QWidget

from yolov8.gui.utils.font_manager import ensure_application_fonts
from yolov8.gui.widgets.project_health_page_acceptance_actions import (
    install_project_health_page_acceptance_actions,
)
from yolov8.gui.widgets.acceptance_report_lifecycle_worker import (
    AcceptanceReportLifecycleThread,
)
from yolov8.gui.widgets.project_health_page_archive_actions import (
    install_project_health_page_archive_actions,
)
from yolov8.gui.widgets.project_health_page_core_actions import (
    install_project_health_page_core_actions,
)
from yolov8.gui.widgets.project_health_page_field_actions import (
    install_project_health_page_field_actions,
)
from yolov8.gui.widgets.project_health_page_gui_fixes import (
    install_project_health_page_gui_fixes,
)
from yolov8.gui.widgets.project_health_page_helpers import (
    ConfigPathIssue,
    HealthCheckResult,
    build_diagnostic_report,
    collect_field_diagnostics,
    collect_project_health,
    export_diagnostic_report,
    find_missing_config_paths,
    ignore_config_path_issue,
    repair_config_path,
    status_to_color,
    status_to_text,
    summarize_results,
)
from yolov8.gui.widgets.project_health_page_installers import install_depth_model
from yolov8.gui.widgets.project_health_page_lifecycle import (
    install_project_health_page_lifecycle,
)
from yolov8.gui.widgets.project_health_page_ppyoloe import install_project_health_page_ppyoloe
from yolov8.gui.widgets.project_health_page_repair_actions import (
    install_project_health_page_repair_actions,
)
from yolov8.gui.widgets.project_health_page_sections import (
    install_project_health_page_sections,
)
from yolov8.gui.widgets.project_health_page_simulation_actions import (
    install_project_health_page_simulation_actions,
)
from yolov8.gui.widgets.project_health_page_simulation_presenter import (
    install_project_health_page_simulation_presenter,
)
from yolov8.gui.widgets.project_health_page_simulation_worker import (
    _SimulationAcceptanceThread,
)
from yolov8.gui.widgets.project_health_page_support import (
    install_project_health_page_support,
)
from yolov8.gui.widgets.project_health_page_threads import (
    _ArchiveTrainingModelsThread,
    _DepthModelInstallThread,
    _EcosystemCapabilitySmokeThread,
    _FieldDiagnosticsThread,
    _ProjectHealthRefreshThread,
)
from yolov8.gui.widgets.ppyoloe_runtime_worker import PPYOLOERuntimeWorkerThread
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.simulation.acceptance import load_simulation_acceptance_profile
from yolov8.utils.model_artifacts import archive_historical_training_models
from yolov8.utils.ops_feature_hub import (
    apply_gui_localization_fix_candidates,
    archive_field_acceptance_report,
    build_field_acceptance_report_preview,
    build_gui_localization_fix_candidates,
    export_field_acceptance_report,
    list_field_acceptance_reports,
    list_gui_localization_fix_candidates,
    run_gui_localization_audit,
    update_field_acceptance_report,
)
from yolov8.utils.yolo_ecosystem_capability_smoke import (
    EcosystemCapabilitySmokeResult,
    run_all_ecosystem_capability_smokes,
)
from yolov8.utils.yolo_family_adapter import build_yolo_support_matrix
from yolov8.utils.ppyoloe_runtime import inspect_ppyoloe_runtime
from yolov8.utils.ppyoloe_runtime_models import PPYOLOERuntimeStatus
from yolov8.utils.yolo_support_report import export_yolo_support_report


class ProjectHealthPage(QWidget):
    """User-facing one-click project health page."""

    model_assets_updated = Signal(object)

    def __init__(
        self,
        parent=None,
        project_root: Path | None = None,
        *,
        initial_results: list[HealthCheckResult] | None = None,
        initial_checked_at: datetime | None = None,
        defer_initial_health: bool = False,
    ) -> None:
        super().__init__(parent)
        ensure_application_fonts()
        self._project_root = project_root
        self._results: list[HealthCheckResult] = []
        self._missing_config_paths: list[ConfigPathIssue] = []
        self._last_checked_at: datetime | None = None
        self._health_refresh_thread: _ProjectHealthRefreshThread | None = None
        self._health_refresh_show_toast = False
        self._deferred_health_pending = False
        self._skip_next_activation_refresh = initial_results is not None
        self._depth_install_thread: _DepthModelInstallThread | None = None
        self._archive_models_thread: _ArchiveTrainingModelsThread | None = None
        self._field_diagnostics_thread: _FieldDiagnosticsThread | None = None
        self._ecosystem_smoke_thread: _EcosystemCapabilitySmokeThread | None = None
        self._ppyoloe_runtime_thread: PPYOLOERuntimeWorkerThread | None = None
        self._acceptance_lifecycle_thread: AcceptanceReportLifecycleThread | None = None
        self._acceptance_lifecycle_action = ""
        self._ppyoloe_runtime_status: PPYOLOERuntimeStatus | None = None
        self._ecosystem_smoke_results: list[EcosystemCapabilitySmokeResult] = []
        self._ecosystem_smoke_completed = False
        self._ecosystem_smoke_error = ""
        self._acceptance_reports = []
        self._gui_fix_candidates = []
        self._initialize_simulation_acceptance()
        self._build_ui()
        self._refresh_yolo_support_panel()
        self._refresh_ppyoloe_runtime_panel()
        self._refresh_ecosystem_capability_smoke_panel()
        if initial_results is not None:
            self._apply_health_results(
                initial_results,
                checked_at=initial_checked_at,
            )
        elif defer_initial_health:
            self._set_health_loading_state()
            self._deferred_health_pending = True
        else:
            self._refresh_health()
        self._refresh_gui_fix_candidates()
        self._refresh_acceptance_reports()
        self._refresh_latest_simulation_report()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._deferred_health_pending:
            return
        self._deferred_health_pending = False
        QTimer.singleShot(0, self._start_health_refresh)


install_project_health_page_sections(ProjectHealthPage)
install_project_health_page_simulation_presenter(ProjectHealthPage)
install_project_health_page_simulation_actions(ProjectHealthPage)
install_project_health_page_core_actions(ProjectHealthPage)
install_project_health_page_field_actions(ProjectHealthPage)
install_project_health_page_acceptance_actions(ProjectHealthPage)
install_project_health_page_archive_actions(ProjectHealthPage)
install_project_health_page_repair_actions(ProjectHealthPage)
install_project_health_page_support(ProjectHealthPage)
install_project_health_page_ppyoloe(ProjectHealthPage)
install_project_health_page_gui_fixes(ProjectHealthPage)
install_project_health_page_lifecycle(ProjectHealthPage)


__all__ = ["ProjectHealthPage"]
