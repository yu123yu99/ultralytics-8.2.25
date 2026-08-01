#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""File location helpers for ops feature hub compatibility modules."""

from __future__ import annotations

from pathlib import Path

from yolov8.utils.ops_feature_hub_compat_common import _get_project_root
from yolov8.utils.ops_feature_hub_constants import (
    _ALERT_SIMULATION_REPORT_FILE,
    _CAMERA_HEALTH_FILE,
    _CAMERA_POLICY_FILE,
    _DIAGNOSTIC_SHARE_AUDIT_FILE,
    _FIELD_ACCEPTANCE_FILE,
    _FIELD_INSPECTION_TASK_FILE,
    _GATE_CHECK_FILE,
    _GUI_LOCALIZATION_FIX_FILE,
    _GUI_LOCALIZATION_INVENTORY_FILE,
    _GUI_LOCALIZATION_REPORT_FILE,
    _LOG_ANOMALY_FILE,
    _MODEL_RELEASE_OBSERVATION_FILE,
    _MODEL_RELEASE_OBSERVATION_SCHEDULE_FILE,
    _MODEL_RELEASE_RISK_FILE,
    _MODEL_ROLLBACK_APPROVAL_FILE,
    _MODEL_ROLLBACK_AUDIT_FILE,
    _MULTI_SITE_BATCH_QUEUE_FILE,
    _MULTI_SITE_BATCH_REPORT_FILE,
    _MULTI_SITE_BATCH_SCHEDULE_FILE,
    _MULTI_SITE_BATCH_TASK_FILE,
    _MULTI_SITE_EFFECT_COMPARE_FILE,
    _MULTI_SITE_HEALTH_PREDICTION_EVENT_FILE,
    _MULTI_SITE_HEALTH_PREDICTION_FILE,
    _MULTI_SITE_HEALTH_SNAPSHOT_FILE,
    _MULTI_SITE_OVERVIEW_FILE,
    _MULTI_SITE_REGISTRY_FILE,
    _MULTI_SITE_SYNC_FILE,
    _MULTI_SITE_TOPOLOGY_FILE,
    _OFFLINE_DIAGNOSTIC_FILE,
    _OPS_CORRELATION_FILE,
    _OPS_GOVERNANCE_FILE,
    _OPS_INBOX_FILE,
    _OPS_LEDGER_DB_FILE,
    _OPS_PERIODIC_REPORT_FILE,
    _OPS_PERIODIC_SCHEDULE_FILE,
    _OPS_POLICY_ORCHESTRATION_FILE,
    _OPS_STORAGE_ACTIVE_MANIFEST_FILE,
    _OPS_STORAGE_POLICY_FILE,
    _OPS_STORAGE_RESTORE_FILE,
    _OPS_STORAGE_TIERING_FILE,
    _PRODUCTION_DUTY_REPORT_FILE,
    _PROTECTED_DIAGNOSTIC_FILE,
    _REMOTE_ASSISTANCE_FILE,
    _REMOTE_ASSISTANCE_SLA_FILE,
    _RUNTIME_GUARD_EVENT_FILE,
)

__all__ = [
    "_ops_center_dir",
    "_ops_inbox_path",
    "_ops_periodic_report_path",
    "_ops_storage_tiering_path",
    "_ops_storage_policy_path",
    "_ops_storage_restore_path",
    "_ops_storage_active_manifest_path",
    "_ops_ledger_db_path",
    "_ops_governance_path",
    "_ops_policy_orchestration_path",
    "_multi_site_effect_compare_path",
    "_ops_periodic_schedule_path",
    "_camera_policy_path",
    "_gui_localization_report_index_path",
    "_alert_simulation_report_index_path",
    "_camera_health_index_path",
    "_field_acceptance_index_path",
    "_gui_localization_fix_index_path",
    "_gui_localization_inventory_path",
    "_gate_check_index_path",
    "_runtime_guard_event_path",
    "_correlation_report_index_path",
    "_field_inspection_task_path",
    "_log_anomaly_report_index_path",
    "_offline_diagnostic_index_path",
    "_protected_diagnostic_index_path",
    "_model_release_observation_path",
    "_model_release_observation_schedule_path",
    "_model_release_risk_path",
    "_remote_assistance_path",
    "_production_duty_report_path",
    "_diagnostic_share_audit_path",
    "_multi_site_registry_path",
    "_multi_site_overview_path",
    "_multi_site_sync_path",
    "_multi_site_batch_task_path",
    "_multi_site_batch_schedule_path",
    "_multi_site_batch_queue_path",
    "_multi_site_batch_report_path",
    "_multi_site_health_snapshot_path",
    "_multi_site_health_prediction_path",
    "_multi_site_health_prediction_followup_path",
    "_multi_site_topology_path",
    "_model_rollback_approval_path",
    "_model_rollback_audit_path",
    "_remote_assistance_sla_path",
]


def _ops_center_dir(project_root: str | Path | None = None) -> Path:
    if project_root is not None:
        return _get_project_root(project_root) / "runs" / "ops_center"

    from yolov8.utils.common.path import get_path_helper

    return get_path_helper().get_output_root(create=False) / "ops_center"


def _ops_inbox_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _OPS_INBOX_FILE


def _ops_periodic_report_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _OPS_PERIODIC_REPORT_FILE


def _ops_storage_tiering_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _OPS_STORAGE_TIERING_FILE


def _ops_storage_policy_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _OPS_STORAGE_POLICY_FILE


def _ops_storage_restore_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _OPS_STORAGE_RESTORE_FILE


def _ops_storage_active_manifest_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _OPS_STORAGE_ACTIVE_MANIFEST_FILE


def _ops_ledger_db_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _OPS_LEDGER_DB_FILE


def _ops_governance_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _OPS_GOVERNANCE_FILE


def _ops_policy_orchestration_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _OPS_POLICY_ORCHESTRATION_FILE


def _multi_site_effect_compare_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _MULTI_SITE_EFFECT_COMPARE_FILE


def _ops_periodic_schedule_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _OPS_PERIODIC_SCHEDULE_FILE


def _camera_policy_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _CAMERA_POLICY_FILE


def _gui_localization_report_index_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _GUI_LOCALIZATION_REPORT_FILE


def _alert_simulation_report_index_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _ALERT_SIMULATION_REPORT_FILE


def _camera_health_index_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _CAMERA_HEALTH_FILE


def _field_acceptance_index_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _FIELD_ACCEPTANCE_FILE


def _gui_localization_fix_index_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _GUI_LOCALIZATION_FIX_FILE


def _gui_localization_inventory_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _GUI_LOCALIZATION_INVENTORY_FILE


def _gate_check_index_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _GATE_CHECK_FILE


def _runtime_guard_event_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _RUNTIME_GUARD_EVENT_FILE


def _correlation_report_index_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _OPS_CORRELATION_FILE


def _field_inspection_task_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _FIELD_INSPECTION_TASK_FILE


def _log_anomaly_report_index_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _LOG_ANOMALY_FILE


def _offline_diagnostic_index_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _OFFLINE_DIAGNOSTIC_FILE


def _protected_diagnostic_index_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _PROTECTED_DIAGNOSTIC_FILE


def _model_release_observation_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _MODEL_RELEASE_OBSERVATION_FILE


def _model_release_observation_schedule_path(
    project_root: str | Path | None = None,
) -> Path:
    return _ops_center_dir(project_root) / _MODEL_RELEASE_OBSERVATION_SCHEDULE_FILE


def _model_release_risk_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _MODEL_RELEASE_RISK_FILE


def _remote_assistance_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _REMOTE_ASSISTANCE_FILE


def _production_duty_report_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _PRODUCTION_DUTY_REPORT_FILE


def _diagnostic_share_audit_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _DIAGNOSTIC_SHARE_AUDIT_FILE


def _multi_site_registry_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _MULTI_SITE_REGISTRY_FILE


def _multi_site_overview_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _MULTI_SITE_OVERVIEW_FILE


def _multi_site_sync_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _MULTI_SITE_SYNC_FILE


def _multi_site_batch_task_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _MULTI_SITE_BATCH_TASK_FILE


def _multi_site_batch_schedule_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _MULTI_SITE_BATCH_SCHEDULE_FILE


def _multi_site_batch_queue_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _MULTI_SITE_BATCH_QUEUE_FILE


def _multi_site_batch_report_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _MULTI_SITE_BATCH_REPORT_FILE


def _multi_site_health_snapshot_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _MULTI_SITE_HEALTH_SNAPSHOT_FILE


def _multi_site_health_prediction_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _MULTI_SITE_HEALTH_PREDICTION_FILE


def _multi_site_health_prediction_followup_path(
    project_root: str | Path | None = None,
) -> Path:
    return _ops_center_dir(project_root) / _MULTI_SITE_HEALTH_PREDICTION_EVENT_FILE


def _multi_site_topology_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _MULTI_SITE_TOPOLOGY_FILE


def _model_rollback_approval_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _MODEL_ROLLBACK_APPROVAL_FILE


def _model_rollback_audit_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _MODEL_ROLLBACK_AUDIT_FILE


def _remote_assistance_sla_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _REMOTE_ASSISTANCE_SLA_FILE
