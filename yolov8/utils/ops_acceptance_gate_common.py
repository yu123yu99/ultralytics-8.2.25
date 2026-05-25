"""Shared compatibility imports for acceptance gate modules."""

from __future__ import annotations

import yolov8.utils.ops_feature_hub_compat as _compat

_COMPAT_NAMES = (
    'AcceptanceReportExportBundle',
    'ActiveLearningSample',
    'AlertReplaySimulationReport',
    'AlertTicketRecord',
    'Any',
    'CameraHealthRecord',
    'CameraInferencePolicy',
    'GateCheckResult',
    'ModelReleaseRiskAssessment',
    'Path',
    '_alert_simulation_report_index_path',
    '_camera_health_index_path',
    '_gate_check_index_path',
    '_get_project_root',
    '_list_records_from_index',
    '_model_release_risk_path',
    '_normalize_path_text',
    '_now_text',
    '_ops_center_dir',
    '_parse_jsonish',
    '_parse_time',
    '_read_json',
    '_read_list_payload',
    '_same_dataset',
    '_sha1_text',
    '_to_float',
    '_write_json',
    '_write_list_payload',
    'asdict',
    'create_alert_ticket',
    'datetime',
    'json',
    'list_alert_tickets',
    'list_camera_inference_policies',
    'list_dataset_quality_rankings',
    'list_field_acceptance_reports',
    'list_model_release_records',
    'list_resource_queue_items',
    'list_site_backup_records',
    'list_stability_inspections',
    'list_validation_report_records',
    'preview_site_backup_restore',
    'record_active_learning_sample',
    'resolve_project_path',
    'save_camera_inference_policy',
    'shutil',
    'time',
    'update_alert_ticket',
)

for _name in _COMPAT_NAMES:
    if hasattr(_compat, _name):
        globals()[_name] = getattr(_compat, _name)

__all__ = [name for name in _COMPAT_NAMES if name in globals()]
