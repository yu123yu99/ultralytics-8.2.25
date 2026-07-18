"""Constants shared by ops feature hub compatibility modules."""

_QUALITY_FILE = "quality_leaderboard.json"
_ACTIVE_INDEX_FILE = "queue_index.json"
_ACTIVE_LOG_FILE = "queue.jsonl"
_MODEL_RELEASE_FILE = "model_release_history.json"
_DATASET_SNAPSHOT_FILE = "dataset_version_snapshots.json"
_TRAINING_SCHEDULE_FILE = "training_schedule_center.json"
_ALERT_TICKET_FILE = "alert_ticket_center.json"
_CAMERA_POLICY_FILE = "camera_inference_policies.json"
_STABILITY_FILE = "stability_inspection.json"
_STABILITY_SAMPLE_FILE = "stability_samples.json"
_STABILITY_REPORT_FILE = "stability_period_reports.json"
_SITE_BACKUP_INDEX_FILE = "site_backup_index.json"
_SITE_RESTORE_FILE = "site_restore_history.json"
_DATASET_GOVERNANCE_FILE = "dataset_governance_tasks.json"
_RESOURCE_QUEUE_FILE = "resource_queue_center.json"
_PRODUCTION_AUDIT_FILE = "production_audit_reports.json"
_GUI_LOCALIZATION_REPORT_FILE = "gui_localization_reports.json"
_ALERT_SIMULATION_REPORT_FILE = "alert_simulation_reports.json"
_CAMERA_HEALTH_FILE = "camera_health_records.json"
_FIELD_ACCEPTANCE_FILE = "field_acceptance_reports.json"
_CAMERA_HEALTH_REPORT_FILE = "camera_health_period_reports.json"
_GUI_LOCALIZATION_FIX_FILE = "gui_localization_fix_candidates.json"
_GUI_LOCALIZATION_INVENTORY_FILE = "gui_localization_inventory.json"
_GATE_CHECK_FILE = "operation_gate_checks.json"
_RUNTIME_GUARD_EVENT_FILE = "runtime_guard_alert_events.json"
_RUNTIME_GUARD_DELIVERY_FILE = "runtime_guard_notification_deliveries.json"
_RUNTIME_GUARD_DELIVERY_DB_FILE = "runtime_guard_notification_deliveries.sqlite3"
_OPS_CORRELATION_FILE = "ops_correlation_reports.json"
_FIELD_INSPECTION_TASK_FILE = "field_inspection_tasks.json"
_LOG_ANOMALY_FILE = "log_anomaly_reports.json"
_OFFLINE_DIAGNOSTIC_FILE = "offline_diagnostic_packages.json"
_PROTECTED_DIAGNOSTIC_FILE = "protected_diagnostic_packages.json"
_DIAGNOSTIC_SHARE_AUDIT_FILE = "diagnostic_share_audit_records.json"
_MODEL_RELEASE_OBSERVATION_FILE = "model_release_observation_windows.json"
_MODEL_RELEASE_OBSERVATION_SCHEDULE_FILE = "model_release_observation_schedule.json"
_MODEL_ROLLBACK_APPROVAL_FILE = "model_rollback_approval_center.json"
_MODEL_RELEASE_RISK_FILE = "model_release_risk_assessments.json"
_REMOTE_ASSISTANCE_FILE = "remote_assistance_advice.json"
_PRODUCTION_DUTY_REPORT_FILE = "production_duty_daily_reports.json"
_MULTI_SITE_REGISTRY_FILE = "multi_site_registry.json"
_MULTI_SITE_OVERVIEW_FILE = "multi_site_ops_overview.json"
_MULTI_SITE_SYNC_FILE = "multi_site_sync_center.json"
_MULTI_SITE_BATCH_TASK_FILE = "multi_site_batch_tasks.json"
_MULTI_SITE_BATCH_SCHEDULE_FILE = "multi_site_batch_schedules.json"
_MULTI_SITE_BATCH_QUEUE_FILE = "multi_site_batch_queue.json"
_MULTI_SITE_BATCH_REPORT_FILE = "multi_site_batch_report_summaries.json"
_MULTI_SITE_HEALTH_SNAPSHOT_FILE = "multi_site_health_snapshots.json"
_MULTI_SITE_HEALTH_PREDICTION_FILE = "multi_site_health_predictions.json"
_MULTI_SITE_HEALTH_PREDICTION_EVENT_FILE = "multi_site_health_prediction_followups.json"
_MULTI_SITE_TOPOLOGY_FILE = "multi_site_topology_snapshots.json"
_FIELD_ACCEPTANCE_SCORE_FILE = "field_acceptance_score_reports.json"
_MODEL_ROLLBACK_AUDIT_FILE = "model_rollback_audit_exports.json"
_REMOTE_ASSISTANCE_SLA_FILE = "remote_assistance_sla_events.json"
_OPS_INBOX_FILE = "ops_message_inbox.json"
_OPS_PERIODIC_REPORT_FILE = "ops_periodic_report_center.json"
_OPS_STORAGE_TIERING_FILE = "ops_center_storage_tiering.json"
_OPS_STORAGE_POLICY_FILE = "ops_center_storage_policy.json"
_OPS_STORAGE_RESTORE_FILE = "ops_center_storage_restore_history.json"
_OPS_STORAGE_ACTIVE_MANIFEST_FILE = "ops_center_storage_active_manifest.json"
_OPS_LEDGER_DB_FILE = "ops_center_ledger.sqlite3"
_OPS_GOVERNANCE_FILE = "ops_governance_center.json"
_OPS_PERIODIC_SCHEDULE_FILE = "ops_periodic_report_schedules.json"
_MULTI_SITE_EFFECT_COMPARE_FILE = "multi_site_effect_comparisons.json"
_OPS_POLICY_ORCHESTRATION_FILE = "ops_policy_orchestration.json"
_OPS_POLICY_DIGEST_MESSAGE_TYPE_LABELS = {
    "overview": "\u603b\u89c8",
    "high_risk": "\u9ad8\u98ce\u9669\u6458\u8981",
    "benefit": "\u6536\u76ca\u53d8\u5316",
}
_OPS_POLICY_SYNC_PAUSE_MARKER = "[策略编排暂停同步]"
_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ACTIVE_LEARNING_STATUS_PENDING = "待复核"
ACTIVE_LEARNING_STATUS_ACCEPTED = "已采纳"
ACTIVE_LEARNING_STATUS_REJECTED = "已忽略"
ACTIVE_LEARNING_STATUS_TRAINING = "已送训练"
ACTIVE_LEARNING_STATUSES = (
    ACTIVE_LEARNING_STATUS_PENDING,
    ACTIVE_LEARNING_STATUS_ACCEPTED,
    ACTIVE_LEARNING_STATUS_REJECTED,
    ACTIVE_LEARNING_STATUS_TRAINING,
)

__all__ = [
    name
    for name in globals()
    if (name.startswith("_") and not name.startswith("__")) or name.startswith("ACTIVE_LEARNING_")
]
