#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GUI-facing ops feature hub facade."""
from __future__ import annotations

import csv
import sqlite3
import time
from datetime import timedelta
from importlib import import_module

from yolov8.utils.model_artifacts import list_unified_models, resolve_project_path
from yolov8.utils.ops_feature_hub_constants import *  # noqa: F403
from yolov8.utils.ops_feature_hub_records import *  # noqa: F403
from yolov8.utils.ops_feature_hub_extra_records import *  # noqa: F403
from yolov8.utils.ops_feature_hub_asset_lifecycle import _build_ops_asset_lifecycle_records_core
from yolov8.utils.ops_feature_hub_inbox_sync import _sync_ops_message_inbox_base
from yolov8.utils.ops_feature_hub_model_recommendation import (
    _extract_class_metrics,
    _metric_value,
    _recency_bonus,
    _record_metric_label,
    _record_metric_score,
    apply_model_recommendation,
    build_dataset_quality_leaderboard_text,
    recommend_model_for_dataset,
)
from yolov8.utils.ops_feature_hub_multisite_facade import (
    _match_multi_site_sync_health_filter,
    _normalize_health_status_text,
    build_multi_site_topology_snapshot,
    process_multi_site_batch_queue,
    run_multi_site_health_prediction_followups,
    save_multi_site_registry_sites,
)
from yolov8.utils.ops_feature_hub_payloads import (
    _OPS_LEDGER_MODULE_LABELS,
    _OPS_LEDGER_TARGET_PAGES,
    _coerce_ops_policy_rule,
    _coerce_record_payload,
    _ops_ledger_module_label,
    _ops_ledger_target_page,
    _ops_policy_report_window,
)
from yolov8.utils.ops_feature_hub_release_risk import assess_model_release_risk
from yolov8.utils.ops_feature_hub_compat_core import (
    _first_present,
    _get_project_root,
    _issue_count,
    _normalize_path_text,
    _now_text,
    _parse_time,
    _read_json,
    _same_dataset,
    _sha1_text,
    _slug,
    _to_float,
    _to_int,
    _write_json,
)
from yolov8.utils.ops_validation_reports import (
    build_validation_report_preview,
    export_validation_report_digest,
    generate_validation_report_bundle,
    list_validation_report_records,
    resolve_validation_report_dir,
)
from yolov8.utils.ops_camera_resource import (
    build_camera_policy_summary,
    check_training_resource_guard,
    enqueue_resource_guard_task,
    get_camera_inference_policy,
    list_camera_inference_policies,
    list_resource_queue_items,
    retry_ready_resource_queue,
    run_field_upgrade_assistant,
    save_camera_inference_policy,
    save_camera_inference_policy_batch,
    update_resource_queue_item,
)


def _reexport_ops_module_api(module_name: str, *, replace_existing: bool = False) -> None:
    module = import_module(module_name)
    for name in getattr(module, "__all__", ()):
        if replace_existing or name not in globals():
            globals()[name] = getattr(module, name)


def _initialize_feature_hub():
    for _ops_module_name in (
        "yolov8.utils.ops_asset",
        "yolov8.utils.ops_inbox",
        "yolov8.utils.ops_policy",
        "yolov8.utils.ops_governance_acceptance",
        "yolov8.utils.ops_governance_delivery",
        "yolov8.utils.ops_governance_field_delivery",
        "yolov8.utils.ops_governance_runtime",
        "yolov8.utils.ops_governance",
        "yolov8.utils.ops_release_review",
        "yolov8.utils.ops_multi_site_effect",
        "yolov8.utils.ops_dataset_augmentation",
        "yolov8.utils.ops_governance_followups",
        "yolov8.utils.ops_feature_hub_compat",
        "yolov8.utils.ops_asset_ab",
    ):
        _reexport_ops_module_api(_ops_module_name)

    for _ops_module_name in (
        "yolov8.utils.ops_dataset_augmentation",
        "yolov8.utils.ops_governance_followups",
        "yolov8.utils.ops_multi_site_effect",
    ):
        _reexport_ops_module_api(_ops_module_name, replace_existing=True)

    from yolov8.utils import ops_feature_hub_compat as _ops_feature_hub_compat

    for _compat_name in (
        "compare_dataset_augmentation_preset",
        "list_dataset_augmentation_presets",
        "register_multi_site_project",
        "save_dataset_augmentation_preset",
        "_average_values",
        "_correlation_report_index_path",
        "_discover_log_paths",
        "_ensure_ops_ledger_schema",
        "_iter_ops_center_json_records",
        "_list_records_from_index",
        "_log_anomaly_report_index_path",
        "_model_rollback_approval_path",
        "_ops_ledger_record_id",
        "_ops_ledger_reference",
        "_ops_ledger_snapshot_report",
        "_ops_ledger_summary",
        "_ops_ledger_target_page",
        "_ops_ledger_time",
        "_ops_ledger_title",
        "_record_ops_ledger_sync_metric",
        "_send_runtime_guard_notification",
        "_runtime_guard_event_path",
        "_select_dataset_snapshot_for_release",
        "_sort_time_key",
        "_upsert_ops_ledger_records",
    ):
        if _compat_name not in globals() and hasattr(_ops_feature_hub_compat, _compat_name):
            globals()[_compat_name] = getattr(_ops_feature_hub_compat, _compat_name)

    for _compat_private_name in dir(_ops_feature_hub_compat):
        if not _compat_private_name.startswith("_"):
            continue
        if _compat_private_name in globals():
            continue
        globals()[_compat_private_name] = getattr(_ops_feature_hub_compat, _compat_private_name)

    from yolov8.utils.ops_multi_site_effect import (
        build_multi_site_effect_comparison_report,
        list_multi_site_effect_comparison_reports,
    )
    globals()["build_multi_site_effect_comparison_report"] = build_multi_site_effect_comparison_report
    globals()["list_multi_site_effect_comparison_reports"] = list_multi_site_effect_comparison_reports

    globals()["classify_log_anomalies"] = _ops_feature_hub_compat.classify_log_anomalies
    globals()["link_runtime_guard_alerts"] = _ops_feature_hub_compat.link_runtime_guard_alerts

    from yolov8.utils.ops_model_rollback import (
        approve_model_rollback_approval,
        execute_model_rollback_approval,
        export_model_rollback_audit_report,
        list_model_rollback_approvals,
        refresh_model_rollback_approval_statuses,
        reject_model_rollback_approval,
        rollback_latest_gray_release,
    )
    for name in (
        "approve_model_rollback_approval",
        "execute_model_rollback_approval",
        "export_model_rollback_audit_report",
        "list_model_rollback_approvals",
        "refresh_model_rollback_approval_statuses",
        "reject_model_rollback_approval",
        "rollback_latest_gray_release",
    ):
        globals()[name] = locals()[name]


from yolov8.utils.ops_feature_hub_exports import HUB_EXPORTS


__all__ = list(HUB_EXPORTS)
