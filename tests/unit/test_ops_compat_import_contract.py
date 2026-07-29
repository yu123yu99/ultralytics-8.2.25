import ast
import json
from importlib import import_module
from pathlib import Path

import pytest


LEDGER_SHARED_MODULE = "yolov8.governance.ops_governance_ledger_shared"
LEDGER_SYNC_MODULE = "yolov8.governance.ops_governance_ledger_sync"
LEDGER_HEALTH_MODULE = "yolov8.governance.ops_governance_ledger_health"
LEDGER_SEARCH_MODULE = "yolov8.governance.ops_governance_ledger_search"
LEDGER_BACKUP_MODULE = "yolov8.governance.ops_governance_ledger_backup"

DYNAMIC_FACADE_EXPORTS = {
    "yolov8.governance.ops_governance": (
        "yolov8.governance.ops_governance_exports",
        "GOVERNANCE_EXPORTS",
    ),
    "yolov8.utils.ops_feature_hub": (
        "yolov8.utils.ops_feature_hub_exports",
        "HUB_EXPORTS",
    ),
    "yolov8.utils.ops_feature_hub_compat": (
        "yolov8.utils.ops_feature_hub_compat_exports",
        "COMPAT_EXPORTS",
    ),
}

LEDGER_EXPORT_MODULES = {
    "_hub": LEDGER_SHARED_MODULE,
    "_ops_search_text_variants": LEDGER_SHARED_MODULE,
    "_sync_ops_center_sqlite_ledger_impl": LEDGER_SYNC_MODULE,
    "_list_ops_ledger_sync_metrics_impl": LEDGER_SYNC_MODULE,
    "_list_ops_ledger_slow_queries_impl": LEDGER_SYNC_MODULE,
    "_list_ops_center_sqlite_ledger_snapshots_impl": LEDGER_SYNC_MODULE,
    "_get_ops_ledger_auto_sync_state_impl": LEDGER_SYNC_MODULE,
    "_set_ops_ledger_auto_sync_state_impl": LEDGER_SYNC_MODULE,
    "_update_ops_ledger_auto_sync_after_snapshot_impl": LEDGER_SYNC_MODULE,
    "_run_ops_ledger_incremental_sync_impl": LEDGER_SYNC_MODULE,
    "_run_due_ops_ledger_auto_sync_impl": LEDGER_SYNC_MODULE,
    "_analyze_ops_ledger_index_health_impl": LEDGER_HEALTH_MODULE,
    "_list_ops_ledger_index_health_advices_impl": LEDGER_HEALTH_MODULE,
    "_search_ops_center_ledger_impl": LEDGER_SEARCH_MODULE,
    "_export_ops_center_search_results_impl": LEDGER_SEARCH_MODULE,
    "_apply_ops_search_template_impl": LEDGER_SEARCH_MODULE,
    "_delete_ops_search_template_impl": LEDGER_SEARCH_MODULE,
    "_list_ops_governance_search_exports_impl": LEDGER_SEARCH_MODULE,
    "_save_ops_search_template_impl": LEDGER_SEARCH_MODULE,
    "_list_ops_search_templates_impl": LEDGER_SEARCH_MODULE,
    "_backup_ops_ledger_module_impl": LEDGER_BACKUP_MODULE,
    "_restore_ops_ledger_module_backup_impl": LEDGER_BACKUP_MODULE,
    "_list_ops_ledger_module_backups_impl": LEDGER_BACKUP_MODULE,
}

PATH_CONSTANTS = {
    "_ops_inbox_path": "_OPS_INBOX_FILE",
    "_ops_periodic_report_path": "_OPS_PERIODIC_REPORT_FILE",
    "_ops_storage_tiering_path": "_OPS_STORAGE_TIERING_FILE",
    "_ops_storage_policy_path": "_OPS_STORAGE_POLICY_FILE",
    "_ops_storage_restore_path": "_OPS_STORAGE_RESTORE_FILE",
    "_ops_storage_active_manifest_path": "_OPS_STORAGE_ACTIVE_MANIFEST_FILE",
    "_ops_ledger_db_path": "_OPS_LEDGER_DB_FILE",
    "_ops_governance_path": "_OPS_GOVERNANCE_FILE",
    "_ops_policy_orchestration_path": "_OPS_POLICY_ORCHESTRATION_FILE",
    "_multi_site_effect_compare_path": "_MULTI_SITE_EFFECT_COMPARE_FILE",
    "_ops_periodic_schedule_path": "_OPS_PERIODIC_SCHEDULE_FILE",
    "_camera_policy_path": "_CAMERA_POLICY_FILE",
    "_gui_localization_report_index_path": "_GUI_LOCALIZATION_REPORT_FILE",
    "_alert_simulation_report_index_path": "_ALERT_SIMULATION_REPORT_FILE",
    "_camera_health_index_path": "_CAMERA_HEALTH_FILE",
    "_field_acceptance_index_path": "_FIELD_ACCEPTANCE_FILE",
    "_gui_localization_fix_index_path": "_GUI_LOCALIZATION_FIX_FILE",
    "_gui_localization_inventory_path": "_GUI_LOCALIZATION_INVENTORY_FILE",
    "_gate_check_index_path": "_GATE_CHECK_FILE",
    "_runtime_guard_event_path": "_RUNTIME_GUARD_EVENT_FILE",
    "_correlation_report_index_path": "_OPS_CORRELATION_FILE",
    "_field_inspection_task_path": "_FIELD_INSPECTION_TASK_FILE",
    "_log_anomaly_report_index_path": "_LOG_ANOMALY_FILE",
    "_offline_diagnostic_index_path": "_OFFLINE_DIAGNOSTIC_FILE",
    "_protected_diagnostic_index_path": "_PROTECTED_DIAGNOSTIC_FILE",
    "_model_release_observation_path": "_MODEL_RELEASE_OBSERVATION_FILE",
    "_model_release_observation_schedule_path": (
        "_MODEL_RELEASE_OBSERVATION_SCHEDULE_FILE"
    ),
    "_model_release_risk_path": "_MODEL_RELEASE_RISK_FILE",
    "_remote_assistance_path": "_REMOTE_ASSISTANCE_FILE",
    "_production_duty_report_path": "_PRODUCTION_DUTY_REPORT_FILE",
    "_diagnostic_share_audit_path": "_DIAGNOSTIC_SHARE_AUDIT_FILE",
    "_multi_site_registry_path": "_MULTI_SITE_REGISTRY_FILE",
    "_multi_site_overview_path": "_MULTI_SITE_OVERVIEW_FILE",
    "_multi_site_sync_path": "_MULTI_SITE_SYNC_FILE",
    "_multi_site_batch_task_path": "_MULTI_SITE_BATCH_TASK_FILE",
    "_multi_site_batch_schedule_path": "_MULTI_SITE_BATCH_SCHEDULE_FILE",
    "_multi_site_batch_queue_path": "_MULTI_SITE_BATCH_QUEUE_FILE",
    "_multi_site_batch_report_path": "_MULTI_SITE_BATCH_REPORT_FILE",
    "_multi_site_health_snapshot_path": "_MULTI_SITE_HEALTH_SNAPSHOT_FILE",
    "_multi_site_health_prediction_path": "_MULTI_SITE_HEALTH_PREDICTION_FILE",
    "_multi_site_health_prediction_followup_path": (
        "_MULTI_SITE_HEALTH_PREDICTION_EVENT_FILE"
    ),
    "_multi_site_topology_path": "_MULTI_SITE_TOPOLOGY_FILE",
    "_model_rollback_approval_path": "_MODEL_ROLLBACK_APPROVAL_FILE",
    "_model_rollback_audit_path": "_MODEL_ROLLBACK_AUDIT_FILE",
    "_remote_assistance_sla_path": "_REMOTE_ASSISTANCE_SLA_FILE",
}


@pytest.mark.parametrize(
    ("facade_module_name", "exports_module_name", "exports_name"),
    [
        (facade_module_name, *export_contract)
        for facade_module_name, export_contract in DYNAMIC_FACADE_EXPORTS.items()
    ],
)
def test_dynamic_facade_exports_are_complete_and_authoritative(
    facade_module_name,
    exports_module_name,
    exports_name,
):
    facade = import_module(facade_module_name)
    declared_exports = list(getattr(import_module(exports_module_name), exports_name))

    assert facade.__all__ == declared_exports
    assert len(declared_exports) == len(set(declared_exports))
    assert all(hasattr(facade, name) for name in declared_exports)


def test_all_lazy_compatibility_delegates_resolve_to_real_attributes():
    delegates = import_module("yolov8.utils.ops_feature_hub_compat_delegates")
    missing: dict[str, list[str]] = {}

    for module_name, names in delegates._DELEGATE_GROUPS.items():
        module = import_module(f"yolov8.utils.{module_name}")
        absent = [name for name in names if not hasattr(module, name)]
        if absent:
            missing[module_name] = absent

    assert missing == {}


def test_lazy_compatibility_delegates_do_not_target_compatibility_wrappers():
    delegates = import_module("yolov8.utils.ops_feature_hub_compat_delegates")
    recursive: dict[str, list[str]] = {}

    for module_name, names in delegates._DELEGATE_GROUPS.items():
        module = import_module(f"yolov8.utils.{module_name}")
        self_delegates = [
            name
            for name in names
            if getattr(getattr(module, name), "__module__", "")
            == delegates.__name__
        ]
        if self_delegates:
            recursive[module_name] = self_delegates

    assert recursive == {}


def test_feature_hub_exposes_authoritative_inbox_sync_helper():
    hub = import_module("yolov8.utils.ops_feature_hub")
    inbox_sync = import_module("yolov8.utils.ops_feature_hub_inbox_sync")

    assert hub._sync_ops_message_inbox_base is inbox_sync._sync_ops_message_inbox_base


def test_feature_hub_exposes_authoritative_asset_lifecycle_helper():
    hub = import_module("yolov8.utils.ops_feature_hub")
    asset_lifecycle = import_module("yolov8.utils.ops_feature_hub_asset_lifecycle")

    assert (
        hub._build_ops_asset_lifecycle_records_core
        is asset_lifecycle._build_ops_asset_lifecycle_records_core
    )


def test_split_ops_compatibility_names_are_available_at_runtime():
    utils_dir = Path(import_module("yolov8.utils").__file__).parent
    missing: dict[str, list[str]] = {}

    for module_path in utils_dir.glob("ops_*.py"):
        tree = ast.parse(module_path.read_text(encoding="utf-8-sig"))
        compat_names = None
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            if any(
                isinstance(target, ast.Name) and target.id == "_COMPAT_NAMES"
                for target in node.targets
            ):
                compat_names = ast.literal_eval(node.value)
        if compat_names is None:
            continue

        module_name = f"yolov8.utils.{module_path.stem}"
        module = import_module(module_name)
        absent = [name for name in compat_names if not hasattr(module, name)]
        if absent:
            missing[module_name] = absent

    assert missing == {}


def test_governance_ledger_exports_authoritative_implementations():
    ledger = import_module("yolov8.governance.ops_governance_ledger")

    assert set(ledger.__all__) == {
        *LEDGER_EXPORT_MODULES,
        "_verify_ops_ledger_integrity_impl",
    }
    for name, module_name in LEDGER_EXPORT_MODULES.items():
        assert getattr(ledger, name) is getattr(import_module(module_name), name)
    assert " import *" not in Path(ledger.__file__).read_text(encoding="utf-8")


@pytest.mark.parametrize(("function_name", "constant_name"), PATH_CONSTANTS.items())
def test_compat_path_helper_uses_authoritative_filename(
    tmp_path, function_name, constant_name
):
    paths = import_module("yolov8.utils.ops_feature_hub_compat_paths")
    constants = import_module("yolov8.utils.ops_feature_hub_constants")

    expected = tmp_path / "runs" / "ops_center" / getattr(constants, constant_name)
    assert getattr(paths, function_name)(tmp_path) == expected


def test_compat_path_exports_are_complete_and_explicit():
    paths = import_module("yolov8.utils.ops_feature_hub_compat_paths")

    assert set(paths.__all__) == {"_ops_center_dir", *PATH_CONSTANTS}
    assert " import *" not in Path(paths.__file__).read_text(encoding="utf-8")


def test_compat_state_marks_data_write_pending_and_skips_governance_file(tmp_path):
    constants = import_module("yolov8.utils.ops_feature_hub_constants")
    state = import_module("yolov8.utils.ops_feature_hub_compat_state")
    ops_dir = tmp_path / "runs" / "ops_center"
    ops_dir.mkdir(parents=True)
    data_path = ops_dir / "camera_health_records.json"
    governance_path = ops_dir / constants._OPS_GOVERNANCE_FILE

    state._mark_ops_ledger_sync_pending_for_path(data_path, reason="contract-test")
    payload = json.loads(governance_path.read_text(encoding="utf-8"))
    assert payload["ledger_auto_sync"]["pending_reason"].startswith("contract-test")
    before = governance_path.read_text(encoding="utf-8")
    state._mark_ops_ledger_sync_pending_for_path(governance_path, reason="must-skip")
    assert governance_path.read_text(encoding="utf-8") == before
    assert " import *" not in Path(state.__file__).read_text(encoding="utf-8")


def test_capacity_forecast_compat_alias_keeps_delegate_identity():
    compat = import_module("yolov8.utils.ops_feature_hub_compat")
    delegates = import_module("yolov8.utils.ops_feature_hub_compat_delegates")

    assert (
        compat.generate_ops_capacity_forecast
        is delegates.generate_ops_capacity_forecast
    )
    assert (
        compat.generate_ops_storage_capacity_forecast
        is delegates.generate_ops_capacity_forecast
    )
