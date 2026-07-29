import ast
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TARGET_MODULES = {
    "ops_feature_hub": PROJECT_ROOT / "yolov8" / "utils" / "ops_feature_hub.py",
    "ops_policy": PROJECT_ROOT / "yolov8" / "utils" / "ops_policy.py",
    "ops_policy_visual": PROJECT_ROOT / "yolov8" / "utils" / "ops_policy_visual.py",
    "ops_policy_metrics": PROJECT_ROOT / "yolov8" / "utils" / "ops_policy_metrics.py",
    "ops_policy_reporting": PROJECT_ROOT
    / "yolov8"
    / "utils"
    / "ops_policy_reporting.py",
    "ops_policy_storage": PROJECT_ROOT / "yolov8" / "utils" / "ops_policy_storage.py",
    "ops_policy_runtime": PROJECT_ROOT / "yolov8" / "utils" / "ops_policy_runtime.py",
    "ops_governance": PROJECT_ROOT / "yolov8" / "governance" / "ops_governance.py",
    "ops_governance_acceptance": PROJECT_ROOT
    / "yolov8"
    / "governance"
    / "ops_governance_acceptance.py",
    "ops_governance_delivery": PROJECT_ROOT
    / "yolov8"
    / "governance"
    / "ops_governance_delivery.py",
    "ops_governance_field_delivery": PROJECT_ROOT
    / "yolov8"
    / "governance"
    / "ops_governance_field_delivery.py",
    "ops_governance_runtime": PROJECT_ROOT
    / "yolov8"
    / "governance"
    / "ops_governance_runtime.py",
    "ops_governance_site_merge": PROJECT_ROOT
    / "yolov8"
    / "governance"
    / "ops_governance_site_merge.py",
    "ops_governance_closed_loop": PROJECT_ROOT
    / "yolov8"
    / "governance"
    / "ops_governance_closed_loop.py",
    "ops_governance_storage": PROJECT_ROOT
    / "yolov8"
    / "governance"
    / "ops_governance_storage.py",
    "ops_asset": PROJECT_ROOT / "yolov8" / "utils" / "ops_asset.py",
    "ops_asset_ab": PROJECT_ROOT / "yolov8" / "utils" / "ops_asset_ab.py",
    "ops_asset_ab_records": PROJECT_ROOT
    / "yolov8"
    / "utils"
    / "ops_asset_ab_records.py",
    "ops_inbox": PROJECT_ROOT / "yolov8" / "utils" / "ops_inbox.py",
}

KNOWN_HUB_COMPAT_DUPLICATES = {
    "_filter_alert_simulation_frames",
    "build_dataset_quality_leaderboard_text",
    "build_dataset_version_diff_text",
    "build_production_review_timeline",
    "create_field_delivery_package",
    "enqueue_resource_guard_task",
    "evaluate_camera_health_and_degrade",
    "export_active_learning_manifest",
    "export_production_review_report",
    "generate_validation_report_bundle",
    "normalize_active_learning_status",
    "push_alert_replay_false_positive_samples",
    "recommend_model_for_dataset",
    "record_active_learning_sample",
    "run_alert_rule_replay_simulation",
    "save_alert_replay_report_ticket",
    "summarize_active_learning_status",
    "update_dataset_governance_task",
}


def _duplicate_top_level_names(path: Path) -> dict[str, int]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names = [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    counter = Counter(names)
    return {name: count for name, count in counter.items() if count > 1}


def test_ops_modules_have_no_duplicate_top_level_definitions():
    hits: dict[str, dict[str, int]] = {}

    for module_name, path in TARGET_MODULES.items():
        duplicates = _duplicate_top_level_names(path)
        if module_name == "ops_feature_hub" and duplicates:
            unexpected = {
                name: count
                for name, count in duplicates.items()
                if name not in KNOWN_HUB_COMPAT_DUPLICATES or count != 2
            }
            if unexpected:
                hits[module_name] = unexpected
            continue
        if duplicates:
            hits[module_name] = duplicates

    assert hits == {}


def test_ops_policy_runtime_helpers_moved_out_of_main_module():
    policy_tree = ast.parse(
        TARGET_MODULES["ops_policy"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_policy"]),
    )
    runtime_tree = ast.parse(
        TARGET_MODULES["ops_policy_runtime"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_policy_runtime"]),
    )
    policy_names = {
        node.name
        for node in policy_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    runtime_names = {
        node.name
        for node in runtime_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    moved_helpers = {
        "_resolve_policy_callable",
        "_sync_ops_policy_inbox",
        "_list_policy_inbox_messages",
        "_list_policy_registry_sites",
        "_collect_ops_policy_signals",
        "_match_ops_policy_rule",
        "_execute_ops_policy_actions",
    }

    assert moved_helpers.issubset(runtime_names)
    assert moved_helpers.isdisjoint(policy_names)


def test_ops_policy_metrics_helpers_moved_out_of_main_module():
    policy_tree = ast.parse(
        TARGET_MODULES["ops_policy"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_policy"]),
    )
    metrics_tree = ast.parse(
        TARGET_MODULES["ops_policy_metrics"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_policy_metrics"]),
    )
    policy_names = {
        node.name
        for node in policy_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    metrics_names = {
        node.name
        for node in metrics_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    moved_helpers = {
        "_estimate_ops_policy_action_manual_minutes",
        "_ops_policy_action_metrics",
        "_ops_policy_estimated_risk_reduction",
        "_next_ops_policy_digest_schedule_run",
    }

    assert moved_helpers.issubset(metrics_names)
    assert moved_helpers.isdisjoint(policy_names)


def test_ops_policy_reporting_helpers_moved_out_of_main_module():
    policy_tree = ast.parse(
        TARGET_MODULES["ops_policy"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_policy"]),
    )
    reporting_tree = ast.parse(
        TARGET_MODULES["ops_policy_reporting"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_policy_reporting"]),
    )
    policy_names = {
        node.name
        for node in policy_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    reporting_names = {
        node.name
        for node in reporting_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    moved_helpers = {
        "_find_ops_policy_digest_delivery_template",
        "_build_ops_policy_digest_inbox_payloads",
        "_write_ops_policy_approval_report",
    }

    assert moved_helpers.issubset(reporting_names)
    assert moved_helpers.isdisjoint(policy_names)


def test_ops_policy_storage_helpers_moved_out_of_main_module():
    policy_tree = ast.parse(
        TARGET_MODULES["ops_policy"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_policy"]),
    )
    storage_tree = ast.parse(
        TARGET_MODULES["ops_policy_storage"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_policy_storage"]),
    )
    policy_names = {
        node.name
        for node in policy_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    storage_names = {
        node.name
        for node in storage_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    moved_helpers = {
        "_policy_path",
        "_read_policy_rows",
        "_write_policy_rows",
        "_list_policy_records",
        "_run_ops_policy_orchestration_entry",
        "_recent_ops_policy_cooldown_hit",
        "_clear_ops_policy_sync_pause_marker",
        "_record_ops_policy_rollback",
    }

    assert moved_helpers.issubset(storage_names)
    assert moved_helpers.isdisjoint(policy_names)


def test_ops_governance_closed_loop_helpers_moved_out_of_main_module():
    governance_tree = ast.parse(
        TARGET_MODULES["ops_governance"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_governance"]),
    )
    closed_loop_tree = ast.parse(
        TARGET_MODULES["ops_governance_closed_loop"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_governance_closed_loop"]),
    )
    governance_names = {
        node.name
        for node in governance_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    closed_loop_names = {
        node.name
        for node in closed_loop_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    moved_helpers = {
        "_list_ops_correlation_reports_impl",
        "_build_model_data_runtime_correlation_report_impl",
        "_build_ops_closed_loop_timeline_impl",
    }

    assert moved_helpers.issubset(closed_loop_names)
    assert moved_helpers.isdisjoint(governance_names)


def test_ops_governance_storage_helpers_moved_out_of_main_module():
    governance_tree = ast.parse(
        TARGET_MODULES["ops_governance"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_governance"]),
    )
    storage_tree = ast.parse(
        TARGET_MODULES["ops_governance_storage"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_governance_storage"]),
    )
    governance_names = {
        node.name
        for node in governance_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    storage_names = {
        node.name
        for node in storage_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    moved_helpers = {
        "_default_ops_center_storage_policy_impl",
        "_get_ops_center_storage_policy_impl",
        "_set_ops_center_storage_policy_impl",
        "_write_ops_storage_active_manifest_impl",
        "_run_ops_center_storage_tiering_impl",
        "_list_ops_center_storage_tiering_records_impl",
        "_run_ops_center_history_cleanup_impl",
        "_restore_ops_center_archive_bundle_impl",
        "_list_ops_center_storage_restore_records_impl",
        "_record_ops_ledger_slow_query_impl",
        "_list_ops_ledger_index_repairs_impl",
    }

    assert moved_helpers.issubset(storage_names)
    assert moved_helpers.isdisjoint(governance_names)


def test_ops_governance_runtime_helpers_moved_out_of_main_module():
    governance_tree = ast.parse(
        TARGET_MODULES["ops_governance"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_governance"]),
    )
    runtime_tree = ast.parse(
        TARGET_MODULES["ops_governance_runtime"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_governance_runtime"]),
    )
    governance_names = {
        node.name
        for node in governance_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    runtime_names = {
        node.name
        for node in runtime_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    moved_helpers = {
        "_stability_path",
        "_stability_sample_path",
        "_stability_report_index_path",
        "_camera_health_report_index_path",
        "_collect_stability_metrics",
        "_period_bounds",
        "_build_alert_top_categories",
        "_build_abnormal_camera_rank",
        "_build_release_timeline",
    }

    assert moved_helpers.issubset(runtime_names)
    assert moved_helpers.isdisjoint(governance_names)


def test_ops_governance_field_delivery_helpers_moved_out_of_hub():
    hub_tree = ast.parse(
        TARGET_MODULES["ops_feature_hub"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_feature_hub"]),
    )
    field_delivery_tree = ast.parse(
        TARGET_MODULES["ops_governance_field_delivery"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_governance_field_delivery"]),
    )
    hub_names = {
        node.name
        for node in hub_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    field_delivery_names = {
        node.name
        for node in field_delivery_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    moved_helpers = {
        "create_field_delivery_package",
        "resolve_latest_field_delivery_package",
    }

    assert moved_helpers.issubset(field_delivery_names)
    assert moved_helpers.isdisjoint(hub_names)


def test_ops_policy_visual_flow_helper_stays_out_of_main_policy_module():
    policy_tree = ast.parse(
        TARGET_MODULES["ops_policy"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_policy"]),
    )
    visual_tree = ast.parse(
        TARGET_MODULES["ops_policy_visual"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_policy_visual"]),
    )
    policy_names = {
        node.name
        for node in policy_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    visual_names = {
        node.name
        for node in visual_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    moved_helpers = {
        "OpsPolicyFlowNode",
        "OpsPolicyFlowEdge",
        "OpsPolicyFlowSnapshot",
        "build_ops_policy_flow_snapshot",
    }

    assert moved_helpers.issubset(visual_names)
    assert moved_helpers.isdisjoint(policy_names)


def test_ops_asset_ab_helpers_stay_out_of_main_asset_module():
    asset_tree = ast.parse(
        TARGET_MODULES["ops_asset"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_asset"]),
    )
    ab_tree = ast.parse(
        TARGET_MODULES["ops_asset_ab"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_asset_ab"]),
    )
    records_tree = ast.parse(
        TARGET_MODULES["ops_asset_ab_records"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_asset_ab_records"]),
    )
    asset_names = {
        node.name
        for node in asset_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    ab_names = {
        node.name
        for node in ab_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    record_names = {
        node.name
        for node in records_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    moved_helpers = {
        "create_model_ab_experiment",
        "list_model_ab_experiments",
        "mark_model_ab_experiment_applied",
    }

    assert moved_helpers.issubset(ab_names)
    assert moved_helpers.isdisjoint(asset_names)
    assert "ModelABExperimentRecord" in record_names
    assert "ModelABExperimentRecord" not in ab_names | asset_names

    from yolov8.utils.ops_asset_ab import ModelABExperimentRecord as facade_record
    from yolov8.utils.ops_asset_ab_records import (
        ModelABExperimentRecord as records_record,
    )

    assert facade_record is records_record


def test_ops_governance_site_merge_helpers_stay_out_of_main_governance_module():
    governance_tree = ast.parse(
        TARGET_MODULES["ops_governance"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_governance"]),
    )
    merge_tree = ast.parse(
        TARGET_MODULES["ops_governance_site_merge"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_governance_site_merge"]),
    )
    governance_names = {
        node.name
        for node in governance_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    merge_names = {
        node.name
        for node in merge_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    moved_helpers = {
        "OpsSiteBaselineTemplateRecord",
        "OpsSiteThreeWayDiffRecord",
        "save_multi_site_baseline_template",
        "list_multi_site_baseline_templates",
        "build_multi_site_three_way_diff",
        "list_multi_site_three_way_diffs",
        "apply_multi_site_three_way_merge",
    }

    assert moved_helpers.issubset(merge_names)
    assert moved_helpers.isdisjoint(governance_names)


def test_ops_governance_acceptance_helpers_moved_out_of_hub():
    hub_tree = ast.parse(
        TARGET_MODULES["ops_feature_hub"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_feature_hub"]),
    )
    acceptance_tree = ast.parse(
        TARGET_MODULES["ops_governance_acceptance"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_governance_acceptance"]),
    )
    hub_names = {
        node.name
        for node in hub_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    acceptance_names = {
        node.name
        for node in acceptance_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    moved_helpers = {
        "_is_allowed_gui_english_term",
        "_is_probably_style_or_internal_text",
        "_contains_chinese",
        "_iter_gui_string_literals",
        "_iter_gui_source_files",
        "_relative_gui_file_path",
        "_load_gui_localization_inventory",
        "_suggest_gui_localization_text",
        "_apply_gui_fix_entries_to_file",
        "list_new_gui_localization_files",
        "run_gui_localization_audit",
        "build_gui_localization_fix_candidates",
        "list_gui_localization_fix_candidates",
        "apply_gui_localization_fix_candidates",
        "export_field_acceptance_report",
        "list_field_acceptance_reports",
        "build_field_acceptance_report_preview",
        "update_field_acceptance_report",
        "archive_field_acceptance_report",
        "query_field_acceptance_reports",
    }

    assert moved_helpers.issubset(acceptance_names)
    assert moved_helpers.isdisjoint(hub_names)


def test_ops_governance_delivery_helpers_moved_out_of_hub():
    hub_tree = ast.parse(
        TARGET_MODULES["ops_feature_hub"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_feature_hub"]),
    )
    delivery_tree = ast.parse(
        TARGET_MODULES["ops_governance_delivery"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_governance_delivery"]),
    )
    hub_names = {
        node.name
        for node in hub_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    delivery_names = {
        node.name
        for node in delivery_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    moved_helpers = {
        "_camera_health_bucket_label",
        "_field_acceptance_score_path",
        "build_camera_health_history_view",
        "export_camera_health_history_view",
        "export_production_audit_report",
        "generate_field_acceptance_score_report",
        "list_field_acceptance_score_reports",
        "update_field_acceptance_score_report",
        "archive_field_acceptance_score_report",
        "export_field_acceptance_score_bundle",
    }

    assert moved_helpers.issubset(delivery_names)
    assert moved_helpers.isdisjoint(hub_names)


def test_ops_governance_runtime_helpers_moved_out_of_hub():
    hub_tree = ast.parse(
        TARGET_MODULES["ops_feature_hub"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_feature_hub"]),
    )
    runtime_tree = ast.parse(
        TARGET_MODULES["ops_governance_runtime"].read_text(encoding="utf-8"),
        filename=str(TARGET_MODULES["ops_governance_runtime"]),
    )
    hub_names = {
        node.name
        for node in hub_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    runtime_names = {
        node.name
        for node in runtime_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    moved_helpers = {
        "_stability_path",
        "_stability_sample_path",
        "_stability_report_index_path",
        "_camera_health_report_index_path",
        "_collect_stability_metrics",
        "_period_bounds",
        "record_stability_sample",
        "list_stability_samples",
        "generate_stability_period_report",
        "list_stability_period_reports",
        "run_stability_inspection",
        "list_stability_inspections",
        "generate_camera_health_period_report",
        "list_camera_health_period_reports",
        "build_camera_health_history_preview",
        "_build_alert_top_categories",
        "_build_abnormal_camera_rank",
        "_build_release_timeline",
        "build_production_dashboard_snapshot",
    }

    assert moved_helpers.issubset(runtime_names)
    assert moved_helpers.isdisjoint(hub_names)
