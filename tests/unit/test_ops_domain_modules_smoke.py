import importlib

import yolov8.utils as utils
from yolov8.utils import ops_feature_hub as hub


DOMAIN_MODULES = (
    "ops_policy",
    "ops_governance",
    "ops_asset",
    "ops_inbox",
)

HELPER_MODULES = (
    "ops_feature_hub_records",
    "ops_feature_hub_records_core",
    "ops_feature_hub_records_multisite",
    "ops_feature_hub_records_runtime",
    "ops_feature_hub_records_governance",
    "ops_feature_hub_records_policy",
    "ops_feature_hub_extra_records",
    "ops_feature_hub_exports",
    "ops_feature_hub_model_recommendation",
    "ops_feature_hub_payloads",
    "ops_feature_hub_asset_lifecycle",
    "ops_feature_hub_inbox_sync",
    "ops_feature_hub_multisite_facade",
    "ops_feature_hub_release_risk",
    "ops_report_writers",
    "ops_camera_policy_runtime",
    "ops_field_upgrade_assistant",
    "ops_resource_guard",
    "ops_camera_resource_runtime",
    "ops_resource_queue",
    "ops_feature_hub_compat_common",
    "ops_feature_hub_compat_paths",
    "ops_feature_hub_compat_state",
    "ops_feature_hub_compat_core",
    "ops_feature_hub_compat_delegates",
    "ops_feature_hub_compat_helpers",
    "ops_feature_hub_compat_asset",
    "ops_feature_hub_compat_exports",
    "ops_feature_hub_delegate_groups_core",
    "ops_feature_hub_delegate_groups_policy",
    "ops_feature_hub_delegate_groups_governance",
    "ops_feature_hub_delegate_groups_multisite",
    "ops_feature_hub_delegate_groups_runtime",
    "ops_policy_orchestration",
    "ops_policy_digest",
    "ops_policy_delivery",
    "ops_policy_approval",
    "ops_policy_visual",
    "ops_governance_exports",
    "ops_governance_config",
    "ops_governance_config_impact",
    "ops_governance_cold_restore",
    "ops_governance_ledger",
    "ops_governance_ledger_shared",
    "ops_governance_ledger_sync",
    "ops_governance_ledger_health",
    "ops_governance_ledger_search",
    "ops_governance_ledger_backup",
    "ops_governance_quick_fix",
    "ops_governance_dashboard",
    "ops_governance_inspection",
    "ops_governance_knowledge",
    "ops_governance_periodic",
    "ops_governance_acceptance",
    "ops_governance_delivery",
    "ops_governance_field_delivery",
    "ops_governance_runtime",
    "ops_governance_site_merge",
    "ops_governance_followups",
    "ops_governance_facade_ledger",
    "ops_governance_facade_config",
    "ops_governance_facade_ops",
    "ops_governance_facade_knowledge",
    "ops_governance_facade_periodic",
    "ops_governance_facade_storage",
    "ops_release_review",
    "ops_multi_site_effect",
    "ops_multi_site_batch_shared",
    "ops_multi_site_batch_schedule",
    "ops_multi_site_batch_queue",
    "ops_multi_site_batch_execution",
    "ops_multi_site_batch_report",
    "ops_dataset_augmentation",
    "ops_asset_ab",
    "yolo_modern_smoke",
    "yolo_ppyoloe_smoke",
    "yolo_ppyoloe_export_smoke",
    "yolo_nas_smoke",
    "yolo_ecosystem_detect_smoke",
    "yolo_ecosystem_capability_smoke",
    "yolo_ecosystem_runtime_constants",
    "yolo_ecosystem_runtime_darknet",
    "yolo_ecosystem_runtime_install_helpers",
    "yolo_ecosystem_runtime_patches",
    "yolo_ecosystem_runtime_results",
    "yolo_ecosystem_bridge_adapter",
    "yolo_ecosystem_bridge_execution",
    "yolo_ecosystem_bridge_export_execution",
    "yolo_ecosystem_bridge_prediction_execution",
    "yolo_ecosystem_bridge_results",
    "yolo_ecosystem_bridge_common",
    "yolo_ecosystem_bridge_predict",
    "yolo_ecosystem_bridge_training_facade",
    "yolo_ecosystem_bridge_prediction_facade",
    "yolo_ecosystem_bridge_export_facade",
    "yolo_family_adapter_common",
    "yolo_family_adapter_metrics",
    "yolo_family_adapter_support",
    "yolo_family_adapter_extensions",
    "yolo_support_report",
    "yolo_legacy_export_smoke",
    "yolo_legacy_track_smoke",
    "yolo10_smoke",
    "yolo12_smoke",
    "yolo26_smoke",
)


def test_utils_lazy_exports_ops_domain_modules():
    for module_name in DOMAIN_MODULES:
        module = getattr(utils, module_name)
        imported = importlib.import_module(f"yolov8.utils.{module_name}")
        print(f"\nDEBUG for {module_name}:")
        print("module:", module, "id:", id(module))
        print("imported:", imported, "id:", id(imported))
        import sys
        print("sys.modules[utils.xxx]:", sys.modules.get(f"yolov8.utils.{module_name}"), "id:", id(sys.modules.get(f"yolov8.utils.{module_name}")))
        print("sys.modules[gov.xxx]:", sys.modules.get(f"yolov8.governance.{module_name}"), "id:", id(sys.modules.get(f"yolov8.governance.{module_name}")))
        assert module is imported


def test_utils_lazy_exports_ops_helper_modules():
    for module_name in HELPER_MODULES:
        module = getattr(utils, module_name)
        assert module is importlib.import_module(f"yolov8.utils.{module_name}")


def test_ops_feature_hub_compat_imports_without_followup_cycle():
    compat = importlib.import_module("yolov8.utils.ops_feature_hub_compat")

    assert compat._ops_center_dir().name == "ops_center"
    assert compat._GUI_ALLOWED_TECH_TERMS


def test_ops_feature_hub_compat_delegates_export_expected_entrypoints():
    delegates = importlib.import_module("yolov8.utils.ops_feature_hub_compat_delegates")

    assert len(delegates.__all__) == len(set(delegates.__all__))
    for name in (
        "create_alert_ticket",
        "run_ops_policy_orchestration",
        "sync_ops_center_sqlite_ledger",
        "_replace_and_count",
    ):
        assert name in delegates.__all__


def test_ops_domain_modules_reexport_hub_symbols():
    for module_name in DOMAIN_MODULES:
        module = importlib.import_module(f"yolov8.utils.{module_name}")
        assert module.__all__
        assert len(module.__all__) == len(set(module.__all__))
        for export_name in module.__all__:
            assert getattr(module, export_name) is getattr(hub, export_name)


def test_hub_asset_and_inbox_entrypoints_now_come_from_domain_modules():
    assert hub.build_ops_asset_lifecycle_snapshot.__module__ == "yolov8.utils.ops_asset"
    assert hub.list_ops_asset_lifecycle_records.__module__ == "yolov8.utils.ops_asset"
    assert hub.sync_ops_message_inbox.__module__ == "yolov8.utils.ops_inbox"
    assert hub.convert_ops_inbox_message_to_ticket.__module__ == "yolov8.utils.ops_inbox"
    assert hub.sync_ops_center_sqlite_ledger.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_center_sqlite_ledger_snapshots.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_ledger_sync_metrics.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_ledger_slow_queries.__module__ == "yolov8.governance.ops_governance"
    assert hub.get_ops_ledger_auto_sync_state.__module__ == "yolov8.governance.ops_governance"
    assert hub.set_ops_ledger_auto_sync_state.__module__ == "yolov8.governance.ops_governance"
    assert hub.run_ops_ledger_incremental_sync.__module__ == "yolov8.governance.ops_governance"
    assert hub.run_due_ops_ledger_auto_sync.__module__ == "yolov8.governance.ops_governance"
    assert hub.analyze_ops_ledger_index_health.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_ledger_index_health_advices.__module__ == "yolov8.governance.ops_governance"
    assert hub.search_ops_center_ledger.__module__ == "yolov8.governance.ops_governance"
    assert hub.export_ops_center_search_results.__module__ == "yolov8.governance.ops_governance"
    assert hub.apply_ops_search_template.__module__ == "yolov8.governance.ops_governance"
    assert hub.delete_ops_search_template.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_governance_search_exports.__module__ == "yolov8.governance.ops_governance"
    assert hub.save_ops_search_template.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_search_templates.__module__ == "yolov8.governance.ops_governance"
    assert hub.backup_ops_ledger_module.__module__ == "yolov8.governance.ops_governance"
    assert hub.restore_ops_ledger_module_backup.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_ledger_module_backups.__module__ == "yolov8.governance.ops_governance"
    assert hub.estimate_ops_config_change_impact.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_config_impact_reports.__module__ == "yolov8.governance.ops_governance"
    assert hub.create_ops_config_change_approval_from_impact.__module__ == "yolov8.governance.ops_governance"
    assert hub.detect_ops_quick_fix_issues.__module__ == "yolov8.governance.ops_governance"
    assert hub.run_ops_quick_fix_center.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_quick_fix_runs.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_quick_fix_actions.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_quick_fix_action_records.__module__ == "yolov8.governance.ops_governance"
    assert hub.preview_ops_quick_fix_action.__module__ == "yolov8.governance.ops_governance"
    assert hub.execute_ops_quick_fix_action.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_config_change_approvals.__module__ == "yolov8.governance.ops_governance"
    assert hub.approve_ops_config_change_approval.__module__ == "yolov8.governance.ops_governance"
    assert hub.execute_ops_config_change_approval.__module__ == "yolov8.governance.ops_governance"
    assert hub.reject_ops_config_change_approval.__module__ == "yolov8.governance.ops_governance"
    assert hub.query_ops_config_change_approvals.__module__ == "yolov8.governance.ops_governance"
    assert hub.export_ops_config_change_approvals.__module__ == "yolov8.governance.ops_governance"
    assert hub.generate_ops_config_approval_sla_reminders.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_config_approval_sla_reminders.__module__ == "yolov8.governance.ops_governance"
    assert hub.preview_ops_center_cold_restore.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_center_cold_restore_previews.__module__ == "yolov8.governance.ops_governance"
    assert hub.execute_ops_center_cold_restore.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_center_cold_restore_records.__module__ == "yolov8.governance.ops_governance"
    assert hub.build_ops_governance_dashboard_snapshot.__module__ == "yolov8.governance.ops_governance"
    assert hub.export_ops_governance_report.__module__ == "yolov8.governance.ops_governance"
    assert hub.run_ops_center_monthly_compression.__module__ == "yolov8.governance.ops_governance"
    assert hub.get_ops_governance_inspection_schedule.__module__ == "yolov8.governance.ops_governance"
    assert hub.save_ops_governance_inspection_schedule.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_governance_inspection_runs.__module__ == "yolov8.governance.ops_governance"
    assert hub.run_ops_governance_inspection_once.__module__ == "yolov8.governance.ops_governance"
    assert hub.run_due_ops_governance_inspection.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_center_compression_records.__module__ == "yolov8.governance.ops_governance"
    assert hub.query_ops_center_cold_archive.__module__ == "yolov8.governance.ops_governance"
    assert hub.repair_ops_ledger_index_health.__module__ == "yolov8.governance.ops_governance"
    assert hub.build_ops_governance_trend_snapshot.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_governance_trend_snapshots.__module__ == "yolov8.governance.ops_governance"
    assert hub.preview_ops_governance_safety_action.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_governance_safety_previews.__module__ == "yolov8.governance.ops_governance"
    assert hub.execute_ops_governance_safety_action.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_governance_safety_executions.__module__ == "yolov8.governance.ops_governance"
    assert hub.refresh_ops_knowledge_base.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_knowledge_articles.__module__ == "yolov8.governance.ops_governance"
    assert hub.search_ops_knowledge_base.__module__ == "yolov8.governance.ops_governance"
    assert hub.resolve_ops_knowledge_for_issue.__module__ == "yolov8.governance.ops_governance"
    assert hub.build_ops_root_cause_graph.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_root_cause_graphs.__module__ == "yolov8.governance.ops_governance"
    assert hub.save_ops_report_subscription.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_report_subscriptions.__module__ == "yolov8.governance.ops_governance"
    assert hub.dispatch_ops_report_subscriptions.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_report_distributions.__module__ == "yolov8.governance.ops_governance"
    assert hub.generate_ops_capacity_forecast.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_capacity_forecasts.__module__ == "yolov8.governance.ops_governance"
    assert hub.run_ops_knowledge_auto_learning.__module__ == "yolov8.governance.ops_governance_followups"
    assert hub.save_ops_root_cause_investigation.__module__ == "yolov8.governance.ops_governance_followups"
    assert hub.list_ops_root_cause_investigations.__module__ == "yolov8.governance.ops_governance_followups"
    assert hub.review_ops_root_cause_investigation.__module__ == "yolov8.governance.ops_governance_followups"
    assert hub.list_ops_report_receipts.__module__ == "yolov8.governance.ops_governance_followups"
    assert hub.sync_ops_report_receipts.__module__ == "yolov8.governance.ops_governance_followups"
    assert hub.mark_ops_report_receipt_read.__module__ == "yolov8.governance.ops_governance_followups"
    assert hub.signoff_ops_report_receipt.__module__ == "yolov8.governance.ops_governance_followups"
    assert hub.remind_ops_report_receipt.__module__ == "yolov8.governance.ops_governance_followups"
    assert hub.run_ops_capacity_followups.__module__ == "yolov8.governance.ops_governance_followups"
    assert hub.list_ops_capacity_followups.__module__ == "yolov8.governance.ops_governance_followups"
    assert hub.list_model_rollback_approvals.__module__ == "yolov8.utils.ops_model_rollback"
    assert hub.approve_model_rollback_approval.__module__ == "yolov8.utils.ops_model_rollback"
    assert hub.reject_model_rollback_approval.__module__ == "yolov8.utils.ops_model_rollback"
    assert hub.execute_model_rollback_approval.__module__ == "yolov8.utils.ops_model_rollback"
    assert hub.export_model_rollback_audit_report.__module__ == "yolov8.utils.ops_model_rollback"
    assert hub.generate_ops_periodic_digest_report.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_periodic_digest_reports.__module__ == "yolov8.governance.ops_governance"
    assert hub.update_ops_periodic_digest_report.__module__ == "yolov8.governance.ops_governance"
    assert hub.archive_ops_periodic_digest_report.__module__ == "yolov8.governance.ops_governance"
    assert hub.record_ops_periodic_digest_distribution.__module__ == "yolov8.governance.ops_governance"
    assert hub.save_ops_periodic_digest_schedule.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_periodic_digest_schedules.__module__ == "yolov8.governance.ops_governance"
    assert hub.run_due_ops_periodic_digest_schedules.__module__ == "yolov8.governance.ops_governance"
    assert hub.export_ops_periodic_digest_bundle.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_correlation_reports.__module__ == "yolov8.governance.ops_governance"
    assert hub.build_model_data_runtime_correlation_report.__module__ == "yolov8.governance.ops_governance"
    assert hub.build_ops_closed_loop_timeline.__module__ == "yolov8.governance.ops_governance"
    assert hub.get_ops_center_storage_policy.__module__ == "yolov8.governance.ops_governance"
    assert hub.set_ops_center_storage_policy.__module__ == "yolov8.governance.ops_governance"
    assert hub.run_ops_center_storage_tiering.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_center_storage_tiering_records.__module__ == "yolov8.governance.ops_governance"
    assert hub.run_ops_center_history_cleanup.__module__ == "yolov8.governance.ops_governance"
    assert hub.restore_ops_center_archive_bundle.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_center_storage_restore_records.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_new_gui_localization_files.__module__ == "yolov8.governance.ops_governance_acceptance"
    assert hub.run_gui_localization_audit.__module__ == "yolov8.governance.ops_governance_acceptance"
    assert hub.build_gui_localization_fix_candidates.__module__ == "yolov8.governance.ops_governance_acceptance"
    assert hub.list_gui_localization_fix_candidates.__module__ == "yolov8.governance.ops_governance_acceptance"
    assert hub.apply_gui_localization_fix_candidates.__module__ == "yolov8.governance.ops_governance_acceptance"
    assert hub.export_field_acceptance_report.__module__ == "yolov8.governance.ops_governance_acceptance"
    assert hub.list_field_acceptance_reports.__module__ == "yolov8.governance.ops_governance_acceptance"
    assert hub.build_field_acceptance_report_preview.__module__ == "yolov8.governance.ops_governance_acceptance"
    assert hub.update_field_acceptance_report.__module__ == "yolov8.governance.ops_governance_acceptance"
    assert hub.archive_field_acceptance_report.__module__ == "yolov8.governance.ops_governance_acceptance"
    assert hub.query_field_acceptance_reports.__module__ == "yolov8.governance.ops_governance_acceptance"
    assert hub.build_camera_health_history_view.__module__ == "yolov8.governance.ops_governance_delivery"
    assert hub.export_camera_health_history_view.__module__ == "yolov8.governance.ops_governance_delivery"
    assert hub.export_production_audit_report.__module__ == "yolov8.governance.ops_governance_delivery"
    assert hub.generate_field_acceptance_score_report.__module__ == "yolov8.governance.ops_governance_delivery"
    assert hub.list_field_acceptance_score_reports.__module__ == "yolov8.governance.ops_governance_delivery"
    assert hub.update_field_acceptance_score_report.__module__ == "yolov8.governance.ops_governance_delivery"
    assert hub.archive_field_acceptance_score_report.__module__ == "yolov8.governance.ops_governance_delivery"
    assert hub.export_field_acceptance_score_bundle.__module__ == "yolov8.governance.ops_governance_delivery"
    assert hub.create_field_delivery_package.__module__ == "yolov8.governance.ops_governance_field_delivery"
    assert hub.resolve_latest_field_delivery_package.__module__ == "yolov8.governance.ops_governance_field_delivery"
    assert hub.record_stability_sample.__module__ == "yolov8.governance.ops_governance_runtime"
    assert hub.list_stability_samples.__module__ == "yolov8.governance.ops_governance_runtime"
    assert hub.generate_stability_period_report.__module__ == "yolov8.governance.ops_governance_runtime"
    assert hub.list_stability_period_reports.__module__ == "yolov8.governance.ops_governance_runtime"
    assert hub.run_stability_inspection.__module__ == "yolov8.governance.ops_governance_runtime"
    assert hub.list_stability_inspections.__module__ == "yolov8.governance.ops_governance_runtime"
    assert hub.generate_camera_health_period_report.__module__ == "yolov8.governance.ops_governance_runtime"
    assert hub.list_camera_health_period_reports.__module__ == "yolov8.governance.ops_governance_runtime"
    assert hub.build_camera_health_history_preview.__module__ == "yolov8.governance.ops_governance_runtime"
    assert hub.build_production_dashboard_snapshot.__module__ == "yolov8.governance.ops_governance_runtime"
    assert hub.record_ops_ledger_slow_query.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_ledger_index_repairs.__module__ == "yolov8.governance.ops_governance"
    assert hub.list_ops_policy_rules.__module__ == "yolov8.utils.ops_policy"
    assert hub.save_ops_policy_rules.__module__ == "yolov8.utils.ops_policy"
    assert hub.upsert_ops_policy_rule.__module__ == "yolov8.utils.ops_policy"
    assert hub.list_ops_policy_orchestration_runs.__module__ == "yolov8.utils.ops_policy"
    assert hub.run_ops_policy_orchestration.__module__ == "yolov8.utils.ops_policy"
    assert hub.save_ops_policy_schedule.__module__ == "yolov8.utils.ops_policy"
    assert hub.list_ops_policy_schedules.__module__ == "yolov8.utils.ops_policy"
    assert hub.run_due_ops_policy_schedules.__module__ == "yolov8.utils.ops_policy"
    assert hub.simulate_ops_policy_orchestration.__module__ == "yolov8.utils.ops_policy"
    assert hub.list_ops_policy_simulations.__module__ == "yolov8.utils.ops_policy"
    assert hub.release_ops_policy_sync_pause.__module__ == "yolov8.utils.ops_policy"
    assert hub.rollback_ops_policy_execution.__module__ == "yolov8.utils.ops_policy"
    assert hub.list_ops_policy_rollbacks.__module__ == "yolov8.utils.ops_policy"
    assert hub.build_ops_policy_trend_snapshot.__module__ == "yolov8.utils.ops_policy"
    assert hub.build_ops_policy_effect_leaderboard.__module__ == "yolov8.utils.ops_policy"
    assert hub.detect_ops_policy_conflicts.__module__ == "yolov8.utils.ops_policy"
    assert hub.build_ops_policy_impact_analysis.__module__ == "yolov8.utils.ops_policy"
    assert hub.list_ops_policy_impact_analyses.__module__ == "yolov8.utils.ops_policy"
    assert hub.generate_ops_policy_hit_digest_report.__module__ == "yolov8.utils.ops_policy"
    assert hub.save_ops_policy_digest_schedule.__module__ == "yolov8.utils.ops_policy"
    assert hub.list_ops_policy_digest_schedules.__module__ == "yolov8.utils.ops_policy"
    assert hub.run_due_ops_policy_digest_schedules.__module__ == "yolov8.utils.ops_policy"
    assert hub.create_ops_policy_approval_from_preview.__module__ == "yolov8.utils.ops_policy"
    assert hub.list_ops_policy_approvals.__module__ == "yolov8.utils.ops_policy"
    assert hub.preview_ops_policy_actions_for_approval.__module__ == "yolov8.utils.ops_policy"
    assert hub.approve_ops_policy_approval.__module__ == "yolov8.utils.ops_policy"
    assert hub.reject_ops_policy_approval.__module__ == "yolov8.utils.ops_policy"
    assert hub.list_ops_policy_approval_previews.__module__ == "yolov8.utils.ops_policy"
    assert hub.run_ops_policy_inspection_drill.__module__ == "yolov8.utils.ops_policy"
    assert hub.run_field_delivery_wizard.__module__ == "yolov8.utils.ops_policy"
    assert hub.build_model_release_effect_review_v2.__module__ == "yolov8.utils.ops_release_review"
    assert hub.list_model_release_effect_review_v2_reports.__module__ == "yolov8.utils.ops_release_review"
    assert hub.build_multi_site_effect_comparison_report.__module__ == "yolov8.utils.ops_multi_site_effect"
    assert hub.list_multi_site_effect_comparison_reports.__module__ == "yolov8.utils.ops_multi_site_effect"
    assert hub.save_dataset_augmentation_preset.__module__ == "yolov8.utils.ops_dataset_augmentation"
    assert hub.list_dataset_augmentation_presets.__module__ == "yolov8.utils.ops_dataset_augmentation"
    assert hub.compare_dataset_augmentation_preset.__module__ == "yolov8.utils.ops_dataset_augmentation"
    assert hub.run_ops_knowledge_auto_learning.__module__ == "yolov8.governance.ops_governance_followups"
    assert hub.save_ops_root_cause_investigation.__module__ == "yolov8.governance.ops_governance_followups"
    assert hub.list_ops_root_cause_investigations.__module__ == "yolov8.governance.ops_governance_followups"
    assert hub.review_ops_root_cause_investigation.__module__ == "yolov8.governance.ops_governance_followups"
    assert hub.sync_ops_report_receipts.__module__ == "yolov8.governance.ops_governance_followups"
    assert hub.mark_ops_report_receipt_read.__module__ == "yolov8.governance.ops_governance_followups"
    assert hub.signoff_ops_report_receipt.__module__ == "yolov8.governance.ops_governance_followups"
    assert hub.remind_ops_report_receipt.__module__ == "yolov8.governance.ops_governance_followups"
    assert hub.run_ops_capacity_followups.__module__ == "yolov8.governance.ops_governance_followups"
    assert hub.list_ops_capacity_followups.__module__ == "yolov8.governance.ops_governance_followups"
