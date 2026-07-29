"""Compatibility facade for multi-site registry, sync, and overview helpers."""
# Lazy ops delegates resolve private compatibility helpers from this facade.
# ruff: noqa: F401
from __future__ import annotations

from yolov8.utils.ops_multi_site_registry_common import (
    _alert_rule_file,
    _camera_policy_signature,
    _count_alert_rule_differences,
    _count_camera_policy_differences,
    _get_nested_value,
    _read_alert_rules_for_site,
    _read_site_config,
    _read_site_default_models,
    _resolve_local_site_identity,
    _resolve_site_group_name,
    _set_nested_value,
    _site_config_path,
    _write_alert_rules_for_site,
    _write_site_config,
    _write_site_default_models,
)
from yolov8.utils.ops_multi_site_registry_core import (
    list_multi_site_ops_overview,
    list_multi_site_registry_groups,
    list_multi_site_registry_sites,
    register_multi_site_project,
    save_multi_site_registry_sites,
)
from yolov8.utils.ops_multi_site_registry_overview import (
    _normalize_site_overview_inputs,
    build_multi_site_ops_overview,
)
from yolov8.utils.ops_multi_site_registry_sync import (
    _match_multi_site_sync_health_filter,
    build_multi_site_sync_previews,
    export_multi_site_sync_report,
    list_multi_site_sync_records,
    sync_multi_site_configuration,
)

__all__ = [
    "list_multi_site_ops_overview",
    "list_multi_site_registry_sites",
    "list_multi_site_registry_groups",
    "save_multi_site_registry_sites",
    "register_multi_site_project",
    "list_multi_site_sync_records",
    "build_multi_site_sync_previews",
    "sync_multi_site_configuration",
    "export_multi_site_sync_report",
    "build_multi_site_ops_overview",
]
