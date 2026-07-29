"""Compatibility facade for ops governance ledger implementations."""

from __future__ import annotations

from yolov8.governance.ops_governance_ledger_backup import (
    _backup_ops_ledger_module_impl,
    _list_ops_ledger_module_backups_impl,
    _restore_ops_ledger_module_backup_impl,
)
from yolov8.governance.ops_governance_ledger_health import (
    _analyze_ops_ledger_index_health_impl,
    _list_ops_ledger_index_health_advices_impl,
)
from yolov8.governance.ops_governance_ledger_search import (
    _apply_ops_search_template_impl,
    _delete_ops_search_template_impl,
    _export_ops_center_search_results_impl,
    _list_ops_governance_search_exports_impl,
    _list_ops_search_templates_impl,
    _save_ops_search_template_impl,
    _search_ops_center_ledger_impl,
)
from yolov8.governance.ops_governance_ledger_shared import (
    _hub,
    _ops_search_text_variants,
)
from yolov8.governance.ops_governance_ledger_sync import (
    _get_ops_ledger_auto_sync_state_impl,
    _list_ops_center_sqlite_ledger_snapshots_impl,
    _list_ops_ledger_slow_queries_impl,
    _list_ops_ledger_sync_metrics_impl,
    _run_due_ops_ledger_auto_sync_impl,
    _run_ops_ledger_incremental_sync_impl,
    _set_ops_ledger_auto_sync_state_impl,
    _sync_ops_center_sqlite_ledger_impl,
    _update_ops_ledger_auto_sync_after_snapshot_impl,
)

__all__ = [
    "_hub",
    "_ops_search_text_variants",
    "_sync_ops_center_sqlite_ledger_impl",
    "_list_ops_ledger_sync_metrics_impl",
    "_list_ops_ledger_slow_queries_impl",
    "_list_ops_center_sqlite_ledger_snapshots_impl",
    "_get_ops_ledger_auto_sync_state_impl",
    "_set_ops_ledger_auto_sync_state_impl",
    "_update_ops_ledger_auto_sync_after_snapshot_impl",
    "_run_ops_ledger_incremental_sync_impl",
    "_run_due_ops_ledger_auto_sync_impl",
    "_analyze_ops_ledger_index_health_impl",
    "_list_ops_ledger_index_health_advices_impl",
    "_search_ops_center_ledger_impl",
    "_export_ops_center_search_results_impl",
    "_apply_ops_search_template_impl",
    "_delete_ops_search_template_impl",
    "_list_ops_governance_search_exports_impl",
    "_save_ops_search_template_impl",
    "_list_ops_search_templates_impl",
    "_backup_ops_ledger_module_impl",
    "_restore_ops_ledger_module_backup_impl",
    "_list_ops_ledger_module_backups_impl",
    "_verify_ops_ledger_integrity_impl",
]


def _verify_ops_ledger_integrity_impl() -> bool:
    from yolov8.core.audit_logger import AuditLogger

    return AuditLogger.instance().verify_ledger_integrity()
