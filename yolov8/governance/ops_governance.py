"""Compatibility facade for ops governance features."""

from __future__ import annotations

import sys

from yolov8.governance.ops_governance_exports import GOVERNANCE_EXPORTS, GOVERNANCE_FACADE_MODULES

from yolov8.governance.ops_governance_site_merge import (
    OpsSiteBaselineTemplateRecord,
    OpsSiteThreeWayDiffRecord,
    apply_multi_site_three_way_merge,
    build_multi_site_three_way_diff,
    list_multi_site_baseline_templates,
    list_multi_site_three_way_diffs,
    save_multi_site_baseline_template,
)
from yolov8.governance.ops_governance_acceptance import (
    apply_gui_localization_fix_candidates,
    archive_field_acceptance_report,
    build_field_acceptance_report_preview,
    build_gui_localization_fix_candidates,
    export_field_acceptance_report,
    list_field_acceptance_reports,
    list_gui_localization_fix_candidates,
    list_new_gui_localization_files,
    query_field_acceptance_reports,
    run_gui_localization_audit,
    update_field_acceptance_report,
)
from yolov8.governance.ops_governance_delivery import (
    archive_field_acceptance_score_report,
    build_camera_health_history_view,
    export_camera_health_history_view,
    export_field_acceptance_score_bundle,
    export_production_audit_report,
    generate_field_acceptance_score_report,
    list_field_acceptance_score_reports,
    update_field_acceptance_score_report,
)
from yolov8.governance.ops_governance_field_delivery import (
    create_field_delivery_package,
    resolve_latest_field_delivery_package,
)
from yolov8.governance.ops_governance_runtime import (
    build_camera_health_history_preview,
    build_production_dashboard_snapshot,
    generate_camera_health_period_report,
    generate_stability_period_report,
    list_camera_health_period_reports,
    list_stability_inspections,
    list_stability_period_reports,
    list_stability_samples,
    record_stability_sample,
    run_stability_inspection,
)
from yolov8.governance.ops_governance_facade_ledger import *  # noqa: F403
from yolov8.governance.ops_governance_facade_config import *  # noqa: F403
from yolov8.governance.ops_governance_facade_ops import *  # noqa: F403
from yolov8.governance.ops_governance_facade_knowledge import *  # noqa: F403
from yolov8.governance.ops_governance_facade_periodic import *  # noqa: F403
from yolov8.governance.ops_governance_facade_storage import *  # noqa: F403
from yolov8.utils.ops_feature_hub_records import (
    OpsCenterColdRestorePreview,
    OpsCenterColdRestoreRecord,
    OpsCenterCompressionRecord,
    OpsCenterStoragePolicy,
    OpsCenterStorageRestoreRecord,
    OpsCenterStorageTieringRecord,
    OpsConfigApprovalSlaReminderRecord,
    OpsConfigChangeApprovalRecord,
    OpsConfigImpactReport,
    OpsCorrelationReport,
    OpsGlobalSearchResult,
    OpsGovernanceDashboardSnapshot,
    OpsGovernanceInspectionRunRecord,
    OpsGovernanceInspectionScheduleRecord,
    OpsGovernanceReportBundle,
    OpsGovernanceSafetyExecutionRecord,
    OpsGovernanceSafetyPreview,
    OpsGovernanceSearchExport,
    OpsGovernanceTrendPoint,
    OpsGovernanceTrendSnapshot,
    OpsKnowledgeArticle,
    OpsLedgerAutoSyncState,
    OpsLedgerIndexHealthAdvice,
    OpsLedgerIndexRepairRecord,
    OpsLedgerModuleBackupRecord,
    OpsLedgerSQLiteSnapshot,
    OpsLedgerSlowQueryRecord,
    OpsLedgerSyncMetric,
    OpsCapacityForecastRecord,
    OpsPeriodicDigestReport,
    OpsPeriodicDigestScheduleRecord,
    OpsQuickFixActionCandidate,
    OpsQuickFixActionPreview,
    OpsQuickFixActionRecord,
    OpsQuickFixIssue,
    OpsQuickFixRunRecord,
    OpsReportDistributionRecord,
    OpsReportSubscriptionRecord,
    OpsRootCauseGraph,
    OpsSearchTemplateRecord,
    OpsTimelineEvent,
)
from yolov8.utils.ops_feature_hub_extra_records import (
    OpsCapacityFollowupRecord,
    OpsKnowledgeAutoLearningRecord,
    OpsReportReceiptRecord,
    OpsRootCauseInvestigationRecord,
)
from yolov8.governance.ops_governance_followups import (
    list_ops_capacity_followups,
    list_ops_report_receipts,
    list_ops_root_cause_investigations,
    mark_ops_report_receipt_read,
    remind_ops_report_receipt,
    review_ops_root_cause_investigation,
    run_ops_capacity_followups,
    run_ops_knowledge_auto_learning,
    save_ops_root_cause_investigation,
    signoff_ops_report_receipt,
    sync_ops_report_receipts,
)


__all__ = GOVERNANCE_EXPORTS  # noqa: PLE0605 - validated dynamic facade export list


for _name in __all__:
    _value = globals().get(_name)
    if callable(_value) and getattr(_value, "__module__", "") in GOVERNANCE_FACADE_MODULES:
        _value.__module__ = __name__

_hub_module = sys.modules.get("yolov8.utils.ops_feature_hub")
if _hub_module is not None:
    for _name in __all__:
        if _name in globals():
            setattr(_hub_module, _name, globals()[_name])

del _name
del _value
del _hub_module
