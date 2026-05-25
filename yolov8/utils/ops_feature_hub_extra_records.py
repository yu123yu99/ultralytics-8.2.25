#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extra dataclass records used by the canonical ops feature hub."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

@dataclass(slots=True)
class _LegacyModelReleaseRiskAssessment:
    """妯″瀷鍙戝竷鍓?鍙戝竷鍚庣殑椋庨櫓璇勫垎璁板綍銆?"""

    assessment_id: str
    generated_at: str
    model_path: str = ""
    release_id: str = ""
    dataset_path: str = ""
    risk_score: float = 0.0
    risk_level: str = "浣?"
    validation_map50: float = 0.0
    dataset_score: float = 0.0
    open_ticket_total: int = 0
    resource_queue_waiting: int = 0
    reasons: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    report_path: str = ""


@dataclass(slots=True)
class ModelReleaseRiskAssessment:
    """模型发布风险评估记录。"""

    assessment_id: str
    generated_at: str = ""
    model_path: str = ""
    release_id: str = ""
    dataset_path: str = ""
    risk_score: float = 0.0
    risk_level: str = "低"
    validation_map50: float = 0.0
    dataset_score: float = 0.0
    open_ticket_total: int = 0
    resource_queue_waiting: int = 0
    task_type: str = "detect"
    validation_primary_metric_label: str = ""
    validation_primary_metric_value: float = 0.0
    assessed_at: str = ""
    summary: str = ""
    reasons: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    report_path: str = ""
    json_path: str = ""


@dataclass(slots=True)
class OpsKnowledgeAutoLearningRecord:
    """运维知识库自动学习记录。"""

    run_id: str
    generated_at: str
    article_count: int = 0
    summary: str = ""
    top_titles: list[str] = field(default_factory=list)
    markdown_path: str = ""
    json_path: str = ""

@dataclass(slots=True)
class OpsRootCauseInvestigationRecord:
    """根因图调查会话记录。"""

    investigation_id: str
    created_at: str
    updated_at: str
    title: str
    graph_id: str = ""
    keyword: str = ""
    note: str = ""
    status: str = "待复盘"
    conclusion: str = ""
    markdown_path: str = ""
    json_path: str = ""

@dataclass(slots=True)
class OpsReportReceiptRecord:
    """报告签收与回执记录。"""

    receipt_id: str
    report_type: str = ""
    report_id: str = ""
    generated_at: str = ""
    summary: str = ""
    report_path: str = ""
    source_module: str = ""
    signoff_status: str = "待签收"
    read_count: int = 0
    reminder_count: int = 0
    last_read_at: str = ""
    last_reminded_at: str = ""
    signed_by: str = ""
    signed_at: str = ""
    note: str = ""

@dataclass(slots=True)
class OpsCapacityFollowupRecord:
    """容量预测后续处置记录。"""

    followup_id: str
    created_at: str
    forecast_id: str = ""
    action_type: str = ""
    title: str = ""
    severity: str = "提醒"
    status: str = "待处理"
    summary: str = ""
    target_page: str = ""
    reference_path: str = ""
    suggestion: str = ""

@dataclass(slots=True)
class OpsAssetLifecycleSnapshotRecord:
    """资产生命周期快照摘要。"""

    snapshot_id: str
    generated_at: str
    asset_count: int = 0
    asset_types: list[str] = field(default_factory=list)
    summary: str = ""
    markdown_path: str = ""
    json_path: str = ""

@dataclass(slots=True)
class OpsAssetLifecycleDiffRecord:
    """资产生命周期快照差异摘要。"""

    diff_id: str
    generated_at: str
    current_snapshot_id: str = ""
    previous_snapshot_id: str = ""
    added_count: int = 0
    removed_count: int = 0
    changed_count: int = 0
    summary: str = ""
    added_items: list[dict[str, Any]] = field(default_factory=list)
    removed_items: list[dict[str, Any]] = field(default_factory=list)
    changed_items: list[dict[str, Any]] = field(default_factory=list)
    markdown_path: str = ""
    json_path: str = ""

__all__ = [
    "_LegacyModelReleaseRiskAssessment",
    "ModelReleaseRiskAssessment",
    "OpsKnowledgeAutoLearningRecord",
    "OpsRootCauseInvestigationRecord",
    "OpsReportReceiptRecord",
    "OpsCapacityFollowupRecord",
    "OpsAssetLifecycleSnapshotRecord",
    "OpsAssetLifecycleDiffRecord",
]
