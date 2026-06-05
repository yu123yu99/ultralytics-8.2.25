"""Facade wrappers for ops governance facade knowledge."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub_records_governance import (
    OpsCapacityForecastRecord,
    OpsKnowledgeArticle,
    OpsReportDistributionRecord,
    OpsReportSubscriptionRecord,
    OpsRootCauseGraph,
)
from yolov8.governance.ops_governance_knowledge import (
    _build_ops_root_cause_graph_impl,
    _dispatch_ops_report_subscriptions_impl,
    _generate_ops_capacity_forecast_impl,
    _list_ops_capacity_forecasts_impl,
    _list_ops_knowledge_articles_impl,
    _list_ops_report_distributions_impl,
    _list_ops_report_subscriptions_impl,
    _list_ops_root_cause_graphs_impl,
    _refresh_ops_knowledge_base_impl,
    _resolve_ops_knowledge_for_issue_impl,
    _save_ops_report_subscription_impl,
    _search_ops_knowledge_base_impl,
)

__all__ = [
    "refresh_ops_knowledge_base",
    "list_ops_knowledge_articles",
    "search_ops_knowledge_base",
    "resolve_ops_knowledge_for_issue",
    "build_ops_root_cause_graph",
    "list_ops_root_cause_graphs",
    "save_ops_report_subscription",
    "list_ops_report_subscriptions",
    "dispatch_ops_report_subscriptions",
    "list_ops_report_distributions",
    "generate_ops_capacity_forecast",
    "list_ops_capacity_forecasts",
]


def refresh_ops_knowledge_base(
    *,
    project_root: str | Path | None = None,
) -> list[OpsKnowledgeArticle]:
    return _refresh_ops_knowledge_base_impl(project_root=project_root)

def list_ops_knowledge_articles(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsKnowledgeArticle]:
    return _list_ops_knowledge_articles_impl(project_root=project_root, limit=limit)

def search_ops_knowledge_base(
    query: str = "",
    *,
    project_root: str | Path | None = None,
    category: str = "",
    issue_type: str = "",
    limit: int = 20,
) -> list[OpsKnowledgeArticle]:
    return _search_ops_knowledge_base_impl(
        query,
        project_root=project_root,
        category=category,
        issue_type=issue_type,
        limit=limit,
    )

def resolve_ops_knowledge_for_issue(
    issue_text: str,
    *,
    project_root: str | Path | None = None,
    category: str = "",
) -> OpsKnowledgeArticle | None:
    return _resolve_ops_knowledge_for_issue_impl(issue_text, project_root=project_root, category=category)

def build_ops_root_cause_graph(
    *,
    project_root: str | Path | None = None,
    keyword: str = "",
    days: int = 30,
) -> OpsRootCauseGraph:
    return _build_ops_root_cause_graph_impl(project_root=project_root, keyword=keyword, days=days)

def list_ops_root_cause_graphs(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsRootCauseGraph]:
    return _list_ops_root_cause_graphs_impl(project_root=project_root, limit=limit)

def save_ops_report_subscription(
    name: str,
    *,
    project_root: str | Path | None = None,
    subscription_id: str = "",
    enabled: bool = True,
    report_types: list[str] | tuple[str, ...] | None = None,
    site_group: str = "全部站点",
    risk_level: str = "全部风险",
    note: str = "",
) -> OpsReportSubscriptionRecord:
    return _save_ops_report_subscription_impl(
        name,
        project_root=project_root,
        subscription_id=subscription_id,
        enabled=enabled,
        report_types=report_types,
        site_group=site_group,
        risk_level=risk_level,
        note=note,
    )

def list_ops_report_subscriptions(
    *,
    project_root: str | Path | None = None,
    enabled_only: bool = False,
    limit: int | None = None,
) -> list[OpsReportSubscriptionRecord]:
    return _list_ops_report_subscriptions_impl(project_root=project_root, enabled_only=enabled_only, limit=limit)

def dispatch_ops_report_subscriptions(
    *,
    project_root: str | Path | None = None,
    report_type: str = "",
    force: bool = True,
) -> list[OpsReportDistributionRecord]:
    return _dispatch_ops_report_subscriptions_impl(project_root=project_root, report_type=report_type, force=force)

def list_ops_report_distributions(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsReportDistributionRecord]:
    return _list_ops_report_distributions_impl(project_root=project_root, limit=limit)

def generate_ops_capacity_forecast(
    *,
    project_root: str | Path | None = None,
    days: int = 30,
) -> OpsCapacityForecastRecord:
    return _generate_ops_capacity_forecast_impl(project_root=project_root, days=days)

def list_ops_capacity_forecasts(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsCapacityForecastRecord]:
    return _list_ops_capacity_forecasts_impl(project_root=project_root, limit=limit)
