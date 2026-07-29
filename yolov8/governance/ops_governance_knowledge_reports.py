"""Ops governance report subscription and distribution implementations."""
from __future__ import annotations

import logging
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import yolov8.utils.ops_feature_hub as _hub
from yolov8.utils.ops_feature_hub_records import OpsReportDistributionRecord, OpsReportSubscriptionRecord
from yolov8.governance.ops_governance_dashboard import _export_ops_governance_report_impl
from yolov8.governance.ops_governance_inspection import (
    _list_ops_governance_inspection_runs_impl,
    _run_ops_governance_inspection_once_impl,
)


logger = logging.getLogger(__name__)


def _save_ops_report_subscription_impl(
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
    root = _hub._get_project_root(project_root)
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "report_subscriptions")
    now_text = _hub._now_text()
    resolved_id = str(subscription_id or "").strip() or f"ops_report_sub_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    existing: dict[str, Any] = {}
    index = -1
    for idx, row in enumerate(rows):
        if isinstance(row, dict) and str(row.get("subscription_id", "")) == resolved_id:
            existing = dict(row)
            index = idx
            break
    types = [
        str(item).strip()
        for item in list(report_types or existing.get("report_types") or ["治理日报", "周报月报", "验收报告", "批量任务报告"])
        if str(item).strip()
    ]
    record = OpsReportSubscriptionRecord(
        subscription_id=resolved_id,
        name=str(name or "").strip() or "默认报告订阅",
        updated_at=now_text,
        enabled=bool(enabled),
        report_types=types,
        site_group=str(site_group or "全部站点").strip() or "全部站点",
        risk_level=str(risk_level or "全部风险").strip() or "全部风险",
        delivery_channel="消息中心",
        last_delivered_at=str(existing.get("last_delivered_at", "") or ""),
        note=str(note or "").strip(),
    )
    if index >= 0:
        rows[index] = asdict(record)
    else:
        rows.insert(0, asdict(record))
    _hub._write_list_payload(_hub._ops_governance_path(root), "report_subscriptions", rows[:120])
    return record


def _list_ops_report_subscriptions_impl(
    *,
    project_root: str | Path | None = None,
    enabled_only: bool = False,
    limit: int | None = None,
) -> list[OpsReportSubscriptionRecord]:
    records = _hub._list_records_from_index(
        _hub._ops_governance_path(project_root),
        "report_subscriptions",
        OpsReportSubscriptionRecord,
    )
    if enabled_only:
        records = [item for item in records if item.enabled]
    records = sorted(records, key=lambda item: item.updated_at, reverse=True)
    return records[:limit] if limit else records


def _latest_ops_report_for_type_impl(root: Path, report_type: str) -> tuple[str, str, str]:
    text = str(report_type or "").strip()
    if text in {"治理日报", "治理报告"}:
        runs = _list_ops_governance_inspection_runs_impl(project_root=root, limit=1)
        if not runs:
            _run_ops_governance_inspection_once_impl(project_root=root, deliver_to_inbox=False, reason="报告订阅补生成")
            runs = _list_ops_governance_inspection_runs_impl(project_root=root, limit=1)
        item = runs[0] if runs else None
        return (
            getattr(item, "run_id", ""),
            getattr(item, "markdown_path", ""),
            getattr(item, "summary", ""),
        ) if item else ("", "", "暂无治理日报。")
    if text in {"周报月报", "周报", "月报"}:
        reports = _hub.list_ops_periodic_digest_reports(project_root=root, limit=1)
        item = reports[0] if reports else None
        return (
            getattr(item, "report_id", ""),
            getattr(item, "markdown_path", ""),
            getattr(item, "period_label", "暂无周报/月报。"),
        ) if item else ("", "", "暂无周报/月报。")
    if text in {"验收报告", "验收评分"}:
        reports = _hub.list_field_acceptance_score_reports(project_root=root, limit=1)
        item = reports[0] if reports else None
        return (
            getattr(item, "report_id", ""),
            getattr(item, "markdown_path", ""),
            getattr(item, "summary", "暂无验收报告。"),
        ) if item else ("", "", "暂无验收报告。")
    if text in {"批量任务报告", "批量报告"}:
        reports = _hub.list_multi_site_batch_report_summaries(project_root=root, limit=1)
        item = reports[0] if reports else None
        return (
            getattr(item, "summary_id", "") or getattr(item, "report_id", ""),
            getattr(item, "report_path", "") or getattr(item, "markdown_path", ""),
            getattr(item, "summary", "暂无批量任务报告。"),
        ) if item else ("", "", "暂无批量任务报告。")
    bundle = _export_ops_governance_report_impl(project_root=root)
    return bundle.report_id, bundle.markdown_path, bundle.summary


def _dispatch_ops_report_subscriptions_impl(
    *,
    project_root: str | Path | None = None,
    report_type: str = "",
    force: bool = True,
) -> list[OpsReportDistributionRecord]:
    root = _hub._get_project_root(project_root)
    subscriptions = _list_ops_report_subscriptions_impl(project_root=root, enabled_only=True)
    if not subscriptions:
        subscriptions = [
            _save_ops_report_subscription_impl(
                "默认治理报告订阅",
                project_root=root,
                report_types=["治理日报", "周报月报", "验收报告", "批量任务报告"],
                note="系统自动创建的默认订阅。",
            )
        ]
    records: list[OpsReportDistributionRecord] = []
    wanted_type = str(report_type or "").strip()
    for subscription in subscriptions:
        for report_name in subscription.report_types:
            if wanted_type and report_name != wanted_type:
                continue
            report_id, report_path, summary = _latest_ops_report_for_type_impl(root, report_name)
            if not force and not report_id:
                continue
            distribution_id = (
                f"ops_report_dist_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_"
                f"{_hub._sha1_text(subscription.subscription_id + report_name)[:6]}"
            )
            records.append(
                OpsReportDistributionRecord(
                    distribution_id=distribution_id,
                    delivered_at=_hub._now_text(),
                    subscription_id=subscription.subscription_id,
                    subscription_name=subscription.name,
                    report_type=report_name,
                    report_id=report_id,
                    report_path=report_path,
                    target_scope=f"{subscription.site_group} / {subscription.risk_level}",
                    summary=f"{subscription.name} 已分发 {report_name}：{summary}",
                )
            )
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "report_distributions")
    rows = [asdict(item) for item in records] + rows
    _hub._write_list_payload(_hub._ops_governance_path(root), "report_distributions", rows[:240])
    now_text = _hub._now_text()
    sub_rows = _hub._read_list_payload(_hub._ops_governance_path(root), "report_subscriptions")
    delivered_ids = {item.subscription_id for item in records}
    for row in sub_rows:
        if isinstance(row, dict) and str(row.get("subscription_id", "")) in delivered_ids:
            row["last_delivered_at"] = now_text
            row["updated_at"] = now_text
    _hub._write_list_payload(_hub._ops_governance_path(root), "report_subscriptions", sub_rows[:120])
    if records:
        try:
            _hub.sync_ops_message_inbox(project_root=root)
        except Exception as exc:
            logger.warning("Failed to synchronize report distributions to inbox: %s", exc)
    return records


def _list_ops_report_distributions_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsReportDistributionRecord]:
    records = _hub._list_records_from_index(
        _hub._ops_governance_path(project_root),
        "report_distributions",
        OpsReportDistributionRecord,
    )
    records = sorted(records, key=lambda item: item.delivered_at, reverse=True)
    return records[:limit] if limit else records
