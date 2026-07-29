"""Ops inbox synchronization orchestration for the feature hub facade."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

from yolov8.apps.notification_delivery import notification_delivery_status
from yolov8.utils.ops_feature_hub_compat_core import _get_project_root, _now_text, _sha1_text, _sort_time_key
from yolov8.utils.ops_feature_hub_records import OpsInboxMessage
from yolov8.utils.ops_inbox_helpers import _ops_inbox_priority, _ops_inbox_priority_label

__all__ = ["_sync_ops_message_inbox_base"]


def _feature_hub():
    return import_module("yolov8.utils.ops_feature_hub")

def _sync_ops_message_inbox_base(
    *,
    project_root: str | Path | None = None,
    limit_per_source: int = 20,
) -> list[OpsInboxMessage]:
    from yolov8.utils.ops_policy_reporting import _build_ops_policy_digest_inbox_payloads

    root = _get_project_root(project_root)
    hub = _feature_hub()
    list_multi_site_health_prediction_followups = hub.list_multi_site_health_prediction_followups
    list_runtime_guard_alert_events = hub.list_runtime_guard_alert_events
    list_model_release_observations = hub.list_model_release_observations
    list_remote_advice_sla_events = hub.list_remote_advice_sla_events
    list_multi_site_batch_tasks = hub.list_multi_site_batch_tasks
    messages: list[OpsInboxMessage] = []
    existing_ids: set[str] = set()

    def add_message(
        *,
        source_type: str,
        source_id: str,
        created_at: str,
        title: str,
        summary: str,
        severity: str = "提醒",
        target_page: str = "",
        reference_path: str = "",
        site_id: str = "",
        site_name: str = "",
        camera_id: str = "",
        camera_label: str = "",
        ticket_id: str = "",
        tags: list[str] | None = None,
        suggestions: list[str] | None = None,
        push_status: str = "待推送",
    ) -> None:
        fingerprint = _sha1_text("|".join([source_type, source_id, title, reference_path]))
        message_id = f"ops_inbox_{fingerprint[:18]}"
        if message_id in existing_ids:
            return
        priority = _ops_inbox_priority(
            source_type=source_type,
            severity=severity,
            title=title,
            summary=summary,
            failed_count=0,
        )
        messages.append(
            OpsInboxMessage(
                message_id=message_id,
                created_at=created_at,
                updated_at=created_at,
                source_type=source_type,
                source_id=source_id,
                title=title,
                summary=summary,
                severity=severity,
                status="待办",
                target_page=target_page,
                site_id=site_id,
                site_name=site_name,
                camera_id=camera_id,
                camera_label=camera_label,
                ticket_id=ticket_id,
                reference_path=reference_path,
                priority=priority,
                priority_label=_ops_inbox_priority_label(priority),
                push_status=push_status,
                fingerprint=fingerprint,
                tags=list(tags or []),
                suggestions=list(suggestions or []),
            )
        )
        existing_ids.add(message_id)

    for item in list(list_multi_site_health_prediction_followups(project_root=root, limit=limit_per_source) or []):
        warnings = [str(value) for value in list(getattr(item, "warnings", []) or []) if str(value).strip()]
        suggestions = [str(value) for value in list(getattr(item, "suggestions", []) or []) if str(value).strip()]
        add_message(
            source_type="健康预测",
            source_id=str(getattr(item, "event_id", "") or ""),
            created_at=str(getattr(item, "created_at", "") or _now_text()),
            title=f"{str(getattr(item, 'site_name', '') or getattr(item, 'site_id', '') or '站点')} 健康预测预警",
            summary="；".join(warnings or [str(getattr(item, "status", "") or "检测到健康风险")]),
            severity=str(getattr(item, "risk_level", "") or "提醒"),
            target_page="multi_site_health_trend",
            reference_path=str(
                getattr(item, "report_path", "")
                or getattr(item, "prediction_report_path", "")
                or getattr(item, "inspection_report_path", "")
                or ""
            ),
            site_id=str(getattr(item, "site_id", "") or ""),
            site_name=str(getattr(item, "site_name", "") or ""),
            tags=["健康预测", str(getattr(item, "risk_level", "") or "提醒")],
            suggestions=suggestions,
            push_status=notification_delivery_status(item, not_sent="待发送"),
        )

    for item in list(list_runtime_guard_alert_events(project_root=root, limit=limit_per_source) or []):
        add_message(
            source_type="运行守护",
            source_id=str(getattr(item, "event_id", "") or ""),
            created_at=str(getattr(item, "created_at", "") or _now_text()),
            title=str(getattr(item, "summary", "") or "运行守护告警"),
            summary=str(getattr(item, "details", "") or getattr(item, "summary", "") or ""),
            severity=str(getattr(item, "severity", "") or "提醒"),
            target_page="runtime_guard",
            ticket_id=str(getattr(item, "ticket_id", "") or ""),
            tags=["运行守护", str(getattr(item, "category", "") or "")],
            suggestions=[str(value) for value in list(getattr(item, "suggestions", []) or []) if str(value).strip()],
            push_status=notification_delivery_status(item, not_sent="待发送"),
        )

    for item in list(list_model_release_observations(project_root=root, limit=limit_per_source) or []):
        add_message(
            source_type="上线观察",
            source_id=str(getattr(item, "observation_id", "") or ""),
            created_at=str(getattr(item, "generated_at", "") or _now_text()),
            title=str(getattr(item, "window_label", "") or "上线观察"),
            summary=str(getattr(item, "verdict", "") or getattr(item, "status", "") or ""),
            severity="高" if "回滚" in str(getattr(item, "status", "") or "") else "提醒",
            target_page="model_release_linkage",
            reference_path=str(getattr(item, "report_path", "") or ""),
            ticket_id=str(getattr(item, "ticket_id", "") or ""),
            tags=["上线观察", str(getattr(item, "status", "") or "")],
            suggestions=[str(value) for value in list(getattr(item, "suggestions", []) or []) if str(value).strip()],
            push_status=notification_delivery_status(item, not_sent="待发送"),
        )

    for item in list(list_remote_advice_sla_events(project_root=root, limit=limit_per_source) or []):
        add_message(
            source_type="远程建议",
            source_id=str(getattr(item, "event_id", "") or ""),
            created_at=str(getattr(item, "created_at", "") or _now_text()),
            title=str(getattr(item, "event_type", "") or "远程建议 SLA"),
            summary=str(getattr(item, "summary", "") or getattr(item, "status", "") or ""),
            severity="高" if "逾期" in str(getattr(item, "event_type", "") or "") else "提醒",
            target_page="ops_closed_loop",
            reference_path=str(getattr(item, "report_path", "") or ""),
            ticket_id=str(getattr(item, "ticket_id", "") or ""),
            tags=["远程建议", str(getattr(item, "status", "") or "")],
            push_status=notification_delivery_status(item, not_sent="待发送"),
        )

    for item in list(list_multi_site_batch_tasks(project_root=root, limit=limit_per_source) or []):
        add_message(
            source_type="批量任务",
            source_id=str(getattr(item, "task_id", "") or ""),
            created_at=str(getattr(item, "created_at", "") or _now_text()),
            title=f"批量{str(getattr(item, 'task_type', '') or '任务')}执行结果",
            summary=f"成功 {int(getattr(item, 'success_count', 0) or 0)}，失败 {int(getattr(item, 'failed_count', 0) or 0)}",
            severity="高" if int(getattr(item, "failed_count", 0) or 0) > 0 else "普通",
            target_page="multi_site_batch_tasks",
            reference_path=str(getattr(item, "report_path", "") or ""),
            tags=["批量任务", str(getattr(item, "task_type", "") or "")],
        )

    inspection_runner = getattr(hub, "list_ops_governance_inspection_runs", None)
    if callable(inspection_runner):
        for item in list(inspection_runner(project_root=root, limit=limit_per_source) or []):
            add_message(
                source_type="治理巡检",
                source_id=str(getattr(item, "run_id", "") or ""),
                created_at=str(getattr(item, "generated_at", "") or _now_text()),
                title="治理巡检完成",
                summary=str(getattr(item, "summary", "") or ""),
                severity=str(getattr(item, "risk_level", "") or "提醒"),
                target_page="ops_governance_center",
                reference_path=str(getattr(item, "markdown_path", "") or ""),
                tags=["治理巡检", str(getattr(item, "status", "") or "")],
                suggestions=[str(value) for value in list(getattr(item, "suggestions", []) or []) if str(value).strip()],
            )

    report_distribution_runner = getattr(hub, "list_ops_report_distributions", None)
    if callable(report_distribution_runner):
        for item in list(report_distribution_runner(project_root=root, limit=limit_per_source) or []):
            add_message(
                source_type="报告分发",
                source_id=str(getattr(item, "distribution_id", "") or ""),
                created_at=str(getattr(item, "delivered_at", "") or _now_text()),
                title=str(getattr(item, "subscription_name", "") or getattr(item, "report_type", "") or "报告分发"),
                summary=str(getattr(item, "summary", "") or getattr(item, "status", "") or ""),
                severity="提醒",
                target_page="ops_governance_center",
                reference_path=str(getattr(item, "report_path", "") or ""),
                tags=["报告分发", str(getattr(item, "report_type", "") or "")],
            )

    digest_runner = getattr(hub, "list_ops_policy_digest_reports", None)
    if callable(digest_runner):
        for item in list(digest_runner(project_root=root, limit=limit_per_source) or []):
            for payload in list(_build_ops_policy_digest_inbox_payloads(root, item) or []):
                add_message(
                    source_type=str(payload.get("source_type", "") or "策略命中报告"),
                    source_id=str(payload.get("source_id", "") or ""),
                    created_at=str(payload.get("created_at", "") or _now_text()),
                    title=str(payload.get("title", "") or "策略命中报告"),
                    summary=str(payload.get("summary", "") or ""),
                    severity=str(payload.get("severity", "") or "提醒"),
                    target_page=str(payload.get("target_page", "") or "ops_policy_orchestration"),
                    reference_path=str(payload.get("reference_path", "") or ""),
                    site_id=str(payload.get("site_id", "") or ""),
                    site_name=str(payload.get("site_name", "") or ""),
                    tags=[str(value) for value in list(payload.get("tags", []) or []) if str(value).strip()],
                    suggestions=[str(value) for value in list(payload.get("suggestions", []) or []) if str(value).strip()],
                )

    approval_runner = getattr(hub, "list_ops_policy_approvals", None)
    if callable(approval_runner):
        for item in list(approval_runner(project_root=root, limit=limit_per_source) or []):
            add_message(
                source_type="策略审批",
                source_id=str(getattr(item, "approval_id", "") or ""),
                created_at=str(getattr(item, "created_at", "") or _now_text()),
                title=f"策略审批 / {str(getattr(item, 'status', '') or '待处理')}",
                summary=str(getattr(item, "execution_summary", "") or getattr(item, "conclusion", "") or getattr(item, "note", "") or ""),
                severity="高" if str(getattr(item, "status", "") or "") == "待审批" else "提醒",
                target_page="ops_policy_orchestration",
                reference_path=str(getattr(item, "report_path", "") or ""),
                site_id=str(getattr(item, "site_id", "") or ""),
                site_name=str(getattr(item, "site_name", "") or ""),
                tags=["策略审批", str(getattr(item, "status", "") or "")],
                suggestions=[str(value) for value in list(getattr(item, "blockers", []) or []) if str(value).strip()],
            )

    return sorted(messages, key=lambda item: _sort_time_key(item.created_at), reverse=True)
