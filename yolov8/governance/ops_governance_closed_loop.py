from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import yolov8.utils.ops_feature_hub as _hub
from yolov8.utils.ops_feature_hub import OpsCorrelationReport, OpsTimelineEvent
from yolov8.governance.ops_governance_storage import _list_ops_center_storage_tiering_records_impl


def _list_ops_correlation_reports_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsCorrelationReport]:
    records = _hub._list_records_from_index(
        _hub._correlation_report_index_path(project_root),
        "reports",
        OpsCorrelationReport,
    )
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


def _build_model_data_runtime_correlation_report_impl(
    *,
    project_root: str | Path | None = None,
    release_id: str | None = None,
    output_dir: str | Path | None = None,
) -> OpsCorrelationReport:
    root = _hub._get_project_root(project_root)
    generated_at = _hub._now_text()
    report_id = f"ops_correlation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = Path(output_dir) if output_dir else _hub._ops_center_dir(root) / "correlation_reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    releases = _hub.list_model_release_records(project_root=root)
    release = next((item for item in releases if item.release_id == release_id), None) if release_id else None
    release = release or (releases[0] if releases else None)
    snapshots = _hub.list_dataset_version_snapshots(project_root=root)
    dataset_snapshot = _hub._select_dataset_snapshot_for_release(snapshots, release)
    samples = _hub.list_stability_samples(project_root=root, limit=500)
    tickets = _hub.list_alert_tickets(project_root=root)

    release_time = _hub._parse_time(release.released_at) if release else None
    if release_time is None:
        before_samples = []
        after_samples = samples[:24]
        before_alerts = 0
        after_alerts = len(tickets)
    else:
        before_samples = [
            item
            for item in samples
            if (_hub._parse_time(item.sampled_at) or datetime.min) < release_time
        ]
        after_samples = [
            item
            for item in samples
            if (_hub._parse_time(item.sampled_at) or datetime.min) >= release_time
        ]
        before_alerts = sum(
            1
            for item in tickets
            if (_hub._parse_time(item.created_at) or datetime.min) < release_time
        )
        after_alerts = sum(
            1
            for item in tickets
            if (_hub._parse_time(item.created_at) or datetime.min) >= release_time
        )

    before_fps = _hub._average_values([
        _hub._to_float(item.fps) for item in before_samples if _hub._to_float(item.fps) > 0
    ])
    after_fps = _hub._average_values([
        _hub._to_float(item.fps) for item in after_samples if _hub._to_float(item.fps) > 0
    ])
    quality_score = float(dataset_snapshot.score) if dataset_snapshot else 0.0
    fps_delta = after_fps - before_fps if before_fps and after_fps else 0.0
    alert_delta = after_alerts - before_alerts
    suggestions: list[str] = []

    if release is None:
        verdict = "缺少模型发布记录，暂时无法判断上线效果。"
        suggestions.append("请先在模型库完成一次模型发布，再重新生成三方关联分析。")
    elif not before_samples or not after_samples:
        verdict = "上线前后运行样本不足，建议继续观察。"
        suggestions.append("建议让运行守护覆盖上线前后至少 30 分钟，再重新生成关联分析。")
    elif after_fps >= before_fps and after_alerts <= before_alerts:
        verdict = "上线后整体表现变好。"
        suggestions.append("可以将该模型标记为稳定版本，并继续观察告警类别是否发生变化。")
    elif after_fps >= max(before_fps - 1.0, 0.0) and after_alerts <= before_alerts + 1:
        verdict = "上线后基本稳定，建议继续观察。"
        suggestions.append("当前指标没有明显恶化，建议保留观察窗口并继续补充现场样本。")
    else:
        verdict = "上线后存在回滚风险。"
        suggestions.append("建议对比发布前后的告警截图和数据集长尾类别，必要时回滚到上一个稳定版本。")

    if dataset_snapshot and dataset_snapshot.long_tail_classes:
        suggestions.append(
            "当前数据集仍存在长尾类别："
            + "、".join(dataset_snapshot.long_tail_classes[:5])
            + "，建议优先补样。"
        )
    if quality_score and quality_score < 80:
        suggestions.append(f"数据集质量评分为 {quality_score:.1f}，建议先处理坏图、空标签和越界标签。")

    markdown_path = out_dir / f"{report_id}.md"
    json_path = out_dir / f"{report_id}.json"
    release_line = (
        f"{release.release_id} | {release.model_path} | {release.released_at}"
        if release else "暂无模型发布记录"
    )
    dataset_line = (
        f"{dataset_snapshot.snapshot_id} | {dataset_snapshot.dataset_name} | 质量评分 {dataset_snapshot.score:.1f}"
        if dataset_snapshot else "暂无数据集版本快照"
    )
    lines = [
        "# 模型/数据/运行三方关联分析",
        "",
        f"- 生成时间：{generated_at}",
        f"- 结论：{verdict}",
        f"- 模型发布：{release_line}",
        f"- 数据集版本：{dataset_line}",
        "",
        "## 运行变化",
        f"- 上线前平均 FPS：{before_fps:.2f}",
        f"- 上线后平均 FPS：{after_fps:.2f}",
        f"- FPS 变化：{fps_delta:+.2f}",
        f"- 上线前告警/工单数：{before_alerts}",
        f"- 上线后告警/工单数：{after_alerts}",
        f"- 告警变化：{alert_delta:+d}",
        "",
        "## 中文处置建议",
        *[f"- {item}" for item in suggestions],
    ]
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    record = OpsCorrelationReport(
        report_id=report_id,
        generated_at=generated_at,
        release_id=release.release_id if release else "",
        model_path=release.model_path if release else "",
        dataset_snapshot_id=dataset_snapshot.snapshot_id if dataset_snapshot else "",
        dataset_name=dataset_snapshot.dataset_name if dataset_snapshot else "",
        before_fps=round(before_fps, 2),
        after_fps=round(after_fps, 2),
        before_alerts=before_alerts,
        after_alerts=after_alerts,
        quality_score=round(quality_score, 2),
        verdict=verdict,
        suggestions=suggestions,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
    )
    _hub._write_json(json_path, asdict(record))
    rows = _hub._read_list_payload(_hub._correlation_report_index_path(root), "reports")
    rows.insert(0, asdict(record))
    _hub._write_list_payload(_hub._correlation_report_index_path(root), "reports", rows[:200])
    return record


def _build_ops_closed_loop_timeline_impl(
    *,
    project_root: str | Path | None = None,
    event_type: str | None = None,
    start_at: str | datetime | None = None,
    end_at: str | datetime | None = None,
    limit: int | None = 200,
) -> list[OpsTimelineEvent]:
    root = _hub._get_project_root(project_root)
    events: list[OpsTimelineEvent] = []

    def add(
        event_id: str,
        occurred_at: str,
        event_type_text: str,
        title: str,
        summary: str = "",
        status: str = "",
        reference: str = "",
    ) -> None:
        events.append(
            OpsTimelineEvent(
                event_id=event_id,
                occurred_at=occurred_at,
                event_type=event_type_text,
                title=title,
                summary=summary,
                status=status,
                reference=reference,
            )
        )

    for item in _hub.list_runtime_guard_alert_events(project_root=root):
        add(item.event_id, item.created_at, "运行守护", item.summary, item.details, item.severity, item.ticket_id)
    for item in _hub.list_model_release_records(project_root=root):
        title = "模型回滚" if item.rolled_back else "模型发布"
        add(item.release_id, item.rolled_back_at or item.released_at, "模型发布", title, item.model_path, item.stage, item.release_signature)
    for item in _hub.list_dataset_version_snapshots(project_root=root):
        add(
            item.snapshot_id,
            item.created_at,
            "数据版本",
            item.dataset_name,
            f"质量评分 {item.score:.1f}，样本 {item.sample_count}",
            "已记录",
            item.image_dir,
        )
    for item in _hub.list_alert_tickets(project_root=root):
        add(item.ticket_id, item.updated_at or item.created_at, "告警工单", item.rule_name or item.category or "告警工单", item.note, item.status, item.ticket_id)
    for item in _hub.list_log_anomaly_reports(project_root=root):
        add(item.report_id, item.generated_at, "日志异常", "日志异常智能归类", f"来源 {item.source_count} 个，扫描 {item.total_lines} 行", "已生成", item.markdown_path)
    for item in _hub.list_offline_diagnostic_packages(project_root=root):
        add(item.package_id, item.created_at, "诊断包", "离线诊断包", f"问题 {item.issue_count} 项，脱敏 {item.redaction_count} 次", "已生成", item.zip_path)
    for item in _hub.list_protected_diagnostic_packages(project_root=root):
        add(item.package_id, item.created_at, "加密诊断包", "访问码保护诊断包", item.access_code_hint, "已生成", item.protected_path)
    for item in _hub.list_model_release_observations(project_root=root):
        add(item.observation_id, item.generated_at, "上线观察", item.window_label, item.verdict, item.status, item.report_path)
    for item in _hub.list_model_rollback_approvals(project_root=root):
        add(
            item.approval_id,
            item.executed_at or item.updated_at or item.created_at,
            "回滚审批",
            f"{item.window_label or '上线观察'}回滚审批",
            item.reason or item.risk_verdict,
            item.status,
            item.report_path or item.rollback_target_model,
        )
    for item in _hub.list_model_release_risk_assessments(project_root=root):
        add(item.assessment_id, item.generated_at, "发布风险", f"{item.risk_level}风险", f"风险分 {item.risk_score:.1f}", "已评估", item.report_path)
    for item in _hub.list_remote_assistance_advices(project_root=root):
        add(item.advice_id, item.imported_at, "远程协助", "远程协助建议", f"建议 {item.suggestion_count} 条", item.status, item.report_path)
    for item in _hub.list_remote_advice_sla_events(project_root=root):
        add(item.event_id, item.created_at, "SLA联动", item.event_type, item.summary, item.status, item.report_path)
    for item in _hub.list_production_duty_daily_reports(project_root=root):
        add(item.report_id, item.generated_at, "值班日报", item.report_date, f"未闭环工单 {item.open_ticket_total} 个，运行守护 {item.runtime_guard_total} 次", "已生成", item.markdown_path)
    for item in _list_ops_center_storage_tiering_records_impl(project_root=root):
        add(
            item.tiering_id,
            item.created_at,
            "冷热分层",
            f"热层 {item.hot_file_total} / 冷层 {item.cold_file_total}",
            f"归档 {_hub._format_bytes(item.cold_bytes)}",
            "已归档",
            item.markdown_path or item.archive_zip_path,
        )
    for item in _list_ops_correlation_reports_impl(project_root=root):
        add(item.report_id, item.generated_at, "三方分析", item.verdict, item.model_path, "已生成", item.markdown_path)
    for item in _hub.list_field_inspection_tasks(project_root=root):
        add(item.task_id, item.created_at, "现场巡检", item.template_name, f"通过 {item.passed}，未通过 {item.failed}，提醒 {item.warnings}", item.status, item.report_path)
    for item in _hub.list_multi_site_batch_tasks(project_root=root):
        add(
            item.task_id,
            item.created_at,
            "多站点批量任务",
            item.task_type,
            f"成功 {item.success_count} / 失败 {item.failed_count} / 总计 {item.total_sites}",
            "已完成" if not item.failed_count else "有失败",
            item.report_path,
        )
    for item in _hub.list_multi_site_ops_overview(project_root=root):
        add(item.site_id, item.generated_at, "多站点总览", item.site_name, f"风险分 {item.risk_score:.1f}", item.risk_level, item.project_root)

    if event_type and event_type not in {"全部", "all"}:
        events = [item for item in events if item.event_type == event_type]
    start_dt = _hub._parse_time(str(start_at)) if start_at else None
    end_dt = _hub._parse_time(str(end_at)) if end_at else None
    if isinstance(start_at, datetime):
        start_dt = start_at
    if isinstance(end_at, datetime):
        end_dt = end_at
    if start_dt:
        events = [item for item in events if (_hub._parse_time(item.occurred_at) or datetime.min) >= start_dt]
    if end_dt:
        events = [item for item in events if (_hub._parse_time(item.occurred_at) or datetime.min) <= end_dt]
    events = sorted(events, key=lambda item: item.occurred_at, reverse=True)
    return events[:limit] if limit else events
