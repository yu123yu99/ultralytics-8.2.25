"""运维治理中的交付、历史与审计能力。"""

from __future__ import annotations

import csv
import shutil
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import yolov8.utils.ops_feature_hub as _hub
from yolov8.utils.ops_feature_hub import (
    CameraHealthHistoryBucket,
    CameraHealthRecord,
    FieldAcceptanceScoreExportBundle,
    FieldAcceptanceScoreReport,
    ProductionAuditReport,
)
from yolov8.utils.ops_operator import resolve_ops_operator

__all__ = [
    "build_camera_health_history_view",
    "export_camera_health_history_view",
    "export_production_audit_report",
    "generate_field_acceptance_score_report",
    "list_field_acceptance_score_reports",
    "update_field_acceptance_score_report",
    "archive_field_acceptance_score_report",
    "export_field_acceptance_score_bundle",
]


def _camera_health_bucket_label(period: str, checked_at: datetime) -> tuple[str, str]:
    normalized = "weekly" if str(period).lower().startswith("week") else "daily"
    if normalized == "weekly":
        year, week, _ = checked_at.isocalendar()
        return f"{year}-第{week:02d}周", normalized
    return checked_at.strftime("%Y-%m-%d"), normalized


def build_camera_health_history_view(
    *,
    project_root: str | Path | None = None,
    period: str = "daily",
    camera_id: str | None = None,
    bucket_limit: int = 30,
) -> dict[str, Any]:
    snapshots = _hub.list_camera_health_snapshots(project_root=project_root)
    selected_camera = str(camera_id or "").strip()
    buckets: dict[str, dict[str, Any]] = {}
    latest_records: list[CameraHealthRecord] = []
    latest_checked_at = ""
    for snapshot in reversed(snapshots):
        checked_at = _hub._parse_time(snapshot.get("checked_at", ""))
        if checked_at is None:
            continue
        records = [
            item
            for item in (snapshot.get("records", []) or [])
            if not selected_camera or item.camera_id == selected_camera
        ]
        if not records:
            continue
        if snapshot.get("checked_at", "") > latest_checked_at:
            latest_checked_at = snapshot.get("checked_at", "")
            latest_records = list(records)
        bucket_label, normalized = _camera_health_bucket_label(period, checked_at)
        bucket = buckets.setdefault(
            bucket_label,
            {
                "period": normalized,
                "bucket_label": bucket_label,
                "start_at": snapshot.get("checked_at", ""),
                "end_at": snapshot.get("checked_at", ""),
                "scores": [],
                "fps_values": [],
                "drop_count": 0,
                "offline_count": 0,
                "degrade_action_count": 0,
                "camera_ids": set(),
                "sample_count": 0,
            },
        )
        bucket["start_at"] = min(bucket["start_at"], snapshot.get("checked_at", ""))
        bucket["end_at"] = max(bucket["end_at"], snapshot.get("checked_at", ""))
        bucket["sample_count"] += 1
        for record in records:
            bucket["scores"].append(float(record.score or 0.0))
            bucket["fps_values"].append(float(record.fps or 0.0))
            bucket["drop_count"] += int(record.drop_count or 0)
            if not record.online or record.status in {"离线", "未上报", "信号中断"}:
                bucket["offline_count"] += 1
            if record.degrade_action and not record.degrade_action.startswith("无需"):
                bucket["degrade_action_count"] += 1
            bucket["camera_ids"].add(record.camera_id)
    bucket_rows: list[CameraHealthHistoryBucket] = []
    for payload in sorted(
        buckets.values(),
        key=lambda item: (item.get("end_at", ""), item.get("bucket_label", "")),
        reverse=True,
    )[:bucket_limit]:
        scores = payload.pop("scores", [])
        fps_values = payload.pop("fps_values", [])
        camera_ids = payload.pop("camera_ids", set())
        bucket_rows.append(
            CameraHealthHistoryBucket(
                bucket_label=str(payload.get("bucket_label") or ""),
                start_at=str(payload.get("start_at") or ""),
                end_at=str(payload.get("end_at") or ""),
                sample_count=int(payload.get("sample_count", 0) or 0),
                camera_count=len(camera_ids),
                average_score=round(sum(scores) / max(len(scores), 1), 2),
                average_fps=round(sum(fps_values) / max(len(fps_values), 1), 2),
                drop_count=int(payload.get("drop_count", 0) or 0),
                offline_count=int(payload.get("offline_count", 0) or 0),
                degrade_action_count=int(payload.get("degrade_action_count", 0) or 0),
            )
        )
    latest_records.sort(key=lambda item: item.score)
    return {
        "period": "weekly" if str(period).lower().startswith("week") else "daily",
        "camera_id": selected_camera,
        "bucket_rows": bucket_rows,
        "latest_records": latest_records,
        "camera_options": _hub.list_camera_health_camera_options(project_root=project_root),
        "latest_checked_at": latest_checked_at,
        "summary": (
            f"周期统计 {len(bucket_rows)} 条，最新快照 {latest_checked_at or '暂无'}，"
            f"当前筛选摄像头：{selected_camera or '全部摄像头'}"
        ),
    }


def export_camera_health_history_view(
    *,
    project_root: str | Path | None = None,
    period: str = "daily",
    camera_id: str | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, str]:
    root = _hub._get_project_root(project_root)
    view = build_camera_health_history_view(
        project_root=root,
        period=period,
        camera_id=camera_id,
    )
    normalized = view.get("period", "daily")
    selected_camera = str(camera_id or "").strip() or "all"
    out_dir = Path(output_dir) if output_dir else _hub._ops_center_dir(root) / "camera_health_history_exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    export_id = f"camera_history_{normalized}_{_hub._slug(selected_camera, 'all')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    markdown_path = out_dir / f"{export_id}.md"
    csv_path = out_dir / f"{export_id}.csv"
    json_path = out_dir / f"{export_id}.json"
    lines = [
        "# 摄像头健康历史中心导出",
        "",
        f"- 导出时间：{_hub._now_text()}",
        f"- 周期维度：{'按周' if normalized == 'weekly' else '按日'}",
        f"- 摄像头：{selected_camera or '全部摄像头'}",
        f"- 摘要：{view.get('summary', '-')}",
        "",
        "## 趋势",
        "",
    ]
    for row in view.get("bucket_rows", []):
        lines.append(
            f"- {row.bucket_label} | 平均评分 {row.average_score:.1f} | 平均 FPS {row.average_fps:.1f} | "
            f"掉帧 {row.drop_count} | 断流/离线 {row.offline_count} | 降级动作 {row.degrade_action_count}"
        )
    if not view.get("bucket_rows"):
        lines.append("- 暂无可导出的趋势记录。")
    lines.extend(["", "## 最新快照", ""])
    for record in view.get("latest_records", []):
        lines.append(
            f"- {record.checked_at} | {record.camera_label} | 评分 {record.score:.1f} | "
            f"状态 {record.status} | FPS {record.fps:.1f} | 降级动作 {record.degrade_action}"
        )
    if not view.get("latest_records"):
        lines.append("- 暂无快照记录。")
    markdown_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["周期", "平均评分", "平均FPS", "掉帧", "断流/离线", "降级动作", "摄像头数", "样本数"])
        for row in view.get("bucket_rows", []):
            writer.writerow(
                [
                    row.bucket_label,
                    f"{row.average_score:.2f}",
                    f"{row.average_fps:.2f}",
                    row.drop_count,
                    row.offline_count,
                    row.degrade_action_count,
                    row.camera_count,
                    row.sample_count,
                ]
            )
    _hub._write_json(
        json_path,
        {
            "period": normalized,
            "camera_id": selected_camera,
            "summary": view.get("summary", ""),
            "bucket_rows": [asdict(row) for row in view.get("bucket_rows", [])],
            "latest_records": [asdict(row) for row in view.get("latest_records", [])],
        },
    )
    return {
        "markdown_path": str(markdown_path),
        "csv_path": str(csv_path),
        "json_path": str(json_path),
    }


def export_production_audit_report(
    *,
    project_root: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> ProductionAuditReport:
    root = _hub._get_project_root(project_root)
    generated_at = _hub._now_text()
    report_id = f"production_audit_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = Path(output_dir) if output_dir else _hub._ops_center_dir(root) / "production_audit_reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    releases = _hub.list_model_release_records(project_root=root)
    tickets = _hub.list_alert_tickets(project_root=root)
    backups = _hub.list_site_backup_records(project_root=root)
    restores = _hub.list_site_restore_events(project_root=root)
    default_operator = resolve_ops_operator()
    events: list[dict[str, Any]] = []
    for item in releases:
        approver = item.approved_by or item.operator or default_operator
        events.append(
            {
                "time": item.rolled_back_at or item.released_at,
                "type": "模型回滚" if item.rolled_back else "模型发布",
                "summary": f"{Path(item.model_path).name} | 审批人 {approver} | 签名 {item.release_signature or '-'}",
                "note": item.rollback_reason if item.rolled_back else item.note,
            }
        )
    for item in tickets:
        events.append(
            {
                "time": item.updated_at or item.created_at,
                "type": "工单处置",
                "summary": f"{item.ticket_id} | {item.rule_name or item.category or '-'} | 状态 {item.status}",
                "note": item.note,
            }
        )
    for item in backups:
        events.append(
            {
                "time": item.created_at,
                "type": "站点备份",
                "summary": f"{item.backup_id} | 文件 {item.file_count} 个 | 签名 {item.signature or '-'}",
                "note": item.note,
            }
        )
    for item in restores:
        events.append(
            {
                "time": str(item.get("restored_at", "")),
                "type": "备份恢复",
                "summary": f"{item.get('backup_id', '-')} | 恢复 {len(item.get('restored', []) or [])} 项",
                "note": "、".join(item.get("restored", []) or []),
            }
        )
    events = sorted(events, key=lambda item: str(item.get("time", "")), reverse=True)

    markdown_path = out_dir / f"{report_id}.md"
    json_path = out_dir / f"{report_id}.json"
    lines = [
        "# 生产审计报告",
        "",
        f"- 生成时间: {generated_at}",
        f"- 事件总数: {len(events)}",
        f"- 模型发布/回滚: {len(releases)}",
        f"- 工单处置: {len(tickets)}",
        f"- 站点备份: {len(backups)}",
        f"- 备份恢复: {len(restores)}",
        "",
        "## 审计时间线",
    ]
    lines.extend(
        f"- {item.get('time', '-')} | {item.get('type', '-')} | {item.get('summary', '-')} | {item.get('note', '-') or '-'}"
        for item in events
    )
    if not events:
        lines.append("- 暂无可导出的生产审计事件。")
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _hub._write_json(json_path, {"report_id": report_id, "generated_at": generated_at, "events": events})
    return ProductionAuditReport(
        report_id=report_id,
        generated_at=generated_at,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
        event_count=len(events),
    )


def generate_field_acceptance_score_report(
    *,
    project_root: str | Path | None = None,
) -> FieldAcceptanceScoreReport:
    """整合健康、模型、排程、SLA 与备份状态，生成一键验收评分。"""

    root = _hub._get_project_root(project_root)
    generated_at = _hub._now_text()
    report_id = f"field_acceptance_score_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    overview = _hub.build_multi_site_ops_overview(project_root=root, persist=False)
    schedules = _hub.list_multi_site_batch_schedules(project_root=root)
    queues = _hub.list_multi_site_batch_queue_items(project_root=root, limit=200)
    sla_events = _hub.list_remote_advice_sla_events(project_root=root, limit=200)
    backups = _hub.list_site_backup_records(project_root=root)[:30]
    models = _hub.list_unified_models(project_root=root)

    checks: list[dict[str, Any]] = []

    def add_check(name: str, status: str, score_delta: float, detail: str, suggestion: str = "") -> None:
        checks.append(
            {
                "name": name,
                "status": status,
                "score_delta": round(score_delta, 2),
                "detail": detail,
                "suggestion": suggestion,
            }
        )

    high_risk_sites = [item for item in overview if _hub._to_float(item.risk_score) >= 70]
    health_status = "通过" if not high_risk_sites else "需复核"
    add_check(
        "健康检查",
        health_status,
        -min(len(high_risk_sites) * 8.0, 25.0),
        f"站点 {len(overview)} 个，高风险 {len(high_risk_sites)} 个。",
        "建议先处理高风险站点后再进行交付验收。" if high_risk_sites else "多站点健康状态满足验收要求。",
    )

    model_status = "通过" if models or any(str(item.latest_model or "").strip() for item in overview) else "未配置"
    add_check(
        "模型版本",
        model_status,
        0.0 if model_status == "通过" else -20.0,
        f"模型库记录 {len(models)} 个，站点默认模型 {sum(1 for item in overview if str(item.latest_model or '').strip())} 个。",
        "建议先在模型库登记并设定生产默认模型。" if model_status != "通过" else "模型资产已可追溯。",
    )

    waiting_queues = [item for item in queues if item.status in {"排队中", "待重试", "资源等待", "已暂停"}]
    schedule_status = "通过" if schedules and not waiting_queues else "需复核"
    add_check(
        "排程状态",
        schedule_status,
        -min(len(waiting_queues) * 3.0, 15.0) if waiting_queues else (0.0 if schedules else -8.0),
        f"排程 {len(schedules)} 条，待处理队列 {len(waiting_queues)} 条。",
        "建议处理失败重试、资源等待或暂停队列。" if waiting_queues else "排程中心状态满足验收要求。",
    )

    overdue_sla = [item for item in sla_events if item.event_type == "逾期升级"]
    sla_status = "通过" if not overdue_sla else "逾期"
    add_check(
        "SLA 状态",
        sla_status,
        -min(len(overdue_sla) * 6.0, 20.0),
        f"SLA 联动 {len(sla_events)} 条，逾期升级 {len(overdue_sla)} 条。",
        "建议先完成逾期工单处置或补充交接说明。" if overdue_sla else "暂无 SLA 逾期升级。",
    )

    backup_status = "通过" if backups else "未备份"
    add_check(
        "备份状态",
        backup_status,
        0.0 if backups else -12.0,
        f"最近备份记录 {len(backups)} 条。",
        "建议执行站点级配置备份后再交付。" if not backups else "备份记录可用于换机恢复。",
    )

    score = max(0.0, min(100.0, 100.0 + sum(_hub._to_float(item["score_delta"]) for item in checks)))
    grade = "优秀" if score >= 90 else "合格" if score >= 75 else "需整改"
    suggestions = [str(item["suggestion"]) for item in checks if str(item.get("suggestion", "")).strip() and item["status"] not in {"通过"}]
    if not suggestions:
        suggestions.append("验收评分良好，建议导出报告并归档。")

    report_dir = _hub._ops_center_dir(root) / "field_acceptance_scores"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{report_id}.md"
    html_path = report_dir / f"{report_id}.html"
    pdf_path = report_dir / f"{report_id}.pdf"
    json_path = report_dir / f"{report_id}.json"
    lines = [
        "# 交付验收自动化评分报告",
        "",
        f"- 生成时间：{generated_at}",
        f"- 验收评分：{score:.1f}",
        f"- 评级：{grade}",
        "",
        "## 检查项",
    ]
    for item in checks:
        lines.append(f"- {item['name']}：{item['status']}，扣分 {abs(_hub._to_float(item['score_delta'])):.1f}，{item['detail']}")
    lines.extend(["", "## 建议", *[f"- {item}" for item in suggestions]])
    markdown_text = "\n".join(lines).rstrip() + "\n"
    markdown_path.write_text(markdown_text, encoding="utf-8")
    html_path.write_text(_hub._html_from_markdown(markdown_text, "交付验收自动化评分报告"), encoding="utf-8")
    _hub._write_pdf_report(pdf_path, "交付验收自动化评分报告", [line for line in markdown_text.splitlines() if line.strip()])
    record = FieldAcceptanceScoreReport(
        report_id=report_id,
        generated_at=generated_at,
        score=round(score, 2),
        grade=grade,
        health_status=health_status,
        model_status=model_status,
        schedule_status=schedule_status,
        sla_status=sla_status,
        backup_status=backup_status,
        markdown_path=str(markdown_path),
        html_path=str(html_path),
        pdf_path=str(pdf_path),
        json_path=str(json_path),
        checks=checks,
        suggestions=suggestions,
        archived=False,
    )
    _hub._write_json(json_path, asdict(record))
    rows = _hub._read_list_payload(_field_acceptance_score_path(root), "reports")
    rows.insert(0, asdict(record))
    _hub._write_list_payload(_field_acceptance_score_path(root), "reports", rows[:100])
    return record


def list_field_acceptance_score_reports(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[FieldAcceptanceScoreReport]:
    """读取交付验收评分报告。"""

    records = _hub._list_records_from_index(_field_acceptance_score_path(project_root), "reports", FieldAcceptanceScoreReport)
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


def update_field_acceptance_score_report(
    report_id: str,
    *,
    project_root: str | Path | None = None,
    archived: bool | None = None,
    archived_at: str | None = None,
    archive_dir: str | Path | None = None,
) -> FieldAcceptanceScoreReport:
    """更新交付验收评分台账中的归档状态。"""

    root = _hub._get_project_root(project_root)
    path = _field_acceptance_score_path(root)
    rows = _hub._read_list_payload(path, "reports")
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or str(row.get("report_id", "")) != str(report_id):
            continue
        if archived is not None:
            row["archived"] = bool(archived)
        if archived_at is not None:
            row["archived_at"] = str(archived_at)
        if archive_dir is not None:
            row["archive_dir"] = str(archive_dir)
        rows[index] = row
        _hub._write_list_payload(path, "reports", rows)
        json_path = Path(str(row.get("json_path") or ""))
        if json_path.is_file():
            payload = _hub._read_json(json_path, {})
            if isinstance(payload, dict):
                payload.update(
                    {
                        "archived": row.get("archived", False),
                        "archived_at": row.get("archived_at", ""),
                        "archive_dir": row.get("archive_dir", ""),
                    }
                )
                _hub._write_json(json_path, payload)
        return FieldAcceptanceScoreReport(**row)
    raise ValueError(f"未找到交付验收评分报告: {report_id}")


def archive_field_acceptance_score_report(
    report_id: str,
    *,
    project_root: str | Path | None = None,
) -> FieldAcceptanceScoreReport:
    """归档一条交付验收评分报告，并复制 Markdown/HTML/PDF/JSON 文件。"""

    root = _hub._get_project_root(project_root)
    record = next(
        (item for item in list_field_acceptance_score_reports(project_root=root) if item.report_id == report_id),
        None,
    )
    if record is None:
        raise ValueError(f"未找到交付验收评分报告: {report_id}")
    archive_dir = _hub._ops_center_dir(root) / "field_acceptance_scores" / "archive" / report_id
    archive_dir.mkdir(parents=True, exist_ok=True)
    for path_text in (record.markdown_path, record.html_path, record.pdf_path, record.json_path):
        path = Path(path_text) if path_text else None
        if path and path.is_file():
            shutil.copy2(path, archive_dir / path.name)
    return update_field_acceptance_score_report(
        report_id,
        project_root=root,
        archived=True,
        archived_at=_hub._now_text(),
        archive_dir=archive_dir,
    )


def export_field_acceptance_score_bundle(
    report_ids: list[str] | tuple[str, ...],
    *,
    project_root: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> FieldAcceptanceScoreExportBundle:
    """导出验收评分历史台账，产出 Markdown/HTML/PDF/JSON/ZIP。"""

    root = _hub._get_project_root(project_root)
    selected_ids = {str(report_id) for report_id in report_ids if str(report_id).strip()}
    selected = [
        item
        for item in list_field_acceptance_score_reports(project_root=root)
        if item.report_id in selected_ids
    ]
    if not selected:
        raise ValueError("未选择可导出的验收评分报告。")
    ordered = sorted(selected, key=lambda item: item.generated_at)
    bundle_root = Path(output_dir) if output_dir else _hub._ops_center_dir(root) / "field_acceptance_score_bundles"
    bundle_root.mkdir(parents=True, exist_ok=True)
    bundle_dir = bundle_root / f"field_acceptance_score_bundle_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = bundle_dir / "验收评分历史台账.md"
    html_path = bundle_dir / "验收评分历史台账.html"
    pdf_path = bundle_dir / "验收评分历史台账.pdf"
    json_path = bundle_dir / "field_acceptance_score_bundle.json"

    scores = [_hub._to_float(item.score) for item in ordered]
    avg_score = round(sum(scores) / len(scores), 2) if scores else 0.0
    lines = [
        "# 验收评分历史中心导出台账",
        "",
        f"- 导出时间：{_hub._now_text()}",
        f"- 报告数量：{len(ordered)}",
        f"- 平均评分：{avg_score:.2f}",
        f"- 最高评分：{max(scores):.2f}" if scores else "- 最高评分：0.00",
        f"- 最低评分：{min(scores):.2f}" if scores else "- 最低评分：0.00",
        f"- 已归档：{sum(1 for item in ordered if bool(item.archived))} 条",
        "",
        "## 趋势对比",
    ]
    previous_score: float | None = None
    for item in ordered:
        delta_text = "首次记录" if previous_score is None else f"{_hub._to_float(item.score) - previous_score:+.2f}"
        lines.append(
            f"- {item.generated_at} | {item.report_id} | 评分 {item.score:.2f} | 评级 {item.grade} | "
            f"趋势 {delta_text} | 健康 {item.health_status} | 排程 {item.schedule_status} | SLA {item.sla_status}"
        )
        previous_score = _hub._to_float(item.score)
    lines.extend(["", "## 报告明细"])

    report_payloads: list[dict[str, Any]] = []
    for item in ordered:
        report_dir = bundle_dir / item.report_id
        report_dir.mkdir(parents=True, exist_ok=True)
        copied_files: list[str] = []
        for path_text in (item.markdown_path, item.html_path, item.pdf_path, item.json_path):
            path = Path(path_text) if path_text else None
            if path and path.is_file():
                target = report_dir / path.name
                shutil.copy2(path, target)
                copied_files.append(str(target))
        lines.extend(
            [
                f"### {item.report_id}",
                "",
                f"- 生成时间：{item.generated_at}",
                f"- 评分：{item.score:.2f} / {item.grade}",
                f"- 健康：{item.health_status} | 模型：{item.model_status} | 排程：{item.schedule_status} | SLA：{item.sla_status} | 备份：{item.backup_status}",
                f"- 归档状态：{'已归档' if item.archived else '未归档'}",
                f"- 建议：{'；'.join(item.suggestions) or '暂无'}",
                "",
            ]
        )
        report_payloads.append(asdict(item) | {"copied_files": copied_files})

    manifest_text = "\n".join(lines).rstrip() + "\n"
    manifest_path.write_text(manifest_text, encoding="utf-8")
    html_path.write_text(_hub._html_from_markdown(manifest_text, "验收评分历史中心导出台账"), encoding="utf-8")
    _hub._write_pdf_report(pdf_path, "验收评分历史中心导出台账", [line for line in manifest_text.splitlines() if line.strip()])
    _hub._write_json(
        json_path,
        {
            "exported_at": _hub._now_text(),
            "report_count": len(ordered),
            "average_score": avg_score,
            "reports": report_payloads,
        },
    )
    zip_path = shutil.make_archive(str(bundle_dir), "zip", bundle_dir)
    return FieldAcceptanceScoreExportBundle(
        bundle_dir=str(bundle_dir),
        manifest_path=str(manifest_path),
        html_path=str(html_path),
        pdf_path=str(pdf_path),
        json_path=str(json_path),
        zip_path=zip_path,
        report_count=len(ordered),
    )


def _field_acceptance_score_path(project_root: str | Path | None = None) -> Path:
    return _hub._ops_center_dir(project_root) / _hub._FIELD_ACCEPTANCE_SCORE_FILE
