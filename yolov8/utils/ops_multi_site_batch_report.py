"""Reporting and export helpers for multi-site batch jobs."""

from __future__ import annotations

from importlib import import_module

from yolov8.utils.ops_multi_site_batch_shared import (
    MultiSiteBatchReportExportBundle,
    MultiSiteBatchReportRow,
    MultiSiteBatchReportSummary,
    MultiSiteBatchTaskRecord,
    Path,
    _get_project_root,
    _html_from_markdown,
    _list_records_from_index,
    _multi_site_batch_report_path,
    _now_text,
    _ops_center_dir,
    _parse_time,
    _read_list_payload,
    _to_float,
    _write_json,
    _write_list_payload,
    _write_pdf_report,
    asdict,
    datetime,
    shutil,
    timedelta,
)

__all__ = [
    "list_multi_site_batch_report_summaries",
    "build_multi_site_batch_report_summary",
    "export_multi_site_batch_report_bundle",
]


def _batch_api():
    return import_module("yolov8.utils.ops_feature_hub")

def list_multi_site_batch_report_summaries(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[MultiSiteBatchReportSummary]:
    """读取多站点批量任务汇总报告。"""

    records = _list_records_from_index(_multi_site_batch_report_path(project_root), "reports", MultiSiteBatchReportSummary)
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records

def build_multi_site_batch_report_summary(
    *,
    project_root: str | Path | None = None,
    task_type: str = "",
    site_group: str = "",
    days: int = 30,
) -> MultiSiteBatchReportSummary:
    """汇总多站点批量执行记录，生成成功率、失败原因与站点分布报告。"""

    root = _get_project_root(project_root)
    start_dt = datetime.now() - timedelta(days=max(int(days or 1), 1) - 1)
    records = _batch_api().list_multi_site_batch_tasks(project_root=root)
    normalized_type = str(task_type or "").strip().lower()
    normalized_group = str(site_group or "").strip()
    filtered: list[MultiSiteBatchTaskRecord] = []
    for item in records:
        created_dt = _parse_time(item.created_at)
        if created_dt is not None and created_dt < start_dt:
            continue
        if normalized_type and item.task_type != normalized_type:
            continue
        if normalized_group and normalized_group not in {"全部站点", "全部分组"} and item.site_group != normalized_group:
            continue
        filtered.append(item)

    total_sites = sum(int(item.total_sites or 0) for item in filtered)
    total_success = sum(int(item.success_count or 0) for item in filtered)
    total_failures = sum(int(item.failed_count or 0) for item in filtered)
    success_rate = round((total_success / total_sites) * 100.0, 2) if total_sites else 0.0
    duration_values = [_to_float(getattr(item, "duration_seconds", 0.0)) for item in filtered if _to_float(getattr(item, "duration_seconds", 0.0)) > 0]
    avg_duration = round(sum(duration_values) / len(duration_values), 3) if duration_values else 0.0

    failure_counter: dict[str, int] = {}
    group_distribution: dict[str, int] = {}
    task_type_distribution: dict[str, int] = {}
    rows: list[MultiSiteBatchReportRow] = []
    for item in filtered:
        group_key = str(item.site_group or "全部站点")
        group_distribution[group_key] = group_distribution.get(group_key, 0) + int(item.total_sites or 0)
        task_type_distribution[item.task_type] = task_type_distribution.get(item.task_type, 0) + 1
        top_failure_reason = ""
        for sub_item in item.items:
            if isinstance(sub_item, dict):
                status_text = str(sub_item.get("status", ""))
                reason = str(sub_item.get("summary") or sub_item.get("task_result") or "未知失败").strip()
            else:
                status_text = str(getattr(sub_item, "status", ""))
                reason = str(getattr(sub_item, "summary", "") or getattr(sub_item, "task_result", "") or "未知失败").strip()
            if status_text != "失败":
                continue
            failure_counter[reason] = failure_counter.get(reason, 0) + 1
            if not top_failure_reason:
                top_failure_reason = reason
        rows.append(
            MultiSiteBatchReportRow(
                task_id=item.task_id,
                created_at=item.created_at,
                task_type=item.task_type,
                site_group=group_key,
                total_sites=int(item.total_sites or 0),
                success_rate=round((int(item.success_count or 0) / max(int(item.total_sites or 0), 1)) * 100.0, 2) if int(item.total_sites or 0) else 0.0,
                failed_count=int(item.failed_count or 0),
                duration_seconds=_to_float(getattr(item, "duration_seconds", 0.0)),
                top_failure_reason=top_failure_reason,
                report_path=item.report_path,
            )
        )

    failure_reasons = [
        {"reason": reason, "count": count}
        for reason, count in sorted(failure_counter.items(), key=lambda pair: (-pair[1], pair[0]))[:10]
    ]
    report_id = f"multi_site_batch_summary_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = _ops_center_dir(root) / "multi_site_batch_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{report_id}.md"
    json_path = report_dir / f"{report_id}.json"
    lines = [
        "# 多站点批量任务汇总报告",
        "",
        f"- 生成时间：{_now_text()}",
        f"- 统计周期：近 {max(int(days or 1), 1)} 天",
        f"- 任务类型筛选：{normalized_type or '全部类型'}",
        f"- 站点分组筛选：{normalized_group or '全部站点'}",
        f"- 任务数：{len(filtered)}",
        f"- 覆盖站点数：{total_sites}",
        f"- 整体成功率：{success_rate:.2f}%",
        f"- 失败总数：{total_failures}",
        f"- 平均耗时：{avg_duration:.2f} 秒",
        "",
        "## Top 失败原因",
    ]
    if failure_reasons:
        for item in failure_reasons:
            lines.append(f"- {item['reason']}：{item['count']} 次")
    else:
        lines.append("- 当前周期没有批量失败记录。")
    lines.extend(["", "## 站点分布"])
    if group_distribution:
        for group_name, count in sorted(group_distribution.items(), key=lambda pair: (-pair[1], pair[0])):
            lines.append(f"- {group_name}：{count} 站次")
    else:
        lines.append("- 暂无批量执行记录。")
    lines.extend(["", "## 最近任务"])
    for row in rows[:20]:
        lines.append(
            f"- {row.created_at} | {row.task_type} | {row.site_group} | 成功率 {row.success_rate:.2f}% | "
            f"失败 {row.failed_count} | 耗时 {row.duration_seconds:.2f} 秒 | {row.top_failure_reason or '无'}"
        )
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    payload = {
        "report_id": report_id,
        "generated_at": _now_text(),
        "task_count": len(filtered),
        "total_sites": total_sites,
        "success_rate": success_rate,
        "total_failures": total_failures,
        "avg_duration_seconds": avg_duration,
        "latest_task_id": filtered[0].task_id if filtered else "",
        "markdown_path": str(markdown_path),
        "json_path": str(json_path),
        "failure_reasons": failure_reasons,
        "group_distribution": group_distribution,
        "task_type_distribution": task_type_distribution,
        "rows": [asdict(item) for item in rows[:100]],
    }
    _write_json(json_path, payload)
    index_rows = _read_list_payload(_multi_site_batch_report_path(root), "reports")
    index_rows.insert(0, payload)
    _write_list_payload(_multi_site_batch_report_path(root), "reports", index_rows[:100])
    return MultiSiteBatchReportSummary(**payload)

def export_multi_site_batch_report_bundle(
    *,
    project_root: str | Path | None = None,
    task_type: str = "",
    site_group: str = "",
    days: int = 30,
    output_dir: str | Path | None = None,
) -> MultiSiteBatchReportExportBundle:
    """导出含月视图、失败根因、站点分布的批量任务 HTML/PDF 报告。"""

    root = _get_project_root(project_root)
    summary = _batch_api().build_multi_site_batch_report_summary(
        project_root=root,
        task_type=task_type,
        site_group=site_group,
        days=days,
    )
    calendar_entries = _batch_api().build_multi_site_batch_calendar(
        project_root=root,
        days=days,
        site_group=site_group,
    )
    report_id = f"multi_site_batch_export_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    export_root = Path(output_dir) if output_dir else _ops_center_dir(root) / "multi_site_batch_report_exports"
    export_root.mkdir(parents=True, exist_ok=True)
    bundle_dir = export_root / report_id
    bundle_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = bundle_dir / "批量任务汇总导出.md"
    html_path = bundle_dir / "批量任务汇总导出.html"
    pdf_path = bundle_dir / "批量任务汇总导出.pdf"
    json_path = bundle_dir / "multi_site_batch_report_export.json"

    day_stats: dict[str, dict[str, int]] = {}
    for entry in calendar_entries:
        payload = entry if isinstance(entry, dict) else asdict(entry)
        date_label = str(payload.get("date_label", "") or "")
        if not date_label:
            continue
        stats = day_stats.setdefault(date_label, {"total": 0, "retry": 0, "history": 0})
        stats["total"] += 1
        entry_type = str(payload.get("entry_type", "") or "")
        if entry_type == "队列/重试":
            stats["retry"] += 1
        elif entry_type == "历史执行":
            stats["history"] += 1

    lines = [
        "# 多站点批量任务导出报告",
        "",
        f"- 导出时间：{_now_text()}",
        f"- 来源汇总：{summary.report_id}",
        f"- 统计周期：近 {max(int(days or 1), 1)} 天",
        f"- 任务类型筛选：{task_type or '全部类型'}",
        f"- 站点分组筛选：{site_group or '全部站点'}",
        f"- 任务数：{summary.task_count}",
        f"- 覆盖站次：{summary.total_sites}",
        f"- 整体成功率：{summary.success_rate:.2f}%",
        f"- 失败总数：{summary.total_failures}",
        f"- 平均耗时：{summary.avg_duration_seconds:.2f} 秒",
        "",
        "## 月视图摘要",
    ]
    if day_stats:
        for date_label, stats in sorted(day_stats.items())[:62]:
            lines.append(
                f"- {date_label}：总任务 {int(stats['total'])}，重试 {int(stats['retry'])}，历史执行 {int(stats['history'])}"
            )
    else:
        lines.append("- 当前筛选下暂无月视图数据。")
    lines.extend(["", "## Top 失败根因"])
    if summary.failure_reasons:
        for item in summary.failure_reasons:
            lines.append(f"- {item.get('reason', '未知失败')}：{int(item.get('count', 0) or 0)} 次")
    else:
        lines.append("- 当前周期没有失败记录。")
    lines.extend(["", "## 站点分布"])
    if summary.group_distribution:
        for group_name, count in sorted(summary.group_distribution.items(), key=lambda pair: (-pair[1], pair[0])):
            lines.append(f"- {group_name}：{count} 站次")
    else:
        lines.append("- 暂无站点分布数据。")
    lines.extend(["", "## 日历事件"])
    if calendar_entries:
        for entry in calendar_entries[:120]:
            payload = entry if isinstance(entry, dict) else asdict(entry)
            lines.append(
                f"- {payload.get('date_label', '-')} {payload.get('time_label', '-')}"
                f" | {payload.get('entry_type', '-')}"
                f" | {payload.get('title', '-')}"
                f" | 状态 {payload.get('status', '-')}"
                f" | 分组 {payload.get('site_group', '-')}"
                f" | 优先级 {payload.get('priority', 5)}"
            )
    else:
        lines.append("- 暂无日历事件。")
    lines.extend(["", "## 最近任务"])
    if summary.rows:
        for row in summary.rows[:50]:
            payload = row if isinstance(row, dict) else asdict(row)
            lines.append(
                f"- {payload.get('created_at', '-')}"
                f" | {payload.get('task_type', '-')}"
                f" | {payload.get('site_group', '-')}"
                f" | 成功率 {float(payload.get('success_rate', 0.0)):.2f}%"
                f" | 失败 {int(payload.get('failed_count', 0) or 0)}"
                f" | 耗时 {float(payload.get('duration_seconds', 0.0)):.2f} 秒"
                f" | {payload.get('top_failure_reason', '') or '无'}"
            )
    else:
        lines.append("- 当前筛选下暂无历史执行任务。")

    manifest_text = "\n".join(lines).rstrip() + "\n"
    manifest_path.write_text(manifest_text, encoding="utf-8")
    html_path.write_text(_html_from_markdown(manifest_text, "多站点批量任务导出报告"), encoding="utf-8")
    _write_pdf_report(pdf_path, "多站点批量任务导出报告", [line for line in manifest_text.splitlines() if line.strip()])

    copied_files: list[str] = []
    for path_text in (summary.markdown_path, summary.json_path):
        path = Path(path_text) if path_text else None
        if path and path.is_file():
            target = bundle_dir / path.name
            shutil.copy2(path, target)
            copied_files.append(str(target))
    _write_json(
        json_path,
        {
            "exported_at": _now_text(),
            "source_summary": asdict(summary),
            "calendar_entries": [entry if isinstance(entry, dict) else asdict(entry) for entry in calendar_entries],
            "month_stats": day_stats,
            "copied_files": copied_files,
        },
    )
    zip_path = shutil.make_archive(str(bundle_dir), "zip", bundle_dir)
    return MultiSiteBatchReportExportBundle(
        bundle_dir=str(bundle_dir),
        manifest_path=str(manifest_path),
        html_path=str(html_path),
        pdf_path=str(pdf_path),
        json_path=str(json_path),
        zip_path=zip_path,
        report_id=summary.report_id,
        task_count=summary.task_count,
    )
