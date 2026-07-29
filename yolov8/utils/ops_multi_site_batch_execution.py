"""Execution engine for multi-site batch jobs."""

from __future__ import annotations

from yolov8.utils.ops_multi_site_batch_shared import (
    MultiSiteBatchTaskItem,
    MultiSiteBatchTaskRecord,
    Path,
    _collect_failure_categories_from_items,
    _get_project_root,
    _multi_site_batch_task_path,
    _now_text,
    _ops_center_dir,
    _read_list_payload,
    _resolve_multi_site_target_sites,
    _resolve_site_dataset_path,
    _resolve_site_group_name,
    _resolve_site_validation_model_path,
    _to_float,
    _write_list_payload,
    asdict,
    create_site_backup_package,
    datetime,
    execute_scheduled_validation_job,
    run_field_inspection_template,
    sync_multi_site_configuration,
)

__all__ = ["execute_multi_site_batch_task"]

def execute_multi_site_batch_task(
    task_type: str,
    *,
    project_root: str | Path | None = None,
    site_group: str = "",
    target_site_ids: list[str] | tuple[str, ...] | None = None,
    note: str = "",
    inspection_template: str = "delivery",
    include_weights: bool = True,
    validation_imgsz: int = 640,
    source_schedule_id: str = "",
    source_queue_id: str = "",
    attempt_index: int = 0,
    validate_runner=None,
) -> MultiSiteBatchTaskRecord:
    """按站点组批量执行同步、巡检、备份或验证任务。"""

    root = _get_project_root(project_root)
    normalized_type = str(task_type or "").strip().lower()
    if normalized_type not in {"sync", "inspection", "backup", "validate"}:
        raise ValueError("批量任务类型仅支持 sync / inspection / backup / validate。")
    sites = _resolve_multi_site_target_sites(
        project_root=root,
        site_group=site_group,
        target_site_ids=target_site_ids,
        enabled_only=True,
    )
    if not sites:
        raise ValueError("当前没有匹配的启用站点，无法执行批量任务。")

    started_dt = datetime.now()
    created_at = _now_text(started_dt)
    task_id = f"multi_site_batch_{normalized_type}_{started_dt.strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = _ops_center_dir(root) / "multi_site_batch_tasks"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{task_id}.md"
    items: list[MultiSiteBatchTaskItem] = []

    if normalized_type == "sync":
        records = sync_multi_site_configuration(
            project_root=root,
            target_site_ids=[item.site_id for item in sites],
            note=note or "通过多站点批量任务中心执行同步。",
        )
        record_map = {item.target_site_id: item for item in records}
        for site in sites:
            result = record_map.get(site.site_id)
            if result is None:
                items.append(
                    MultiSiteBatchTaskItem(
                        site_id=site.site_id,
                        site_name=site.site_name,
                        group_name=_resolve_site_group_name(site),
                        project_root=site.project_root,
                        status="失败",
                        summary="未生成同步记录",
                    )
                )
                continue
            items.append(
                MultiSiteBatchTaskItem(
                    site_id=site.site_id,
                    site_name=site.site_name,
                    group_name=_resolve_site_group_name(site),
                    project_root=site.project_root,
                    status=result.status,
                    summary=f"模型/策略/规则同步完成，校验值 {result.checksum_sha256[:8]}...",
                    report_path=result.report_path,
                    task_result=result.note,
                )
            )
    else:
        for site in sites:
            site_root = Path(site.project_root).resolve()
            try:
                if normalized_type == "inspection":
                    result = run_field_inspection_template(inspection_template, project_root=site_root)
                    summary = f"{result.template_name}：{result.status}"
                    report = result.report_path
                elif normalized_type == "backup":
                    result = create_site_backup_package(
                        project_root=site_root,
                        include_weights=include_weights,
                        note=note or "通过多站点批量任务中心执行备份。",
                    )
                    summary = f"备份完成，文件 {result.file_count} 个"
                    report = result.manifest_path or result.backup_dir
                else:
                    model_path = _resolve_site_validation_model_path(site_root)
                    dataset_path = _resolve_site_dataset_path(site_root)
                    if not model_path or not dataset_path:
                        raise ValueError("站点缺少模型路径或数据集路径，无法批量发起验证。")
                    result = execute_scheduled_validation_job(
                        model_path,
                        dataset_path,
                        imgsz=validation_imgsz,
                        project_root=site_root,
                        validate_runner=validate_runner,
                    )
                    metrics = dict(result.get("metrics") or {})
                    summary = (
                        "验证完成，"
                        f"mAP50 {_to_float(metrics.get('mAP50', metrics.get('map50', 0.0))):.4f} / "
                        f"Recall {_to_float(metrics.get('Recall', metrics.get('recall', 0.0))):.4f}"
                    )
                    report = str(getattr(result.get("bundle"), "markdown_path", "") or "")
                items.append(
                    MultiSiteBatchTaskItem(
                        site_id=site.site_id,
                        site_name=site.site_name,
                        group_name=_resolve_site_group_name(site),
                        project_root=site.project_root,
                        status="已完成",
                        summary=summary,
                        report_path=report,
                        task_result=summary,
                    )
                )
            except Exception as exc:
                items.append(
                    MultiSiteBatchTaskItem(
                        site_id=site.site_id,
                        site_name=site.site_name,
                        group_name=_resolve_site_group_name(site),
                        project_root=site.project_root,
                        status="失败",
                        summary=str(exc),
                        task_result=str(exc),
                    )
                )

    success_count = sum(1 for item in items if item.status not in {"失败", "待执行"})
    failed_count = sum(1 for item in items if item.status == "失败")
    finished_dt = datetime.now()
    finished_at = _now_text(finished_dt)
    duration_seconds = round(max((finished_dt - started_dt).total_seconds(), 0.0), 3)
    site_group_text = str(site_group or "全部站点")
    failure_categories = _collect_failure_categories_from_items(items)
    record = MultiSiteBatchTaskRecord(
        task_id=task_id,
        created_at=created_at,
        task_type=normalized_type,
        site_group=site_group_text,
        note=note,
        total_sites=len(items),
        success_count=success_count,
        failed_count=failed_count,
        report_path=str(report_path),
        item_count=len(items),
        started_at=created_at,
        finished_at=finished_at,
        duration_seconds=duration_seconds,
        source_schedule_id=str(source_schedule_id or ""),
        source_queue_id=str(source_queue_id or ""),
        attempt_index=max(int(attempt_index or 0), 0),
        failure_categories=failure_categories,
        items=items,
    )
    lines = [
        "# 多站点批量任务报告",
        "",
        f"- 任务编号：{task_id}",
        f"- 创建时间：{created_at}",
        f"- 任务类型：{normalized_type}",
        f"- 站点分组：{site_group_text}",
        f"- 站点总数：{record.total_sites}",
        f"- 成功：{success_count}",
        f"- 失败：{failed_count}",
        f"- 开始时间：{record.started_at or '-'}",
        f"- 完成时间：{record.finished_at or '-'}",
        f"- 耗时：{record.duration_seconds:.3f} 秒",
        f"- 来源排程：{record.source_schedule_id or '手动执行'}",
        f"- 队列编号：{record.source_queue_id or '-'}",
        f"- 尝试次数：{record.attempt_index or 0}",
        f"- 备注：{note or '无'}",
        "",
    ]
    if failure_categories:
        lines.extend(["## 失败根因分类", *[f"- {name}：{count} 次" for name, count in sorted(failure_categories.items())], ""])
    lines.append("## 执行结果")
    for item in items:
        lines.extend(
            [
                f"### {item.site_name}",
                f"- 分组：{item.group_name or '未分组'}",
                f"- 状态：{item.status}",
                f"- 说明：{item.summary or '-'}",
                f"- 报告：{item.report_path or '-'}",
                "",
            ]
        )
    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    rows = _read_list_payload(_multi_site_batch_task_path(root), "tasks")
    rows.insert(0, asdict(record))
    _write_list_payload(_multi_site_batch_task_path(root), "tasks", rows[:300])
    return record
