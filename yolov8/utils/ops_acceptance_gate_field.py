"""Field acceptance bundle export and operation gate checks."""

from __future__ import annotations

from yolov8.utils.ops_acceptance_gate_common import *  # noqa: F403

__all__ = [
    'export_field_acceptance_report_bundle',
    'run_operation_gate_check',
]

def export_field_acceptance_report_bundle(
    report_ids: list[str] | tuple[str, ...],
    *,
    project_root: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> AcceptanceReportExportBundle:
    root = _get_project_root(project_root)
    selected = [
        item
        for item in list_field_acceptance_reports(project_root=root)
        if item.report_id in {str(report_id) for report_id in report_ids}
    ]
    if not selected:
        raise ValueError("未选择可导出的验收报告。")
    out_dir = Path(output_dir) if output_dir else _ops_center_dir(root) / "field_acceptance_bundles"
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = out_dir / f"acceptance_bundle_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = bundle_dir / "验收报告批量导出清单.md"
    manifest_json = bundle_dir / "acceptance_bundle_manifest.json"
    lines = [
        "# 验收报告批量导出清单",
        "",
        f"- 导出时间：{_now_text()}",
        f"- 报告数量：{len(selected)}",
        "",
        "## 报告明细",
        "",
    ]
    payload_rows: list[dict[str, Any]] = []
    for record in selected:
        record_dir = bundle_dir / record.report_id
        record_dir.mkdir(parents=True, exist_ok=True)
        copied_files: list[str] = []
        for path_text in (record.markdown_path, record.html_path, record.pdf_path, record.json_path):
            path = Path(path_text) if path_text else None
            if path and path.is_file():
                shutil.copy2(path, record_dir / path.name)
                copied_files.append(str(record_dir / path.name))
        payload_rows.append(
            asdict(record)
            | {
                "copied_files": copied_files,
            }
        )
        lines.extend(
            [
                f"### {record.report_id}",
                "",
                f"- 生成时间：{record.generated_at}",
                f"- 摘要：{record.summary}",
                f"- 签字状态：{record.signature_status}",
                f"- 签字人：{record.signed_by or '-'}",
                f"- 归档状态：{'已归档' if record.archived else '未归档'}",
                "",
            ]
        )
    manifest_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    _write_json(
        manifest_json,
        {
            "exported_at": _now_text(),
            "report_count": len(selected),
            "reports": payload_rows,
        },
    )
    zip_path = shutil.make_archive(str(bundle_dir), "zip", bundle_dir)
    return AcceptanceReportExportBundle(
        bundle_dir=str(bundle_dir),
        manifest_path=str(manifest_path),
        zip_path=zip_path,
        report_count=len(selected),
    )

def run_operation_gate_check(
    action_type: str,
    *,
    project_root: str | Path | None = None,
    model_path: str | Path | None = None,
    dataset_path: str | Path | None = None,
    camera_id: str | None = None,
    camera_label: str | None = None,
    source: str | None = None,
    enabled: bool = True,
    alert_rule: str | None = None,
    backup_dir: str | Path | None = None,
    restore_modules: list[str] | tuple[str, ...] | None = None,
    camera_items: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    default_scope: str | None = None,
) -> GateCheckResult:
    """对模型发布、摄像头启用、站点恢复等高风险动作执行门禁检查。"""
    root = _get_project_root(project_root)
    checked_at = _now_text()
    issues: list[str] = []
    suggestions: list[str] = []
    action_key = str(action_type or "").strip().lower()
    action_label = {
        "model_publish": "模型发布",
        "camera_enable": "摄像头启用",
        "site_restore": "站点恢复",
    }.get(action_key, action_type or "高风险动作")

    if action_key == "model_default_switch":
        action_label = "默认模型切换"
    elif action_key == "model_delete":
        action_label = "模型删除"
    elif action_key == "camera_batch_enable":
        action_label = "批量启用摄像头策略"
    elif action_key == "camera_batch_disable":
        action_label = "批量停用摄像头策略"

    health_results = []
    health_summary = {"total": 0, "ok": 0, "warn": 0, "fail": 0}
    try:
        from yolov8.gui.widgets.project_health_page_checks import collect_project_health
        from yolov8.gui.widgets.project_health_page_helpers import summarize_results

        health_results = collect_project_health(root)
        health_summary = summarize_results(health_results)
    except Exception as exc:
        suggestions.append(f"未能完成项目健康中心预检：{exc}")

    if health_summary.get("fail", 0):
        issues.append(f"项目健康中心存在 {health_summary['fail']} 项异常，请先修复后再执行{action_label}。")
        for item in health_results[:8]:
            if getattr(item, "status", "") == "fail":
                issues.append(f"{item.name}：{item.detail}")
    elif health_summary.get("warn", 0):
        suggestions.append(f"项目健康中心仍有 {health_summary['warn']} 项提醒，建议先复核。")

    if action_key == "model_publish":
        if not model_path:
            issues.append("未提供待发布模型路径。")
        else:
            resolved_model = resolve_project_path(model_path, root)
            if not resolved_model.is_file():
                issues.append(f"待发布模型不存在：{resolved_model}")
        if not list_site_backup_records(project_root=root):
            issues.append("尚未创建站点级备份，建议先备份后再执行模型发布。")
        reports = list_validation_report_records(project_root=root, limit=200)
        selected_model = _normalize_path_text(model_path)
        selected_dataset = _normalize_path_text(dataset_path)
        matched = [
            item for item in reports
            if _normalize_path_text(item.model_path) == selected_model
            and (not selected_dataset or _same_dataset(item.dataset_path, selected_dataset))
        ]
        if not matched:
            issues.append("未找到该模型的验证报告，请先完成验证并写入报告中心。")
    elif action_key == "camera_enable" and enabled:
        if not str(source or "").strip():
            issues.append("启用摄像头前必须配置视频源地址。")
        if model_path:
            resolved_model = resolve_project_path(model_path, root)
            if not resolved_model.is_file():
                issues.append(f"摄像头策略绑定的模型不存在：{resolved_model}")
        else:
            suggestions.append("当前未绑定专属模型，将沿用全局默认模型。")
        if not str(alert_rule or "").strip():
            suggestions.append("当前摄像头未绑定专属告警规则，将沿用全局规则。")
    elif action_key == "site_restore":
        if not backup_dir:
            issues.append("未选择站点备份目录。")
        else:
            try:
                preview = preview_site_backup_restore(backup_dir, project_root=root)
            except Exception as exc:
                issues.append(f"站点恢复预检失败：{exc}")
            else:
                if not preview.integrity_ok:
                    issues.append("备份完整性校验未通过，请先修复备份或重新生成备份。")
                if not list(restore_modules or []):
                    issues.append("至少选择一个恢复模块后才能执行站点恢复。")
                if preview.issues:
                    suggestions.extend(preview.issues[:5])

    if action_key == "model_default_switch":
        if not model_path:
            issues.append("未提供待切换的默认模型路径。")
        else:
            resolved_model = resolve_project_path(model_path, root)
            if not resolved_model.is_file():
                issues.append(f"待切换模型不存在：{resolved_model}")
        matched_reports = [
            item
            for item in list_validation_report_records(project_root=root, limit=200)
            if _normalize_path_text(item.model_path) == _normalize_path_text(model_path)
        ]
        if not matched_reports:
            issues.append("该模型尚未生成验证报告，建议先验证后再切换为默认模型。")
        if default_scope:
            suggestions.append(f"本次门禁针对：{default_scope}默认模型切换。")
    if action_key == "model_delete":
        if not model_path:
            issues.append("未提供待删除的模型路径。")
        else:
            resolved_model = resolve_project_path(model_path, root)
            if not resolved_model.is_file():
                issues.append(f"待删除模型不存在：{resolved_model}")
        if not list_site_backup_records(project_root=root):
            issues.append("删除模型前建议先创建站点级备份，当前未检测到可用备份。")
    if action_key == "camera_batch_enable":
        rows = [item for item in list(camera_items or []) if isinstance(item, dict)]
        if not rows:
            issues.append("未选择需要批量启用的摄像头。")
        for item in rows:
            label = item.get("camera_label") or item.get("camera_id") or "-"
            if not str(item.get("source", "") or "").strip():
                issues.append(f"摄像头 {label} 未配置视频源地址。")
            model_value = str(item.get("model_path", "") or "").strip()
            if model_value:
                resolved_model = resolve_project_path(model_value, root)
                if not resolved_model.is_file():
                    issues.append(f"摄像头 {label} 绑定模型不存在：{resolved_model}")
            if not str(item.get("alert_rule", "") or "").strip():
                suggestions.append(f"摄像头 {label} 未绑定专属告警规则，将沿用全局规则。")
    if action_key == "camera_batch_disable":
        rows = [item for item in list(camera_items or []) if isinstance(item, dict)]
        if not rows:
            issues.append("未选择需要批量停用的摄像头。")
        if issues:
            suggestions.extend(issues)
            issues = []

    allowed = not issues
    summary = (
        f"{action_label}门禁通过，可继续执行。"
        if allowed
        else f"{action_label}门禁未通过，已阻止执行。"
    )
    report_dir = _ops_center_dir(root) / "gate_check_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    check_id = f"gate_{action_key}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    report_path = report_dir / f"{check_id}.md"
    issue_lines = [f"- {item}" for item in issues] or ["- 无"]
    suggestion_lines = [f"- {item}" for item in suggestions] or ["- 无"]
    lines = [
        f"# {action_label}门禁检查报告",
        "",
        f"- 检查时间：{checked_at}",
        f"- 动作类型：{action_label}",
        f"- 检查结果：{'通过' if allowed else '未通过'}",
        f"- 项目健康：异常 {health_summary.get('fail', 0)} 项，提醒 {health_summary.get('warn', 0)} 项",
        "",
        "## 阻断原因",
        *issue_lines,
        "",
        "## 修复建议",
        *suggestion_lines,
    ]
    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    result = GateCheckResult(
        check_id=check_id,
        action_type=action_key,
        checked_at=checked_at,
        allowed=allowed,
        summary=summary,
        report_path=str(report_path),
        issues=issues,
        suggestions=suggestions,
    )
    rows = _read_list_payload(_gate_check_index_path(root), "checks")
    rows.insert(0, asdict(result))
    _write_list_payload(_gate_check_index_path(root), "checks", rows[:200])
    return result
