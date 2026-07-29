"""Field delivery wizard reports for ops policy delivery."""

from __future__ import annotations

from yolov8.utils.ops_policy_delivery_common import (
    Any,
    FieldDeliveryWizardReport,
    Path,
    _hub,
    _list_ops_policy_digest_delivery_templates_impl,
    _list_policy_camera_inference_policies,
    _list_policy_field_acceptance_reports,
    _list_policy_field_acceptance_score_reports,
    _list_policy_records,
    _list_policy_site_backup_records,
    _list_policy_unified_models,
    _read_policy_rows,
    _write_policy_rows,
    asdict,
    datetime,
)
from yolov8.utils.ops_policy_delivery_conflicts import _detect_ops_policy_conflicts_impl


def _run_field_delivery_wizard_impl(
    *,
    project_root: str | Path | None = None,
    persist: bool = True,
) -> FieldDeliveryWizardReport:
    root = _hub._get_project_root(project_root)
    current_text = _hub._now_text()

    def step(name: str, ready: bool, summary: str, suggestion: str, target_page: str = "") -> dict[str, Any]:
        return {
            "步骤": name,
            "状态": "已就绪" if ready else "需补齐",
            "摘要": summary,
            "建议": suggestion,
            "目标页": target_page,
        }

    try:
        model_rows = _list_policy_unified_models(project_root=root)
    except Exception:
        model_rows = []
    weight_count = len(list((root / "yolov8" / "weights").glob("*.pt"))) if (root / "yolov8" / "weights").exists() else 0
    camera_policies = _list_policy_camera_inference_policies(project_root=root)
    templates = _list_ops_policy_digest_delivery_templates_impl(project_root=root, include_builtin=True, enabled_only=True)
    backups = _list_policy_site_backup_records(project_root=root)[:10]
    acceptance_scores = _list_policy_field_acceptance_score_reports(project_root=root, limit=10)
    acceptance_reports = _list_policy_field_acceptance_reports(project_root=root, limit=10)[:10]
    conflicts = _detect_ops_policy_conflicts_impl(project_root=root)

    steps = [
        step(
            "项目健康检查",
            (root / "config.yaml").exists() or (root / "yolov8").exists(),
            "项目目录结构可识别。" if ((root / "config.yaml").exists() or (root / "yolov8").exists()) else "未识别到核心项目结构。",
            "如需正式交付，请先运行一键实机自检并处理高风险项。",
            "project_health",
        ),
        step(
            "模型库准备",
            bool(model_rows or weight_count),
            f"模型库记录 {len(model_rows)} 条，统一模型目录中 .pt 文件 {weight_count} 个。",
            "交付前建议至少保留一个验证通过的默认模型。",
            "model_library",
        ),
        step(
            "摄像头策略确认",
            bool(camera_policies) and all(str(item.alert_rule or "").strip() for item in camera_policies if item.enabled),
            f"已配置摄像头策略 {len(camera_policies)} 条。",
            "为启用摄像头补齐模型、置信度、ROI 和告警规则。",
            "multicam",
        ),
        step(
            "策略投递模板确认",
            bool(templates),
            f"当前可用投递模板 {len(templates)} 个。",
            "至少保留一个高风险摘要模板，便于上线后自动留痕。",
            "ops_policy_delivery_center",
        ),
        step(
            "站点备份确认",
            bool(backups),
            f"最近备份记录 {len(backups)} 条。",
            "交付前建议生成一次站点级配置备份，便于换机恢复。",
            "multi_site_registry",
        ),
        step(
            "验收报告确认",
            bool(acceptance_scores or acceptance_reports),
            f"验收评分 {len(acceptance_scores)} 条，验收报告 {len(acceptance_reports)} 条。",
            "交付前建议生成并归档一份现场验收评分或验收报告。",
            "field_acceptance_score",
        ),
        step(
            "规则冲突确认",
            not any(item.severity in {"高", "中"} for item in conflicts),
            f"检测到冲突/风险 {len(conflicts)} 个。",
            "上线前优先处理高/中风险冲突，提醒级可以留作观察。",
            "ops_policy_delivery_center",
        ),
    ]
    ready_steps = sum(1 for item in steps if item["状态"] == "已就绪")
    total_steps = len(steps)
    score = round(ready_steps / max(total_steps, 1) * 100, 1)
    grade = "可交付" if score >= 80 else ("基本可交付" if score >= 60 else "待补齐")
    suggestions = [item["建议"] for item in steps if item["状态"] != "已就绪"]
    if not suggestions:
        suggestions.append("关键交付项已就绪，建议执行最终演练并归档报告。")
    wizard_id = f"field_delivery_wizard_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = _hub._ops_center_dir(root) / "field_delivery_wizard"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{wizard_id}.md"
    html_path = report_dir / f"{wizard_id}.html"
    json_path = report_dir / f"{wizard_id}.json"
    record = FieldDeliveryWizardReport(
        wizard_id=wizard_id,
        generated_at=current_text,
        total_steps=total_steps,
        ready_steps=ready_steps,
        blocked_steps=total_steps - ready_steps,
        score=score,
        grade=grade,
        steps=steps,
        suggestions=suggestions,
        markdown_path=str(markdown_path),
        html_path=str(html_path),
        json_path=str(json_path),
    )
    lines = [
        "# 现场交付向导报告",
        "",
        f"- 生成时间：{record.generated_at}",
        f"- 交付评分：{record.score:.1f}",
        f"- 交付结论：{record.grade}",
        "",
        "## 步骤台账",
    ]
    for item in steps:
        lines.append(f"- {item['步骤']}：{item['状态']}。{item['摘要']} 建议：{item['建议']}")
    lines.extend(["", "## 待办建议", *[f"- {item}" for item in suggestions]])
    markdown_text = "\n".join(lines).rstrip() + "\n"
    markdown_path.write_text(markdown_text, encoding="utf-8")
    html_path.write_text(_hub._html_from_markdown(markdown_text, "现场交付向导报告"), encoding="utf-8")
    _hub._write_json(json_path, asdict(record))
    if persist:
        rows = _read_policy_rows(root, "field_delivery_wizard_reports")
        rows.insert(0, asdict(record))
        _write_policy_rows(root, "field_delivery_wizard_reports", rows, limit=80)
    return record


def _list_field_delivery_wizard_reports_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[FieldDeliveryWizardReport]:
    records = _list_policy_records(project_root, "field_delivery_wizard_reports", FieldDeliveryWizardReport)
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


__all__ = ["_run_field_delivery_wizard_impl", "_list_field_delivery_wizard_reports_impl"]
