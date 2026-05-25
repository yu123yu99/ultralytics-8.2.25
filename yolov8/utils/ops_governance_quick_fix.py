"""Quick-fix helpers for ops governance."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub_records import (
    OpsQuickFixActionCandidate,
    OpsQuickFixActionPreview,
    OpsQuickFixActionRecord,
    OpsQuickFixIssue,
    OpsQuickFixRunRecord,
)


class _LazyOpsFeatureHub:
    def __getattr__(self, name: str) -> Any:
        import yolov8.utils.ops_feature_hub as hub

        return getattr(hub, name)


_hub = _LazyOpsFeatureHub()


def _detect_ops_quick_fix_issues_impl(
    *,
    project_root: str | Path | None = None,
) -> list[OpsQuickFixIssue]:
    root = _hub._get_project_root(project_root)
    detected_at = _hub._now_text()
    issues: list[OpsQuickFixIssue] = []

    def add(
        category: str,
        title: str,
        severity: str,
        summary: str,
        suggestion: str,
        action_key: str = "",
        reference_path: str = "",
    ) -> None:
        issue_id = f"ops_quick_fix_{_hub._sha1_text('|'.join([category, title, summary, action_key]))[:12]}"
        issues.append(
            OpsQuickFixIssue(
                issue_id=issue_id,
                detected_at=detected_at,
                category=category,
                title=title,
                severity=severity,
                summary=summary,
                suggestion=suggestion,
                action_key=action_key,
                reference_path=reference_path,
            )
        )

    if not _hub._ops_ledger_db_path(root).exists():
        add("台账索引", "SQLite 台账尚未同步", "中", "全局搜索和分页查询需要先生成 SQLite 镜像索引。", "点击一键修复会同步 SQLite 台账。", "sync_ledger")
    for conflict in _hub.detect_ops_policy_conflicts(project_root=root):
        add("规则冲突", conflict.category, conflict.severity, conflict.summary, "；".join(conflict.suggestions or []) or "进入策略运营中心处理。", "open_policy_center")
    for policy in _hub.list_camera_inference_policies(project_root=root):
        if policy.enabled and policy.model_path and not _hub.resolve_project_path(policy.model_path, root).is_file():
            add("模型路径", policy.camera_label or policy.camera_id, "高", f"摄像头绑定模型不存在：{policy.model_path}", "重新选择模型，或切换为统一模型目录中的可用模型。", "open_camera_policy", policy.model_path)
        if policy.enabled and not str(policy.alert_rule or "").strip():
            add("告警规则", policy.camera_label or policy.camera_id, "提醒", "摄像头已启用但未绑定专属告警规则。", "确认是否沿用全局规则；如需闭环，请补齐告警规则。", "open_camera_policy")
    high_messages = [
        item
        for item in _hub.list_ops_inbox_messages(project_root=root, auto_sync=True, limit=200)
        if item.status == "待办" and int(item.priority or 5) <= 2
    ]
    if high_messages:
        add("运维消息", "高优先级消息待处理", "高", f"当前有 {len(high_messages)} 条高优先级待办消息。", "进入消息收件箱批量处理或转工单。", "open_inbox")
    if not _hub.list_site_backup_records(project_root=root):
        add("站点备份", "尚未创建站点备份", "中", "当前没有站点级备份记录。", "正式变更前建议创建一次站点备份。", "create_backup")
    risk_assessments = _hub.list_model_release_risk_assessments(project_root=root)
    if risk_assessments and risk_assessments[0].risk_level in {"高", "严重"}:
        add("模型发布", "最近模型发布风险偏高", "高", f"风险评分 {risk_assessments[0].risk_score:.1f}。", "建议先执行上线效果复盘或创建回滚审批。", "review_release", risk_assessments[0].report_path)
    return sorted(issues, key=lambda item: {"高": 0, "中": 1, "提醒": 2, "低": 3}.get(item.severity, 4))


def _run_ops_quick_fix_center_impl(
    *,
    project_root: str | Path | None = None,
    auto_fix: bool = False,
) -> OpsQuickFixRunRecord:
    root = _hub._get_project_root(project_root)
    issues = _detect_ops_quick_fix_issues_impl(project_root=root)
    fixed_count = 0
    updated_issues: list[OpsQuickFixIssue] = []
    for issue in issues:
        current = issue
        if auto_fix and issue.action_key == "sync_ledger":
            _hub.sync_ops_center_sqlite_ledger(project_root=root)
            current.status = "已修复"
            current.summary += " 已完成 SQLite 台账同步。"
            fixed_count += 1
        elif auto_fix and issue.action_key == "create_backup":
            current.status = "需人工确认"
            current.summary += " 备份涉及现场文件，已保留为人工确认项。"
        updated_issues.append(current)
    run_id = f"ops_quick_fix_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = _hub._ops_center_dir(root) / "governance" / "quick_fix"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{run_id}.md"
    json_path = report_dir / f"{run_id}.json"
    suggestions = [
        "优先处理高风险模型路径、策略冲突和高优先级待办消息。",
        "一键修复只执行 SQLite 同步这类安全动作；会改变现场状态的动作保留人工确认。",
    ]
    lines = [
        "# 现场问题快速修复清单",
        "",
        f"- 生成时间：{_hub._now_text()}",
        f"- 问题数量：{len(updated_issues)}",
        f"- 已自动修复：{fixed_count}",
        "",
        "## 问题列表",
    ]
    lines.extend([f"- [{item.severity}] {item.category} / {item.title}：{item.summary} 建议：{item.suggestion}" for item in updated_issues] or ["- 暂未发现需要处理的问题。"])
    lines.extend(["", "## 处理原则", *[f"- {item}" for item in suggestions]])
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    record = OpsQuickFixRunRecord(
        run_id=run_id,
        generated_at=_hub._now_text(),
        issue_count=len(updated_issues),
        high_count=sum(1 for item in updated_issues if item.severity == "高"),
        fixed_count=fixed_count,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
        issues=[asdict(item) for item in updated_issues],
        suggestions=suggestions,
    )
    _hub._write_json(json_path, asdict(record))
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "quick_fix_runs")
    rows.insert(0, asdict(record))
    _hub._write_list_payload(_hub._ops_governance_path(root), "quick_fix_runs", rows[:120])
    return record


def _list_ops_quick_fix_runs_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsQuickFixRunRecord]:
    records = _hub._list_records_from_index(_hub._ops_governance_path(project_root), "quick_fix_runs", OpsQuickFixRunRecord)
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


def _list_ops_quick_fix_actions_impl(
    *,
    project_root: str | Path | None = None,
) -> list[OpsQuickFixActionCandidate]:
    root = _hub._get_project_root(project_root)
    issues = _detect_ops_quick_fix_issues_impl(project_root=root)
    title_map = {
        "sync_ledger": "增量同步 SQLite 台账",
        "open_policy_center": "跳转策略编排中心",
        "open_camera_policy": "跳转摄像头策略",
        "open_inbox": "跳转消息收件箱",
        "create_backup": "生成站点配置备份",
        "review_release": "生成上线效果复盘",
        "repair_model_path": "切换到统一模型目录可用模型",
        "create_ticket": "创建处置工单",
    }
    candidates: list[OpsQuickFixActionCandidate] = []

    def add(issue: OpsQuickFixIssue, action_key: str, title: str | None = None, requires_confirmation: bool = False) -> None:
        candidates.append(
            OpsQuickFixActionCandidate(
                action_key=action_key,
                issue_id=issue.issue_id,
                title=title or title_map.get(action_key, action_key),
                category=issue.category,
                severity=issue.severity,
                requires_confirmation=requires_confirmation,
                summary=issue.summary,
                suggestion=issue.suggestion,
                reference_path=issue.reference_path,
            )
        )

    for issue in issues:
        if issue.action_key:
            add(issue, issue.action_key, requires_confirmation=issue.action_key in {"create_backup", "repair_model_path"})
        if issue.category == "模型路径":
            add(issue, "repair_model_path", requires_confirmation=True)
        if issue.severity in {"高", "中"}:
            add(issue, "create_ticket")
    unique: dict[tuple[str, str], OpsQuickFixActionCandidate] = {}
    for item in candidates:
        unique[(item.issue_id, item.action_key)] = item
    return list(unique.values())


def _list_ops_quick_fix_action_records_impl(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsQuickFixActionRecord]:
    records = _hub._list_records_from_index(_hub._ops_governance_path(project_root), "quick_fix_action_records", OpsQuickFixActionRecord)
    records = sorted(records, key=lambda item: item.created_at, reverse=True)
    return records[:limit] if limit else records


def _write_ops_quick_fix_action_record_impl(root: Path, record: OpsQuickFixActionRecord) -> OpsQuickFixActionRecord:
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "quick_fix_action_records")
    rows.insert(0, asdict(record))
    _hub._write_list_payload(_hub._ops_governance_path(root), "quick_fix_action_records", rows[:200])
    return record


def _preview_ops_quick_fix_action_impl(
    action_key: str,
    *,
    project_root: str | Path | None = None,
    issue_id: str = "",
) -> OpsQuickFixActionPreview:
    root = _hub._get_project_root(project_root)
    action = str(action_key or "").strip()
    issues = _detect_ops_quick_fix_issues_impl(project_root=root)
    issue = next((item for item in issues if item.issue_id == issue_id), None)
    title_map = {
        "sync_ledger": "增量同步 SQLite 台账",
        "create_backup": "生成站点配置备份",
        "create_ticket": "创建处置工单",
        "review_release": "生成上线效果复盘",
        "repair_model_path": "修复摄像头模型路径",
        "open_camera_policy": "跳转摄像头策略",
        "open_policy_center": "跳转策略编排中心",
        "open_inbox": "跳转消息收件箱",
    }
    impacted: list[dict[str, Any]] = []
    warnings: list[str] = []
    requires_confirmation = action in {"create_backup", "repair_model_path"}
    if action == "sync_ledger":
        impacted.extend(
            [
                {"类型": "SQLite", "对象": str(_hub._ops_ledger_db_path(root)), "影响": "刷新镜像索引，不改变 JSON 主台账。"},
                {"类型": "治理台账", "对象": str(_hub._ops_governance_path(root)), "影响": "追加同步可观测记录。"},
            ]
        )
    elif action == "create_backup":
        impacted.extend(
            [
                {"类型": "备份目录", "对象": str(root / "runs" / "site_backups"), "影响": "生成新的站点配置备份目录和压缩包。"},
                {"类型": "配置", "对象": str(root / "config.yaml"), "影响": "只读取并复制，不覆盖原配置。"},
                {"类型": "运维台账", "对象": str(_hub._ops_center_dir(root)), "影响": "复制关键 ops_center 台账文件。"},
            ]
        )
        warnings.append("备份会读取现场配置和台账，建议确认磁盘空间充足。")
    elif action == "create_ticket":
        impacted.append({"类型": "工单台账", "对象": str(_hub._ticket_path(root)), "影响": "追加一条现场问题处置工单。"})
    elif action == "review_release":
        impacted.append({"类型": "复盘报告", "对象": str(_hub._ops_center_dir(root) / "governance"), "影响": "生成模型上线效果复盘报告。"})
    elif action == "repair_model_path":
        impacted.append({"类型": "摄像头策略", "对象": str(_hub._camera_policy_path(root)), "影响": "确认后会更新匹配摄像头的模型路径。"})
        models = _hub.list_unified_models(project_root=root)
        if not models:
            warnings.append("统一模型目录暂无可用模型，确认后也无法自动修复模型路径。")
        else:
            impacted.append({"类型": "候选模型", "对象": models[0].relative_path, "影响": "优先使用统一模型目录中最近的模型。"})
        warnings.append("该动作会改写摄像头策略，建议执行前保存现场备份。")
    elif action in {"open_camera_policy", "open_policy_center", "open_inbox"}:
        impacted.append({"类型": "页面跳转", "对象": action, "影响": "仅生成跳转建议，不修改台账。"})
    else:
        warnings.append(f"暂未识别动作：{action or '-'}。")
    preview_id = f"ops_quick_fix_preview_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    report_dir = _hub._ops_center_dir(root) / "governance" / "quick_fix_previews"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{preview_id}.md"
    json_path = report_dir / f"{preview_id}.json"
    summary = f"{title_map.get(action, action or '未知动作')} 将影响 {len(impacted)} 个对象。"
    lines = [
        "# 快速修复动作执行前预览",
        "",
        f"- 生成时间：{_hub._now_text()}",
        f"- 动作：{title_map.get(action, action or '-')}",
        f"- 关联问题：{issue.title if issue else issue_id or '-'}",
        f"- 需确认：{'是' if requires_confirmation else '否'}",
        f"- 摘要：{summary}",
        "",
        "## 影响对象",
    ]
    lines.extend([f"- {item['类型']} | {item['对象']} | {item['影响']}" for item in impacted] or ["- 暂无明确影响对象。"])
    lines.extend(["", "## 风险提醒", *([f"- {item}" for item in warnings] or ["- 未发现额外风险提醒。"])])
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    preview = OpsQuickFixActionPreview(
        preview_id=preview_id,
        created_at=_hub._now_text(),
        issue_id=issue.issue_id if issue else issue_id,
        action_key=action,
        title=title_map.get(action, action or "未知动作"),
        requires_confirmation=requires_confirmation,
        impacted_items=impacted,
        warnings=warnings,
        summary=summary,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
    )
    _hub._write_json(json_path, asdict(preview))
    rows = _hub._read_list_payload(_hub._ops_governance_path(root), "quick_fix_action_previews")
    rows.insert(0, asdict(preview))
    _hub._write_list_payload(_hub._ops_governance_path(root), "quick_fix_action_previews", rows[:120])
    return preview


def _execute_ops_quick_fix_action_impl(
    action_key: str,
    *,
    project_root: str | Path | None = None,
    issue_id: str = "",
    confirmed: bool = False,
    note: str = "",
) -> OpsQuickFixActionRecord:
    root = _hub._get_project_root(project_root)
    action = str(action_key or "").strip()
    issues = _detect_ops_quick_fix_issues_impl(project_root=root)
    issue = next((item for item in issues if item.issue_id == issue_id), None)
    if issue is None and issues:
        issue = issues[0]
    issue_title = issue.title if issue else "未绑定问题"
    status = "已执行"
    summary = ""
    payload: dict[str, Any] = {"note": note}
    if action == "sync_ledger":
        snapshot = _hub.run_ops_ledger_incremental_sync(project_root=root, reason="快速修复动作库")
        summary = f"已完成 SQLite 台账增量同步，当前 {snapshot.record_count} 条记录。"
        payload["snapshot_id"] = snapshot.snapshot_id
    elif action == "create_backup":
        if not confirmed:
            status = "需确认"
            summary = "生成站点备份会读取配置与现场台账，已等待人工确认。"
        else:
            backup = _hub.create_site_backup_package(project_root=root, include_weights=False, note=note or "快速修复动作库生成备份")
            summary = f"已生成站点配置备份：{backup.backup_id}。"
            payload["backup_id"] = backup.backup_id
            payload["backup_path"] = backup.zip_path
    elif action == "create_ticket":
        ticket = _hub.create_alert_ticket(
            {
                "id": issue.issue_id if issue else f"quick_fix_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                "rule_name": issue.category if issue else "现场问题",
                "camera_id": "",
                "matched_classes": issue.title if issue else "现场问题",
                "matched_count": 2 if issue and issue.severity == "高" else 1,
                "source_type": "现场快速修复",
                "source_ref_id": issue.issue_id if issue else "",
            },
            project_root=root,
            note=note or (issue.summary if issue else "由现场问题一键修复动作库生成。"),
        )
        summary = f"已创建处置工单：{ticket.ticket_id}。"
        payload["ticket_id"] = ticket.ticket_id
    elif action == "review_release":
        review = _hub.build_model_release_effect_review_v2(project_root=root)
        summary = f"已生成上线效果复盘：{review.verdict}。"
        payload["review_report_id"] = review.report_id
        payload["report_path"] = review.markdown_path
    elif action == "repair_model_path":
        if not confirmed:
            status = "需确认"
            summary = "修复模型路径会改写摄像头策略，已等待人工确认。"
        else:
            models = _hub.list_unified_models(project_root=root)
            policies = _hub.list_camera_inference_policies(project_root=root)
            policy = next((item for item in policies if issue and issue.title in {item.camera_id, item.camera_label}), None)
            if not models:
                status = "未执行"
                summary = "统一模型目录中暂无可用模型，请先把模型放入 yolov8/weights。"
            elif policy is None:
                status = "未执行"
                summary = "未定位到对应摄像头策略，请进入摄像头策略页手动修复。"
            else:
                model = models[0]
                updated = _hub.save_camera_inference_policy(
                    policy.camera_id,
                    policy.camera_label,
                    source=policy.source,
                    model_path=model.relative_path,
                    confidence=policy.confidence,
                    roi=policy.roi,
                    alert_rule=policy.alert_rule,
                    enabled=policy.enabled,
                    project_root=root,
                )
                summary = f"已把摄像头 {updated.camera_label or updated.camera_id} 的模型切换为 {model.name}。"
                payload["model_path"] = model.relative_path
                payload["camera_id"] = updated.camera_id
    elif action in {"open_camera_policy", "open_policy_center", "open_inbox"}:
        status = "已生成跳转建议"
        target_map = {
            "open_camera_policy": "multicam",
            "open_policy_center": "ops_policy_orchestration",
            "open_inbox": "ops_inbox",
        }
        summary = f"请跳转到 {target_map.get(action, '相关页面')} 继续处理。"
        payload["target_page"] = target_map.get(action, "")
    else:
        status = "未执行"
        summary = f"暂未支持动作：{action or '-'}。"
    action_id = f"ops_quick_fix_action_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    record = OpsQuickFixActionRecord(
        action_id=action_id,
        created_at=_hub._now_text(),
        issue_id=issue.issue_id if issue else issue_id,
        action_key=action,
        title=issue_title,
        status=status,
        summary=summary,
        report_path=str(payload.get("report_path", "") or payload.get("backup_path", "")),
        payload=payload,
    )
    return _write_ops_quick_fix_action_record_impl(root, record)
