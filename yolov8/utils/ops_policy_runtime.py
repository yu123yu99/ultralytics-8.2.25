"""运维策略运行时私有 helper。"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub_records_policy import OpsPolicyRule


def _hub_module() -> Any:
    return importlib.import_module("yolov8.utils.ops_feature_hub")

_OPS_POLICY_SOURCE_NORMALIZATION = {
    "消息": "收件箱",
    "消息中心": "收件箱",
    "消息收件箱": "收件箱",
    "收件箱": "收件箱",
    "运维收件箱": "收件箱",
    "健康预测": "健康预测",
    "健康预警": "健康预测",
    "健康趋势": "健康预测",
    "风险预测": "健康预测",
    "批量任务": "批量任务失败",
    "批量任务失败": "批量任务失败",
    "任务失败": "批量任务失败",
    "批处理失败": "批量任务失败",
    "上线观察": "上线观察",
    "模型上线观察": "上线观察",
    "发布观察": "上线观察",
}

_OPS_POLICY_ACTION_NORMALIZATION = {
    "生成巡检任务": "生成巡检任务",
    "创建巡检任务": "生成巡检任务",
    "巡检任务": "生成巡检任务",
    "暂停站点同步": "暂停站点同步",
    "暂停同步": "暂停站点同步",
    "催办收件箱": "催办收件箱",
    "催办消息": "催办收件箱",
    "生成处置工单": "生成处置工单",
    "创建处置工单": "生成处置工单",
    "记录周报备注": "记录周报备注",
    "周报备注": "记录周报备注",
}

_OPS_POLICY_KEYWORD_NORMALIZATION = {
    "建议回滚": "建议回滚",
    "回滚": "回滚",
    "建议降级": "建议降级",
    "降级": "建议降级",
    "告警上升": "告警上升",
    "告警增加": "告警上升",
    "高风险": "高风险",
    "风险高": "高风险",
}


_FAILED_BATCH_ITEM_STATUSES = {
    "失败",
    "异常",
    "资源等待",
    "待重试",
    "澶辫触",
    "寮傚父",
    "璧勬簮绛夊緟",
    "寰呴噸璇?",
}


def _normalize_ops_policy_source_type(value: str) -> str:
    text = str(value or "").strip()
    if text in _OPS_POLICY_SOURCE_NORMALIZATION:
        return _OPS_POLICY_SOURCE_NORMALIZATION[text]
    if "收件箱" in text or "鏀朵欢绠" in text or "顐界紒" in text:
        return "\u6536\u4ef6\u7bb1"
    if "健康预测" in text or "棰勬祴" in text or "鍕골" in text or "鍕ゴ" in text:
        return "\u5065\u5eb7\u9884\u6d4b"
    if "批量任务失败" in text or "浠诲姟澶辫触" in text or "婢惰精瑙" in text:
        return "\u6279\u91cf\u4efb\u52a1\u5931\u8d25"
    if "上线观察" in text or "瑙傚療" in text or "鍌氱檪" in text:
        return "\u4e0a\u7ebf\u89c2\u5bdf"
    return text


def _normalize_ops_policy_action_name(value: str) -> str:
    text = str(value or "").strip()
    if text in _OPS_POLICY_ACTION_NORMALIZATION:
        return _OPS_POLICY_ACTION_NORMALIZATION[text]
    if "生成巡检任务" in text or ("宸℃" in text and "浠诲姟" in text):
        return "\u751f\u6210\u5de1\u68c0\u4efb\u52a1"
    if "暂停站点同步" in text or "鍚屾" in text or "绔欑偣鍚" in text:
        return "\u6682\u505c\u7ad9\u70b9\u540c\u6b65"
    if "催办收件箱" in text or "鏀朵欢绠" in text:
        return "\u50ac\u529e\u6536\u4ef6\u7bb1"
    if "生成处置工单" in text or "澶勭疆宸ュ崟" in text:
        return "\u751f\u6210\u5904\u7f6e\u5de5\u5355"
    if "记录周报备注" in text or "鍛ㄦ姤澶囨敞" in text:
        return "\u8bb0\u5f55\u5468\u62a5\u5907\u6ce8"
    return text


def _normalize_ops_policy_keyword(value: str) -> str:
    text = str(value or "").strip()
    if text in _OPS_POLICY_KEYWORD_NORMALIZATION:
        return _OPS_POLICY_KEYWORD_NORMALIZATION[text]
    if "建议回滚" in text or ("鍥炴粴" in text and ("寤鸿" in text or "建议" in text)):
        return "\u5efa\u8bae\u56de\u6eda"
    if "建议降级" in text or ("闄嶇骇" in text and ("寤鸿" in text or "建议" in text)):
        return "\u5efa\u8bae\u964d\u7ea7"
    if "告警上升" in text or "涓婂崌" in text:
        return "\u544a\u8b66\u4e0a\u5347"
    if "高风险" in text or "楂橀" in text or "椋庨櫓" in text:
        return "\u9ad8\u98ce\u9669"
    if "回滚" in text or "鍥炴粴" in text:
        return "\u56de\u6eda"
    return text


def _resolve_policy_callable(
    hub_name: str,
    *,
    module_name: str | None = None,
    attr_name: str | None = None,
) -> Any:
    hub = _hub_module()
    hub_callable = getattr(hub, hub_name, None)
    domain_callable = None
    if module_name:
        try:
            module = importlib.import_module(module_name)
            domain_callable = getattr(module, attr_name or hub_name, None)
        except Exception:
            domain_callable = None
    if callable(hub_callable) and callable(domain_callable) and hub_callable is not domain_callable:
        return hub_callable
    if callable(domain_callable):
        return domain_callable
    return hub_callable


def _sync_ops_policy_inbox(*, project_root: str | Path | None = None) -> Any:
    syncer = _resolve_policy_callable("sync_ops_message_inbox", module_name="yolov8.utils.ops_inbox")
    if callable(syncer):
        return syncer(project_root=project_root)
    return []


def _list_policy_inbox_messages(
    *,
    project_root: str | Path | None = None,
    limit: int = 200,
    auto_sync: bool = True,
    source_type: str | None = None,
) -> list[Any]:
    loader = _resolve_policy_callable("list_ops_inbox_messages", module_name="yolov8.utils.ops_inbox")
    if callable(loader):
        return list(
            loader(
                project_root=project_root,
                limit=limit,
                auto_sync=auto_sync,
                source_type=source_type,
            )
        )
    return []


def _remind_policy_inbox_messages(
    message_ids: list[str],
    *,
    project_root: str | Path | None = None,
    note: str = "",
) -> list[Any]:
    reminder = _resolve_policy_callable("remind_ops_inbox_messages", module_name="yolov8.utils.ops_inbox")
    if callable(reminder):
        return list(reminder(message_ids, project_root=project_root, note=note))
    return []


def _list_policy_registry_sites(
    *,
    project_root: str | Path | None = None,
    enabled_only: bool = False,
) -> list[Any]:
    loader = _resolve_policy_callable("list_multi_site_registry_sites")
    if callable(loader):
        return list(loader(project_root=project_root, enabled_only=enabled_only))
    return []


def _save_policy_registry_sites(
    records: list[Any],
    *,
    project_root: str | Path | None = None,
) -> Any:
    saver = _resolve_policy_callable("save_multi_site_registry_sites")
    if callable(saver):
        return saver(records, project_root=project_root)
    return records


def _list_policy_registry_groups(
    *,
    project_root: str | Path | None = None,
    enabled_only: bool = False,
) -> list[Any]:
    loader = _resolve_policy_callable("list_multi_site_registry_groups")
    if callable(loader):
        return list(loader(project_root=project_root, enabled_only=enabled_only))
    return []


def _list_policy_health_prediction_followups(
    *,
    project_root: str | Path | None = None,
    limit: int = 200,
) -> list[Any]:
    loader = _resolve_policy_callable("list_multi_site_health_prediction_followups")
    if callable(loader):
        return list(loader(project_root=project_root, limit=limit))
    return []


def _list_policy_batch_tasks(
    *,
    project_root: str | Path | None = None,
    limit: int = 200,
) -> list[Any]:
    loader = _resolve_policy_callable("list_multi_site_batch_tasks")
    if callable(loader):
        return list(loader(project_root=project_root, limit=limit))
    return []


def _list_policy_model_release_observations(
    *,
    project_root: str | Path | None = None,
) -> list[Any]:
    loader = _resolve_policy_callable("list_model_release_observations")
    if callable(loader):
        return list(loader(project_root=project_root))
    return []


def _run_policy_field_inspection_template(
    template_id: str,
    *,
    project_root: str | Path | None = None,
) -> Any:
    runner = _resolve_policy_callable("run_field_inspection_template")
    if callable(runner):
        return runner(template_id, project_root=project_root)
    raise RuntimeError("未找到现场巡检模板执行入口。")


def _create_policy_alert_ticket(payload: dict[str, Any], *, project_root: str | Path | None = None, note: str = "") -> Any:
    creator = _resolve_policy_callable("create_alert_ticket")
    if callable(creator):
        return creator(payload, project_root=project_root, note=note)
    raise RuntimeError("未找到告警工单创建入口。")


def _list_policy_camera_inference_policies(*, project_root: str | Path | None = None) -> list[Any]:
    loader = _resolve_policy_callable("list_camera_inference_policies")
    if callable(loader):
        return list(loader(project_root=project_root))
    return []


def _list_policy_unified_models(*, project_root: str | Path | None = None) -> list[Any]:
    loader = _resolve_policy_callable("list_unified_models")
    if callable(loader):
        return list(loader(project_root=project_root))
    return []


def _list_policy_site_backup_records(*, project_root: str | Path | None = None) -> list[Any]:
    loader = _resolve_policy_callable("list_site_backup_records")
    if callable(loader):
        return list(loader(project_root=project_root))
    return []


def _list_policy_field_acceptance_score_reports(
    *,
    project_root: str | Path | None = None,
    limit: int = 10,
) -> list[Any]:
    loader = _resolve_policy_callable("list_field_acceptance_score_reports")
    if callable(loader):
        return list(loader(project_root=project_root, limit=limit))
    return []


def _list_policy_field_acceptance_reports(
    *,
    project_root: str | Path | None = None,
    limit: int = 10,
) -> list[Any]:
    loader = _resolve_policy_callable("list_field_acceptance_reports")
    if callable(loader):
        try:
            records = list(loader(project_root=project_root, limit=limit))
        except TypeError:
            records = list(loader(project_root=project_root))
        return records[:limit] if limit else records
    return []


def _ops_policy_signal_source_matches(rule: OpsPolicyRule, source_type: str) -> bool:
    wanted = {
        _normalize_ops_policy_source_type(str(item))
        for item in (rule.signal_sources or [])
        if str(item).strip()
    }
    normalized_source = _normalize_ops_policy_source_type(source_type)
    return not wanted or normalized_source in wanted


def _collect_ops_policy_signals(root: Path) -> dict[str, list[dict[str, Any]]]:
    signals: dict[str, list[dict[str, Any]]] = {"__global__": []}

    def add_signal(site_id: str, site_name: str, source_type: str, **payload: Any) -> None:
        key = str(site_id or "__global__")
        row = {
            "source_type": source_type,
            "site_id": str(site_id or ""),
            "site_name": str(site_name or ""),
            **payload,
        }
        signals.setdefault(key, []).append(row)

    for message in _list_policy_inbox_messages(project_root=root, limit=200, auto_sync=True):
        add_signal(
            str(message.site_id or ""),
            str(message.site_name or ""),
            "收件箱",
            source_id=message.message_id,
            title=message.title,
            summary=message.summary,
            created_at=message.created_at,
            priority=int(message.priority or 5),
            severity=message.severity,
            reference_path=message.reference_path,
            source_subtype=message.source_type,
        )

    for item in _list_policy_health_prediction_followups(project_root=root, limit=200):
        warnings = list(item.warnings or [])
        summary = "；".join(warnings) or str(getattr(item, "status", "") or "")
        add_signal(
            item.site_id,
            item.site_name,
            "健康预测",
            source_id=item.event_id,
            title=f"{item.site_name} 健康预测",
            summary=summary,
            created_at=item.created_at,
            priority=1 if str(item.risk_level or "") == "高" else 3,
            severity=item.risk_level,
            group_name=item.group_name,
            reference_path=item.report_path or item.prediction_report_path,
            predicted_risk_score=item.predicted_risk_score,
            warnings=warnings,
        )

    for task in _list_policy_batch_tasks(project_root=root, limit=200):
        if int(task.failed_count or 0) <= 0:
            continue
        task_items = list(task.items or [])
        if task_items:
            for sub_item in task_items:
                status = str(getattr(sub_item, "status", "") or "")
                if status and status not in _FAILED_BATCH_ITEM_STATUSES:
                    continue
                add_signal(
                    str(getattr(sub_item, "site_id", "") or ""),
                    str(getattr(sub_item, "site_name", "") or ""),
                    "批量任务失败",
                    source_id=task.task_id,
                    title=f"{task.task_type} 批量任务失败",
                    summary=str(getattr(sub_item, "summary", "") or f"批量任务失败 {task.failed_count} 个站点"),
                    created_at=task.created_at,
                    priority=2,
                    severity="高",
                    group_name=str(getattr(sub_item, "group_name", "") or task.site_group),
                    reference_path=task.report_path,
                    failed_count=int(task.failed_count or 0),
                )
        else:
            add_signal(
                "",
                task.site_group,
                "批量任务失败",
                source_id=task.task_id,
                title=f"{task.task_type} 批量任务失败",
                summary=f"站点组 {task.site_group}，失败 {task.failed_count}。",
                created_at=task.created_at,
                priority=2,
                severity="高",
                group_name=task.site_group,
                reference_path=task.report_path,
                failed_count=int(task.failed_count or 0),
            )

    for item in _list_policy_model_release_observations(project_root=root)[:200]:
        text = f"{item.verdict}\n" + "\n".join(item.suggestions or [])
        add_signal(
            "",
            "",
            "上线观察",
            source_id=item.observation_id,
            title=f"{item.window_label or '上线观察'} {item.status}",
            summary=text or "上线观察窗口已更新。",
            created_at=item.generated_at,
            priority=1 if ("回滚" in text or "降级" in text) else 3,
            severity="高" if ("回滚" in text or "降级" in text) else "提醒",
            reference_path=item.report_path,
            release_id=item.release_id,
            model_path=item.model_path,
        )

    global_signals = list(signals.get("__global__", []))
    if global_signals:
        for key in list(signals):
            if key != "__global__":
                signals[key].extend(global_signals)
    return signals


def _match_ops_policy_rule(rule: OpsPolicyRule, signals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    matched: list[dict[str, Any]] = []
    keywords = [_normalize_ops_policy_keyword(str(item)) for item in (rule.observation_keywords or []) if str(item).strip()]
    for signal in signals:
        source_type = _normalize_ops_policy_source_type(str(signal.get("source_type", "") or ""))
        if not _ops_policy_signal_source_matches(rule, source_type):
            continue
        if source_type == "收件箱" and int(signal.get("priority", 5) or 5) > int(rule.min_priority or 2):
            continue
        if source_type == "批量任务失败" and int(signal.get("failed_count", 1) or 1) < int(rule.batch_failed_threshold or 1):
            continue
        if source_type == "上线观察" and keywords:
            text = f"{signal.get('title', '')}\n{signal.get('summary', '')}"
            if not any(keyword in text for keyword in keywords):
                continue
        matched.append(signal)

    health_count = sum(
        1
        for item in matched
        if _normalize_ops_policy_source_type(str(item.get("source_type", "") or "")) == "健康预测"
    )
    unique_sources = {
        _normalize_ops_policy_source_type(str(item.get("source_type", "") or ""))
        for item in matched
    }
    enough_sources = len(unique_sources) >= int(rule.min_signal_count or 2)
    enough_health_chain = health_count >= int(rule.health_consecutive or 2)
    return matched if matched and (enough_sources or enough_health_chain) else []


def _pause_ops_policy_site_sync(
    *,
    project_root: str | Path | None = None,
    site_id: str = "",
    reason: str = "",
) -> bool:
    if not site_id:
        return False
    hub = _hub_module()
    records = _list_policy_registry_sites(project_root=project_root, enabled_only=False)
    changed = False
    updated_records = []
    for site in records:
        if site.site_id != site_id:
            updated_records.append(site)
            continue
        note = str(site.note or "")
        extra = f"{hub._OPS_POLICY_SYNC_PAUSE_MARKER}{hub._now_text()}：{reason or '策略命中后暂停模型/配置同步'}"
        if hub._OPS_POLICY_SYNC_PAUSE_MARKER not in note:
            note = f"{note}\n{extra}".strip()
        changed = True
        updated_records.append(
            hub.MultiSiteRegistrySite(
                site_id=site.site_id,
                site_name=site.site_name,
                project_root=site.project_root,
                enabled=site.enabled,
                group_name=site.group_name,
                note=note,
            )
        )
    if changed:
        _save_policy_registry_sites(updated_records, project_root=project_root)
    return changed


def _execute_ops_policy_actions(
    *,
    root: Path,
    rule: OpsPolicyRule,
    site_id: str,
    site_name: str,
    matched: list[dict[str, Any]],
    dry_run: bool,
) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    action_names = [_normalize_ops_policy_action_name(str(item)) for item in (rule.actions or []) if str(item).strip()]
    site_map = {item.site_id: item for item in _list_policy_registry_sites(project_root=root, enabled_only=False)}
    site_cfg = site_map.get(site_id)
    target_root = Path(site_cfg.project_root).resolve() if site_cfg and str(site_cfg.project_root or "").strip() else root
    summary = "；".join(str(item.get("title", "")) for item in matched[:3] if item.get("title")) or "策略命中"

    def add_action(name: str, status: str, detail: str = "", path: str = "") -> None:
        actions.append({"name": name, "status": status, "detail": detail, "path": path})

    if "生成巡检任务" in action_names:
        if dry_run:
            add_action("生成巡检任务", "预演", "将创建预防性巡检任务。")
        else:
            try:
                template = (
                    "camera_enable"
                    if any("FPS" in str(item.get("summary", "")) or "掉线" in str(item.get("summary", "")) for item in matched)
                    else "delivery"
                )
                task = _run_policy_field_inspection_template(template, project_root=target_root)
                add_action("生成巡检任务", "已执行", f"巡检任务 {task.task_id}", task.report_path)
            except Exception as exc:
                add_action("生成巡检任务", "失败", str(exc))

    if "暂停站点同步" in action_names:
        if dry_run:
            add_action("暂停站点同步", "预演", "将写入策略编排暂停同步标记。")
        else:
            paused = _pause_ops_policy_site_sync(project_root=root, site_id=site_id, reason=summary)
            add_action("暂停站点同步", "已执行" if paused else "跳过", "已写入软暂停标记。" if paused else "未找到可暂停的站点。")

    inbox_ids = [
        str(item.get("source_id", ""))
        for item in matched
        if _normalize_ops_policy_source_type(str(item.get("source_type", "") or "")) == "收件箱" and item.get("source_id")
    ]
    if "催办收件箱" in action_names and inbox_ids:
        if dry_run:
            add_action("催办收件箱", "预演", f"将催办 {len(inbox_ids)} 条收件箱消息。")
        else:
            reminded = _remind_policy_inbox_messages(inbox_ids, project_root=root, note=f"策略编排命中：{rule.name}")
            add_action("催办收件箱", "已执行", f"已催办 {len(reminded)} 条消息。")

    if "生成处置工单" in action_names:
        if dry_run:
            add_action("生成处置工单", "预演", "将生成策略编排处置工单。")
        else:
            try:
                ticket = _create_policy_alert_ticket(
                    {
                        "id": f"{rule.rule_id}_{site_id or 'global'}",
                        "rule_name": f"策略编排-{rule.name}",
                        "matched_classes": site_name or site_id or "全局风险",
                        "matched_count": len(matched),
                        "actions_executed": "；".join(action_names),
                    },
                    project_root=root,
                    note="\n".join([summary, "请按策略编排报告完成处置闭环。"]),
                )
                add_action("生成处置工单", "已执行", f"工单 {ticket.ticket_id}")
            except Exception as exc:
                add_action("生成处置工单", "失败", str(exc))

    if "记录周报备注" in action_names:
        add_action("记录周报备注", "已记录" if not dry_run else "预演", "策略编排结果会进入周报/月报中心摘要。")
    return actions
