"""Runtime guard, field-inspection, and log-anomaly helpers."""

from __future__ import annotations

from yolov8.utils.ops_feature_hub_compat import (
    Any,
    FieldInspectionTaskRecord,
    LogAnomalyReport,
    ModelReleaseRecord,
    Path,
    RuntimeGuardAlertEvent,
    StabilitySampleRecord,
    _FIELD_INSPECTION_TASK_FILE,
    _LOG_ANOMALY_FILE,
    _RUNTIME_GUARD_EVENT_FILE,
    _average_values,
    _get_project_root,
    _list_records_from_index,
    _normalize_path_text,
    _now_text,
    _ops_center_dir,
    _parse_time,
    _read_list_payload,
    _sha1_text,
    _sort_time_key,
    _to_float,
    _to_int,
    _write_json,
    _write_list_payload,
    asdict,
    create_alert_ticket,
    datetime,
    json,
    list_camera_inference_policies,
    list_field_acceptance_reports,
    list_model_release_records,
    list_site_backup_records,
    list_stability_samples,
    list_unified_models,
    list_validation_report_records,
    run_operation_gate_check,
    to_unified_relative_path,
    verify_site_backup_package,
)

__all__ = [
    "list_runtime_guard_alert_events",
    "run_field_inspection_template",
    "list_field_inspection_tasks",
    "classify_log_anomalies",
    "list_log_anomaly_reports",
    "link_runtime_guard_alerts",
]

_COMPAT_NAMES = (
    "Any",
    "FieldInspectionTaskRecord",
    "LogAnomalyReport",
    "ModelReleaseRecord",
    "Path",
    "RuntimeGuardAlertEvent",
    "StabilitySampleRecord",
    "_FIELD_INSPECTION_TASK_FILE",
    "_LOG_ANOMALY_FILE",
    "_RUNTIME_GUARD_EVENT_FILE",
    "_average_values",
    "_get_project_root",
    "_list_records_from_index",
    "_normalize_path_text",
    "_now_text",
    "_ops_center_dir",
    "_parse_time",
    "_read_list_payload",
    "_sha1_text",
    "_sort_time_key",
    "_to_float",
    "_to_int",
    "_write_json",
    "_write_list_payload",
    "asdict",
    "create_alert_ticket",
    "datetime",
    "json",
    "list_camera_inference_policies",
    "list_field_acceptance_reports",
    "list_model_release_records",
    "list_site_backup_records",
    "list_stability_samples",
    "list_unified_models",
    "list_validation_report_records",
    "run_operation_gate_check",
    "to_unified_relative_path",
    "verify_site_backup_package",
)

def _runtime_guard_event_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _RUNTIME_GUARD_EVENT_FILE


def _field_inspection_task_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _FIELD_INSPECTION_TASK_FILE


def _log_anomaly_report_index_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _LOG_ANOMALY_FILE

def _send_runtime_guard_notification(event: RuntimeGuardAlertEvent, sender=None) -> bool:
    message = (
        f"运行守护告警：{event.summary}\n"
        f"级别：{event.severity}\n"
        f"详情：{event.details}\n"
        f"处置建议：{'；'.join(event.suggestions) or '请进入运行守护中心查看详情。'}"
    )
    try:
        if callable(sender):
            sender(message)
        else:
            from yolov8.core.notification_hub import NotificationHub

            NotificationHub.instance().send(
                rule_id=event.event_id,
                rule_name="运行守护告警联动",
                triggered_at=event.created_at,
                matched_classes=event.category,
                clip_path=event.details or "运行守护中心",
            )
        return True
    except Exception:
        return False


def list_runtime_guard_alert_events(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[RuntimeGuardAlertEvent]:
    """读取运行守护告警联动记录。"""

    records = _list_records_from_index(
        _runtime_guard_event_path(project_root),
        "events",
        RuntimeGuardAlertEvent,
    )
    records = sorted(records, key=lambda item: item.created_at, reverse=True)
    return records[:limit] if limit else records


def _latest_model_path_for_ops(root: Path) -> str:
    releases = list_model_release_records(project_root=root)
    if releases:
        return releases[0].model_path
    models = list_unified_models(project_root=root)
    if models:
        return models[0].relative_path
    weights_dir = root / "yolov8" / "weights"
    candidates = sorted(weights_dir.glob("*.pt"), key=lambda item: item.stat().st_mtime, reverse=True)
    return to_unified_relative_path(candidates[0], root) if candidates else ""


def _check_project_health_item(root: Path) -> dict[str, Any]:
    try:
        from yolov8.gui.widgets.project_health_page_checks import collect_project_health
        from yolov8.gui.widgets.project_health_page_helpers import summarize_results

        results = collect_project_health(root)
        summary = summarize_results(results)
        fail = int(summary.get("fail", 0) or 0)
        warn = int(summary.get("warn", 0) or 0)
        status = "未通过" if fail else ("提醒" if warn else "通过")
        detail = f"异常 {fail} 项，提醒 {warn} 项"
    except Exception as exc:
        status = "提醒"
        detail = f"未能读取健康中心：{exc}"
    return {"name": "项目健康中心预检", "status": status, "detail": detail}


def _build_field_template_items(template_key: str, root: Path) -> tuple[str, list[dict[str, Any]]]:
    template_name = {
        "delivery": "交付前检查清单",
        "model_switch": "换模型前检查清单",
        "camera_enable": "启用摄像头前检查清单",
        "backup_restore": "恢复备份前检查清单",
    }.get(template_key, "交付前检查清单")
    items: list[dict[str, Any]] = [_check_project_health_item(root)]

    latest_model = _latest_model_path_for_ops(root)
    backups = list_site_backup_records(project_root=root)
    validation_reports = list_validation_report_records(project_root=root, limit=20)
    stability_samples = list_stability_samples(project_root=root, limit=10)
    policies = list_camera_inference_policies(project_root=root)

    def add(name: str, ok: bool, detail: str, warn_only: bool = False) -> None:
        if ok:
            status = "通过"
        elif warn_only:
            status = "提醒"
        else:
            status = "未通过"
        items.append({"name": name, "status": status, "detail": detail})

    if template_key == "model_switch":
        add("待切换模型存在", bool(latest_model), latest_model or "未找到统一模型目录中的 .pt 模型")
        add("模型验证报告已留档", bool(validation_reports), "验证报告中心已有记录" if validation_reports else "未发现验证报告")
        if latest_model:
            gate = run_operation_gate_check("model_default_switch", project_root=root, model_path=latest_model)
            add("默认模型切换门禁", gate.allowed, gate.summary)
    elif template_key == "camera_enable":
        enabled_policies = [item for item in policies if item.enabled]
        add("摄像头策略已配置", bool(enabled_policies), f"已启用策略 {len(enabled_policies)} 条")
        missing_source = [item.camera_label or item.camera_id for item in enabled_policies if not item.source]
        add("启用策略具备视频源", not missing_source, "缺少视频源：" + "、".join(missing_source[:5]) if missing_source else "视频源完整")
        add("运行守护有最近采样", bool(stability_samples), "已有运行采样" if stability_samples else "建议启用前先记录运行守护采样", warn_only=True)
    elif template_key == "backup_restore":
        add("存在可恢复备份", bool(backups), backups[0].backup_dir if backups else "未找到站点备份")
        if backups:
            verification = verify_site_backup_package(backups[0].backup_dir, project_root=root)
            add("备份完整性校验", bool(verification.get("ok")), "；".join(verification.get("issues") or []) or "校验通过")
    else:
        add("统一模型目录可用", bool(latest_model), latest_model or "未找到统一模型目录中的 .pt 模型")
        add("站点备份已生成", bool(backups), backups[0].backup_dir if backups else "交付前建议先创建站点级备份", warn_only=True)
        add("稳定性采样已留档", bool(stability_samples), "已有运行守护采样" if stability_samples else "建议交付前至少记录一次采样", warn_only=True)
        add("验收报告可追溯", bool(list_field_acceptance_reports(project_root=root)), "验收报告中心已有记录" if list_field_acceptance_reports(project_root=root) else "尚未生成验收报告", warn_only=True)

    return template_name, items


def list_field_inspection_tasks(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[FieldInspectionTaskRecord]:
    """读取现场巡检任务模板执行记录。"""

    records = _list_records_from_index(
        _field_inspection_task_path(project_root),
        "tasks",
        FieldInspectionTaskRecord,
    )
    records = sorted(records, key=lambda item: item.created_at, reverse=True)
    return records[:limit] if limit else records


def run_field_inspection_template(
    template_key: str,
    *,
    project_root: str | Path | None = None,
) -> FieldInspectionTaskRecord:
    """执行预置现场巡检清单，并生成中文留档报告。"""

    root = _get_project_root(project_root)
    key = str(template_key or "delivery").strip().lower()
    if key not in {"delivery", "model_switch", "camera_enable", "backup_restore"}:
        key = "delivery"
    created_at = _now_text()
    task_id = f"field_inspection_{key}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    template_name, items = _build_field_template_items(key, root)
    passed = sum(1 for item in items if item.get("status") == "通过")
    failed = sum(1 for item in items if item.get("status") == "未通过")
    warnings = sum(1 for item in items if item.get("status") == "提醒")
    suggestions = [
        f"{item['name']}：{item['detail']}"
        for item in items
        if item.get("status") in {"提醒", "未通过"}
    ]
    status = "需处理" if failed else ("有提醒" if warnings else "已通过")
    report_dir = _ops_center_dir(root) / "field_inspection_tasks"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{task_id}.md"
    lines = [
        f"# {template_name}",
        "",
        f"- 执行时间：{created_at}",
        f"- 总体状态：{status}",
        f"- 通过：{passed}",
        f"- 未通过：{failed}",
        f"- 提醒：{warnings}",
        "",
        "## 检查项",
    ]
    lines.extend(f"- [{item.get('status')}] {item.get('name')}：{item.get('detail')}" for item in items)
    lines.extend(["", "## 中文修复建议"])
    lines.extend(f"- {item}" for item in suggestions)
    if not suggestions:
        lines.append("- 暂无需要处理的问题，可继续执行现场操作。")
    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    record = FieldInspectionTaskRecord(
        task_id=task_id,
        template_key=key,
        template_name=template_name,
        created_at=created_at,
        status=status,
        passed=passed,
        failed=failed,
        warnings=warnings,
        report_path=str(report_path),
        items=items,
        suggestions=suggestions,
    )
    rows = _read_list_payload(_field_inspection_task_path(root), "tasks")
    rows.insert(0, asdict(record))
    _write_list_payload(_field_inspection_task_path(root), "tasks", rows[:300])
    return record


_LOG_ANOMALY_RULES = {
    "摄像头": ("rtsp", "camera", "videocapture", "frame", "stream", "摄像头", "断流", "掉帧"),
    "模型": ("model", "weights", ".pt", ".onnx", "yolo", "模型", "权重", "推理"),
    "配置": ("config", "yaml", "json", "path", "配置", "路径"),
    "资源": ("cuda", "out of memory", "memory", "disk", "cpu", "gpu", "显存", "内存", "磁盘"),
    "权限": ("permission", "denied", "access", "权限", "拒绝访问", "无权限"),
}


def _discover_log_paths(root: Path) -> list[Path]:
    candidates: list[Path] = []
    for base in (root / "runs", root / "logs"):
        if not base.is_dir():
            continue
        for pattern in ("*.log", "*.txt"):
            candidates.extend(path for path in base.rglob(pattern) if path.is_file())
    candidates.extend(path for path in root.glob("*.log") if path.is_file())
    unique = {str(path.resolve()): path for path in candidates}
    return sorted(unique.values(), key=lambda item: item.stat().st_mtime, reverse=True)[:40]


def list_log_anomaly_reports(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[LogAnomalyReport]:
    """读取日志异常智能归类报告记录。"""

    records = _list_records_from_index(
        _log_anomaly_report_index_path(project_root),
        "reports",
        LogAnomalyReport,
    )
    records = sorted(records, key=lambda item: item.generated_at, reverse=True)
    return records[:limit] if limit else records


def link_runtime_guard_alerts(
    *,
    project_root: str | Path | None = None,
    samples: list[StabilitySampleRecord] | None = None,
    memory_growth_mb: float = 512.0,
    max_threads: int = 80,
    min_fps: float = 5.0,
    notification_sender=None,
) -> list[RuntimeGuardAlertEvent]:
    """把运行守护风险自动推送到消息中心，并生成处置工单。"""

    root = _get_project_root(project_root)
    sample_rows = list(samples) if samples is not None else list_stability_samples(project_root=root, limit=12)
    if not sample_rows:
        return []

    ordered = sorted(sample_rows, key=lambda item: _sort_time_key(getattr(item, "sampled_at", "")))
    latest = ordered[-1]
    oldest = ordered[0]
    latest_at = str(getattr(latest, "sampled_at", "") or _now_text())
    now_text = _now_text()
    issues: list[dict[str, Any]] = []

    latest_memory = _to_float(getattr(latest, "memory_mb", 0.0))
    oldest_memory = _to_float(getattr(oldest, "memory_mb", latest_memory))
    memory_delta = latest_memory - oldest_memory
    if len(ordered) >= 2 and memory_delta >= float(memory_growth_mb):
        issues.append(
            {
                "category": "内存持续增长",
                "severity": "高",
                "summary": f"运行守护发现内存较采样窗口起点增长 {memory_delta:.1f} MB",
                "details": f"起点 {oldest_memory:.1f} MB，最新 {latest_memory:.1f} MB，采样时间 {latest_at}",
                "metric_value": memory_delta,
                "suggestions": [
                    "请优先检查视频流、推理线程和结果缓存是否持续累积。",
                    "建议导出离线诊断包，并保留最近运行守护日报用于远程排查。",
                ],
            }
        )

    latest_threads = _to_int(getattr(latest, "thread_count", 0))
    if latest_threads >= int(max_threads):
        issues.append(
            {
                "category": "线程过多",
                "severity": "高",
                "summary": f"运行守护发现线程数达到 {latest_threads}",
                "details": f"线程阈值 {max_threads}，最新采样时间 {latest_at}",
                "metric_value": float(latest_threads),
                "suggestions": [
                    "请检查训练、验证、消息推送或摄像头流线程是否重复启动。",
                    "建议关闭非必要页面后重新采样，确认线程数是否回落。",
                ],
            }
        )

    latest_fps = _to_float(getattr(latest, "fps", 0.0))
    if 0.0 < latest_fps < float(min_fps):
        issues.append(
            {
                "category": "FPS 过低",
                "severity": "中",
                "summary": f"运行守护发现现场 FPS 仅 {latest_fps:.1f}",
                "details": f"FPS 阈值 {min_fps:.1f}，最新采样时间 {latest_at}",
                "metric_value": latest_fps,
                "suggestions": [
                    "请检查摄像头网络、模型大小、推理设备和后台训练任务是否占用资源。",
                    "建议在摄像头健康历史中心查看同一摄像头的长期趋势。",
                ],
            }
        )

    if not issues:
        return []

    path = _runtime_guard_event_path(root)
    rows = _read_list_payload(path, "events")
    existing_ids = {str(row.get("event_id", "")) for row in rows if isinstance(row, dict)}
    created: list[RuntimeGuardAlertEvent] = []
    for issue in issues:
        event_id = "guard_" + _sha1_text(
            "|".join(
                [
                    str(issue["category"]),
                    latest_at,
                    f"{float(issue['metric_value']):.2f}",
                ]
            )
        )[:12]
        if event_id in existing_ids:
            continue
        event = RuntimeGuardAlertEvent(
            event_id=event_id,
            created_at=now_text,
            category=str(issue["category"]),
            severity=str(issue["severity"]),
            summary=str(issue["summary"]),
            details=str(issue["details"]),
            suggestions=[str(item) for item in issue["suggestions"]],
            sample_at=latest_at,
            metric_value=round(float(issue["metric_value"]), 2),
        )
        ticket = create_alert_ticket(
            {
                "id": event.event_id,
                "rule_name": "运行守护告警联动",
                "matched_classes": event.category,
                "matched_count": 2 if event.severity == "高" else 1,
                "clip_path": event.details,
            },
            project_root=root,
            note=f"{event.summary}。{'；'.join(event.suggestions)}",
        )
        event.ticket_id = ticket.ticket_id
        event.notification_sent = _send_runtime_guard_notification(event, notification_sender)
        created.append(event)
        existing_ids.add(event_id)

    if created:
        rows = [asdict(item) for item in created] + rows
        _write_list_payload(path, "events", rows[:500])
    return created


def classify_log_anomalies(
    log_paths: list[str | Path] | None = None,
    *,
    project_root: str | Path | None = None,
    max_lines: int = 2000,
) -> LogAnomalyReport:
    """按摄像头、模型、配置、资源、权限对 GUI/训练/推理日志做中文归类。"""

    root = _get_project_root(project_root)
    paths = [Path(item) for item in log_paths] if log_paths else _discover_log_paths(root)
    report_id = f"log_anomaly_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    generated_at = _now_text()
    categories: dict[str, dict[str, Any]] = {
        name: {"count": 0, "examples": []}
        for name in (*_LOG_ANOMALY_RULES.keys(), "其他异常")
    }
    total_lines = 0
    source_count = 0
    for raw_path in paths:
        path = raw_path if raw_path.is_absolute() else root / raw_path
        if not path.is_file():
            continue
        source_count += 1
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception:
            continue
        for line in lines[-max_lines:]:
            total_lines += 1
            lowered = line.lower()
            matched = False
            for category, patterns in _LOG_ANOMALY_RULES.items():
                if any(pattern in lowered for pattern in patterns):
                    bucket = categories[category]
                    bucket["count"] += 1
                    if len(bucket["examples"]) < 5:
                        bucket["examples"].append(f"{path.name}: {line[:180]}")
                    matched = True
            if not matched and any(token in lowered for token in ("error", "exception", "traceback", "failed", "warning", "错误", "异常", "失败", "告警")):
                bucket = categories["其他异常"]
                bucket["count"] += 1
                if len(bucket["examples"]) < 5:
                    bucket["examples"].append(f"{path.name}: {line[:180]}")

    suggestions: list[str] = []
    if categories["摄像头"]["count"]:
        suggestions.append("摄像头类异常较多时，请优先检查 RTSP 地址、网络抖动、帧率和摄像头供电。")
    if categories["模型"]["count"]:
        suggestions.append("模型类异常建议核对统一模型目录、默认模型路径、权重格式和 CUDA/ONNX 兼容性。")
    if categories["配置"]["count"]:
        suggestions.append("配置类异常建议检查 config.yaml、数据集 YAML、路径分隔符和文件是否存在。")
    if categories["资源"]["count"]:
        suggestions.append("资源类异常建议查看显存、内存、磁盘剩余空间，并将训练/验证任务进入资源排队中心。")
    if categories["权限"]["count"]:
        suggestions.append("权限类异常建议以管理员权限运行，或检查模型、日志、备份目录的读写权限。")
    if not suggestions:
        suggestions.append("未发现明显异常分类，建议保留日志并继续采样。")

    report_dir = _ops_center_dir(root) / "log_anomaly_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = report_dir / f"{report_id}.md"
    json_path = report_dir / f"{report_id}.json"
    lines = [
        "# 日志异常智能归类报告",
        "",
        f"- 生成时间：{generated_at}",
        f"- 日志来源数：{source_count}",
        f"- 扫描行数：{total_lines}",
        "",
        "## 分类统计",
    ]
    for name, bucket in categories.items():
        lines.append(f"- {name}：{bucket['count']} 条")
    lines.extend(["", "## 典型样例"])
    for name, bucket in categories.items():
        if not bucket["examples"]:
            continue
        lines.append(f"### {name}")
        lines.extend(f"- {item}" for item in bucket["examples"])
    lines.extend(["", "## 中文修复建议"])
    lines.extend(f"- {item}" for item in suggestions)
    markdown_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    record = LogAnomalyReport(
        report_id=report_id,
        generated_at=generated_at,
        source_count=source_count,
        total_lines=total_lines,
        categories=categories,
        suggestions=suggestions,
        markdown_path=str(markdown_path),
        json_path=str(json_path),
    )
    _write_json(json_path, asdict(record))
    rows = _read_list_payload(_log_anomaly_report_index_path(root), "reports")
    rows.insert(0, asdict(record))
    _write_list_payload(_log_anomaly_report_index_path(root), "reports", rows[:200])
    return record


