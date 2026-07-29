"""Multi-site configuration preview, sync, and export helpers."""
from __future__ import annotations

from yolov8.utils.ops_multi_site_registry_common import (
    MultiSiteSyncExportBundle,
    MultiSiteSyncPreview,
    MultiSiteSyncRecord,
    Path,
    _OPS_POLICY_SYNC_PAUSE_MARKER,
    _camera_policy_path,
    _count_alert_rule_differences,
    _count_camera_policy_differences,
    _facade,
    _get_project_root,
    _list_records_from_index,
    _multi_site_sync_path,
    _now_text,
    _ops_center_dir,
    _read_alert_rules_for_site,
    _read_list_payload,
    _read_site_default_models,
    _resolve_local_site_identity,
    _sha1_text,
    _site_config_path,
    _write_alert_rules_for_site,
    _write_json,
    _write_list_payload,
    _write_site_default_models,
    asdict,
    csv,
    datetime,
    hashlib,
    json,
    list_camera_inference_policies,
)


def list_multi_site_sync_records(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[MultiSiteSyncRecord]:
    """读取多站点模型/配置同步记录。"""

    records = _list_records_from_index(_multi_site_sync_path(project_root), "records", MultiSiteSyncRecord)
    records = sorted(records, key=lambda item: item.created_at, reverse=True)
    return records[:limit] if limit else records


def _match_multi_site_sync_health_filter(preview: MultiSiteSyncPreview, health_filter: str = "") -> bool:
    selected = str(health_filter or "全部站点").strip()
    if selected in {"", "全部", "全部站点"}:
        return True
    if selected == "仅健康站点":
        return preview.enabled and preview.health_status in {"正常", "低风险"}
    if selected == "有风险站点":
        return (
            "中风险" in preview.health_status
            or "高风险" in preview.health_status
            or "配置待修复" in preview.health_status
        )
    if selected == "高风险站点":
        return "高风险" in preview.health_status or "配置待修复" in preview.health_status
    if selected == "停用站点":
        return not preview.enabled
    return selected in preview.health_status


def build_multi_site_sync_previews(
    *,
    project_root: str | Path | None = None,
    target_site_ids: list[str] | tuple[str, ...] | None = None,
) -> list[MultiSiteSyncPreview]:
    """比较本站点与已注册站点的默认模型、摄像头策略和告警规则差异。"""

    root = _get_project_root(project_root)
    source_model, source_training_model = _read_site_default_models(root)
    source_policies = list_camera_inference_policies(project_root=root)
    source_rules = _read_alert_rules_for_site(root)
    selected_ids = {str(item) for item in (target_site_ids or []) if str(item).strip()}
    sync_history = _facade().list_multi_site_sync_records(project_root=root, limit=500)
    last_sync_map = {item.target_site_id: item.created_at for item in sync_history}
    try:
        overview_items = _facade().build_multi_site_ops_overview(project_root=root, persist=False)
    except Exception:
        overview_items = []
    overview_map = {item.site_id: item for item in overview_items}

    records: list[MultiSiteSyncPreview] = []
    for site in _facade().list_multi_site_registry_sites(project_root=root):
        site_root = Path(site.project_root).resolve()
        if site_root == root.resolve():
            continue
        if selected_ids and site.site_id not in selected_ids:
            continue

        target_model, target_training_model = _read_site_default_models(site_root)
        target_policies = list_camera_inference_policies(project_root=site_root)
        target_rules = _read_alert_rules_for_site(site_root)
        model_diff = bool(
            source_model != target_model or source_training_model != target_training_model
        )
        camera_diff_count = _count_camera_policy_differences(source_policies, target_policies)
        rule_diff_count = _count_alert_rule_differences(source_rules, target_rules)
        sync_needed = bool(model_diff or camera_diff_count or rule_diff_count)
        overview = overview_map.get(site.site_id)
        suggestions: list[str] = []
        if not site.enabled:
            suggestions.append("该站点当前处于停用状态，同步前建议先确认是否仍需纳入运维范围。")
        if model_diff:
            suggestions.append("默认模型与本站点不一致，可同步统一生产/验证默认模型。")
        if camera_diff_count:
            suggestions.append(f"有 {camera_diff_count} 条摄像头策略存在差异，建议统一策略阈值、ROI 与告警规则。")
        if rule_diff_count:
            suggestions.append(f"有 {rule_diff_count} 条告警规则差异，建议同步规则库避免现场行为不一致。")
        if not suggestions:
            suggestions.append("该站点与本站点配置已基本一致。")
        health_status = "配置待修复"
        if overview is not None:
            health_status = f"{overview.risk_level}风险"
        elif _site_config_path(site_root).is_file():
            health_status = "正常"

        records.append(
            MultiSiteSyncPreview(
                site_id=site.site_id,
                site_name=site.site_name,
                project_root=str(site_root),
                enabled=site.enabled,
                health_status=health_status,
                source_model_path=source_model,
                target_model_path=target_model,
                model_diff=model_diff,
                source_camera_policy_count=len(source_policies),
                target_camera_policy_count=len(target_policies),
                camera_policy_diff_count=camera_diff_count,
                source_alert_rule_count=len(source_rules),
                target_alert_rule_count=len(target_rules),
                alert_rule_diff_count=rule_diff_count,
                sync_needed=sync_needed,
                last_synced_at=last_sync_map.get(site.site_id, ""),
                suggestions=suggestions,
            )
        )
    return sorted(records, key=lambda item: (not item.sync_needed, not item.enabled, item.site_name.lower()))


def sync_multi_site_configuration(
    *,
    project_root: str | Path | None = None,
    target_site_ids: list[str] | tuple[str, ...] | None = None,
    sync_default_model: bool = True,
    sync_camera_policies: bool = True,
    sync_alert_rules: bool = True,
    note: str = "",
) -> list[MultiSiteSyncRecord]:
    """将本站点默认模型、摄像头策略和告警规则同步到选中的注册站点。"""

    root = _get_project_root(project_root)
    source_site_id, source_site_name = _resolve_local_site_identity(root)
    source_model, source_training_model = _read_site_default_models(root)
    source_policies = list_camera_inference_policies(project_root=root)
    source_rules = _read_alert_rules_for_site(root)
    selected_ids = {str(item) for item in (target_site_ids or []) if str(item).strip()}
    targets = [
        item
        for item in _facade().list_multi_site_registry_sites(project_root=root)
        if Path(item.project_root).resolve() != root.resolve()
        and item.enabled
        and _OPS_POLICY_SYNC_PAUSE_MARKER not in str(item.note or "")
        and (not selected_ids or item.site_id in selected_ids)
    ]
    if not targets:
        return []

    report_dir = _ops_center_dir(root) / "multi_site_sync_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    records: list[MultiSiteSyncRecord] = []
    rows = _read_list_payload(_multi_site_sync_path(root), "records")
    started_dt = datetime.now()
    created_at = _now_text(started_dt)
    source_policy_rows = [asdict(item) for item in source_policies]
    for site in targets:
        site_root = Path(site.project_root).resolve()
        if sync_default_model and source_model:
            _write_site_default_models(site_root, source_model, source_training_model or source_model)
        if sync_camera_policies:
            _write_list_payload(_camera_policy_path(site_root), "policies", source_policy_rows)
        if sync_alert_rules:
            _write_alert_rules_for_site(site_root, source_rules)

        checksum_payload = {
            "default_model": source_model if sync_default_model else "",
            "camera_policies": source_policy_rows if sync_camera_policies else [],
            "alert_rules": source_rules if sync_alert_rules else [],
        }
        checksum_sha256 = hashlib.sha256(
            json.dumps(checksum_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        sync_id = (
            f"sync_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_"
            f"{_sha1_text(site.site_id + str(site_root))[:6]}"
        )
        report_path = report_dir / f"{sync_id}.md"
        report_lines = [
            "# 多站点模型/配置同步报告",
            "",
            f"- 同步时间：{created_at}",
            f"- 源站点：{source_site_name} ({root})",
            f"- 目标站点：{site.site_name} ({site_root})",
            f"- 默认模型同步：{'是' if sync_default_model else '否'}",
            f"- 摄像头策略同步：{'是' if sync_camera_policies else '否'}",
            f"- 告警规则同步：{'是' if sync_alert_rules else '否'}",
            f"- 模型路径：{source_model or '-'}",
            f"- 摄像头策略条数：{len(source_policies)}",
            f"- 告警规则条数：{len(source_rules)}",
            f"- 校验值：{checksum_sha256}",
            "",
            "## 备注",
            f"- {note or '通过多站点同步中心执行一键同步。'}",
        ]
        report_path.write_text("\n".join(report_lines).rstrip() + "\n", encoding="utf-8")
        record = MultiSiteSyncRecord(
            sync_id=sync_id,
            created_at=created_at,
            source_site_id=source_site_id,
            source_site_name=source_site_name,
            source_project_root=str(root),
            target_site_id=site.site_id,
            target_site_name=site.site_name,
            target_project_root=str(site_root),
            default_model_path=source_model,
            synced_default_model=bool(sync_default_model),
            synced_camera_policies=bool(sync_camera_policies),
            synced_alert_rules=bool(sync_alert_rules),
            camera_policy_count=len(source_policies),
            alert_rule_count=len(source_rules),
            checksum_sha256=checksum_sha256,
            status="已完成",
            note=note or "通过多站点同步中心执行。",
            report_path=str(report_path),
        )
        records.append(record)
        rows.insert(0, asdict(record))
    _write_list_payload(_multi_site_sync_path(root), "records", rows[:500])
    return records


def export_multi_site_sync_report(
    *,
    project_root: str | Path | None = None,
    target_site_ids: list[str] | tuple[str, ...] | None = None,
    health_filter: str = "全部站点",
) -> MultiSiteSyncExportBundle:
    """导出当前多站点同步筛选结果，便于留档与批量汇报。"""

    root = _get_project_root(project_root)
    previews = [
        item
        for item in _facade().build_multi_site_sync_previews(project_root=root, target_site_ids=target_site_ids)
        if _match_multi_site_sync_health_filter(item, health_filter)
    ]
    selected_ids = {item.site_id for item in previews}
    sync_records = [
        item
        for item in _facade().list_multi_site_sync_records(project_root=root, limit=500)
        if not selected_ids or item.target_site_id in selected_ids
    ]
    generated_at = _now_text()
    export_id = f"sync_export_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    export_dir = _ops_center_dir(root) / "multi_site_sync_exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = export_dir / f"{export_id}.md"
    csv_path = export_dir / f"{export_id}.csv"
    json_path = export_dir / f"{export_id}.json"

    payload = {
        "export_id": export_id,
        "generated_at": generated_at,
        "health_filter": health_filter,
        "target_site_ids": list(target_site_ids or []),
        "preview_count": len(previews),
        "previews": [asdict(item) for item in previews],
        "recent_sync_records": [asdict(item) for item in sync_records[:50]],
    }
    _write_json(json_path, payload)

    with csv_path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "站点名称",
                "站点ID",
                "项目路径",
                "站点状态",
                "健康状态",
                "默认模型差异",
                "摄像头策略差异数",
                "告警规则差异数",
                "需要同步",
                "上次同步",
                "建议",
            ]
        )
        for item in previews:
            writer.writerow(
                [
                    item.site_name,
                    item.site_id,
                    item.project_root,
                    "启用" if item.enabled else "停用",
                    item.health_status,
                    "是" if item.model_diff else "否",
                    item.camera_policy_diff_count,
                    item.alert_rule_diff_count,
                    "是" if item.sync_needed else "否",
                    item.last_synced_at or "",
                    "；".join(item.suggestions),
                ]
            )

    markdown_lines = [
        "# 多站点同步筛选报告",
        "",
        f"- 导出时间：{generated_at}",
        f"- 健康筛选：{health_filter}",
        f"- 站点数量：{len(previews)}",
        "",
        "## 站点概览",
    ]
    if previews:
        for item in previews:
            markdown_lines.extend(
                [
                    f"### {item.site_name}",
                    f"- 站点状态：{'启用' if item.enabled else '停用'}",
                    f"- 健康状态：{item.health_status}",
                    f"- 默认模型差异：{'有差异' if item.model_diff else '一致'}",
                    f"- 摄像头策略差异：{item.camera_policy_diff_count} 条",
                    f"- 告警规则差异：{item.alert_rule_diff_count} 条",
                    f"- 上次同步：{item.last_synced_at or '未同步'}",
                    *[f"- 建议：{tip}" for tip in item.suggestions[:3]],
                    "",
                ]
            )
    else:
        markdown_lines.extend(["- 当前筛选下没有匹配站点。", ""])

    markdown_lines.append("## 最近同步记录")
    if sync_records:
        for item in sync_records[:10]:
            markdown_lines.append(
                f"- {item.created_at} | {item.target_site_name} | "
                f"模型{'是' if item.synced_default_model else '否'} / "
                f"策略{'是' if item.synced_camera_policies else '否'} / "
                f"规则{'是' if item.synced_alert_rules else '否'}"
            )
    else:
        markdown_lines.append("- 暂无同步记录。")
    markdown_path.write_text("\n".join(markdown_lines).rstrip() + "\n", encoding="utf-8")

    return MultiSiteSyncExportBundle(
        export_id=export_id,
        generated_at=generated_at,
        health_filter=health_filter,
        target_count=len(previews),
        markdown_path=str(markdown_path),
        csv_path=str(csv_path),
        json_path=str(json_path),
    )
