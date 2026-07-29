"""Multi-site operational overview helpers."""
from __future__ import annotations

from yolov8.utils.ops_multi_site_registry_common import (
    Any,
    MultiSiteOpsSnapshot,
    Path,
    _facade,
    _get_project_root,
    _multi_site_overview_path,
    _now_text,
    _risk_level,
    _slug,
    _write_list_payload,
    asdict,
    build_production_dashboard_snapshot,
)


def _normalize_site_overview_inputs(site_roots: Any, fallback_root: Path) -> list[dict[str, str]]:
    if not site_roots:
        registry_sites = _facade().list_multi_site_registry_sites(project_root=fallback_root, enabled_only=True)
        if registry_sites:
            return [
                {"site_id": item.site_id, "site_name": item.site_name, "project_root": item.project_root}
                for item in registry_sites
            ]
        return [{"site_id": "local", "site_name": "本站点", "project_root": str(fallback_root)}]
    items: list[dict[str, str]] = []
    if isinstance(site_roots, dict):
        iterable = site_roots.items()
        for site_name, value in iterable:
            if isinstance(value, dict):
                root = value.get("project_root") or value.get("root") or value.get("path") or ""
                name = value.get("site_name") or value.get("name") or site_name
                site_id = value.get("site_id") or _slug(str(site_name), "site")
            else:
                root = value
                name = site_name
                site_id = _slug(str(site_name), "site")
            items.append({"site_id": str(site_id), "site_name": str(name), "project_root": str(root)})
        return items
    for index, value in enumerate(site_roots if isinstance(site_roots, (list, tuple, set)) else [site_roots], start=1):
        if isinstance(value, dict):
            root = value.get("project_root") or value.get("root") or value.get("path") or fallback_root
            name = value.get("site_name") or value.get("name") or f"站点{index}"
            site_id = value.get("site_id") or _slug(str(name), f"site_{index}")
        else:
            root = value
            name = Path(str(value)).name or f"站点{index}"
            site_id = _slug(str(name), f"site_{index}")
        items.append({"site_id": str(site_id), "site_name": str(name), "project_root": str(root)})
    return items


def build_multi_site_ops_overview(
    site_roots: Any = None,
    *,
    project_root: str | Path | None = None,
    persist: bool = True,
) -> list[MultiSiteOpsSnapshot]:
    """汇总多个站点的摄像头、模型、工单、备份、资源与稳定性风险。"""

    root = _get_project_root(project_root)
    generated_at = _now_text()
    records: list[MultiSiteOpsSnapshot] = []
    for item in _normalize_site_overview_inputs(site_roots, root):
        site_root = Path(item["project_root"]).resolve()
        try:
            snapshot = build_production_dashboard_snapshot(project_root=site_root)
            risk = 0.0
            suggestions: list[str] = []
            if snapshot.alert_ticket_open:
                risk += min(snapshot.alert_ticket_open * 8, 30)
                suggestions.append(f"有 {snapshot.alert_ticket_open} 个未闭环工单，建议优先处理。")
            if snapshot.latest_stability_status == "有风险":
                risk += 20
                suggestions.append("最近稳定性巡检存在风险，请查看运行守护报告。")
            elif snapshot.latest_stability_status == "未巡检":
                risk += 8
                suggestions.append("尚未巡检稳定性，建议补充日报/周报采样。")
            if not snapshot.latest_backup_dir:
                risk += 15
                suggestions.append("尚未发现站点备份，建议先创建可恢复备份。")
            if snapshot.resource_queue_waiting:
                risk += min(snapshot.resource_queue_waiting * 5, 15)
                suggestions.append("存在等待资源的训练/验证任务，建议排查 CUDA、磁盘和 CPU 占用。")
            if snapshot.camera_total and snapshot.camera_policy_enabled < snapshot.camera_total:
                risk += 5
                suggestions.append("部分摄像头策略未启用，请确认是否为计划内停用。")
            if not snapshot.latest_model:
                risk += 8
                suggestions.append("暂无生产模型发布记录，请确认默认模型是否已设定。")
            if not suggestions:
                suggestions.append("当前站点暂无明显运维风险，建议持续采样和留档。")
            records.append(
                MultiSiteOpsSnapshot(
                    site_id=item["site_id"],
                    site_name=item["site_name"],
                    project_root=str(site_root),
                    generated_at=generated_at,
                    camera_total=snapshot.camera_total,
                    camera_policy_enabled=snapshot.camera_policy_enabled,
                    latest_model=snapshot.latest_model,
                    open_ticket_total=snapshot.alert_ticket_open,
                    latest_stability_status=snapshot.latest_stability_status,
                    latest_backup_dir=snapshot.latest_backup_dir,
                    resource_queue_waiting=snapshot.resource_queue_waiting,
                    risk_score=min(round(risk, 1), 100.0),
                    risk_level=_risk_level(risk),
                    suggestions=suggestions,
                )
            )
        except Exception as exc:
            records.append(
                MultiSiteOpsSnapshot(
                    site_id=item["site_id"],
                    site_name=item["site_name"],
                    project_root=str(site_root),
                    generated_at=generated_at,
                    risk_score=85.0,
                    risk_level="高",
                    suggestions=[f"站点读取失败：{exc}", "请确认站点路径、权限和配置文件是否可用。"],
                )
            )
    records = sorted(records, key=lambda value: value.risk_score, reverse=True)
    if persist:
        _write_list_payload(_multi_site_overview_path(root), "sites", [asdict(record) for record in records])
    return records
