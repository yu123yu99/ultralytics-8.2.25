"""Multi-site registry CRUD helpers."""
from __future__ import annotations

from yolov8.utils.ops_multi_site_registry_common import (
    Any,
    MultiSiteOpsSnapshot,
    MultiSiteRegistrySite,
    Path,
    _list_records_from_index,
    _multi_site_overview_path,
    _multi_site_registry_path,
    _read_list_payload,
    _slug,
    _to_bool,
    _write_list_payload,
    asdict,
)


def _coerce_registry_site(item: MultiSiteRegistrySite | dict[str, Any]) -> MultiSiteRegistrySite | None:
    payload = asdict(item) if isinstance(item, MultiSiteRegistrySite) else dict(item or {})
    project_root_text = str(payload.get("project_root") or "").strip()
    if not project_root_text:
        return None
    site_root = Path(project_root_text).resolve()
    site_id = str(payload.get("site_id") or _slug(str(payload.get("site_name") or site_root.name), "site"))
    return MultiSiteRegistrySite(
        site_id=site_id,
        site_name=str(payload.get("site_name") or site_root.name or site_id),
        project_root=str(site_root),
        enabled=_to_bool(payload.get("enabled", True), True),
        group_name=str(payload.get("group_name") or ""),
        note=str(payload.get("note") or ""),
    )


def list_multi_site_ops_overview(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[MultiSiteOpsSnapshot]:
    """读取最近一次多站点运维总览。"""

    records = _list_records_from_index(_multi_site_overview_path(project_root), "sites", MultiSiteOpsSnapshot)
    records = sorted(records, key=lambda item: (item.risk_score, item.site_name), reverse=True)
    return records[:limit] if limit else records


def list_multi_site_registry_sites(
    *,
    project_root: str | Path | None = None,
    enabled_only: bool = False,
) -> list[MultiSiteRegistrySite]:
    """读取多站点注册表。"""

    records: list[MultiSiteRegistrySite] = []
    for row in _read_list_payload(_multi_site_registry_path(project_root), "sites"):
        if not isinstance(row, dict):
            continue
        record = _coerce_registry_site(row)
        if record is not None:
            records.append(record)
    records = sorted(records, key=lambda item: (not item.enabled, item.site_name.lower()))
    if enabled_only:
        records = [item for item in records if item.enabled]
    return records


def list_multi_site_registry_groups(
    *,
    project_root: str | Path | None = None,
    enabled_only: bool = False,
) -> list[str]:
    """读取多站点注册表中的站点分组。"""

    groups = {
        str(item.group_name or "").strip()
        for item in list_multi_site_registry_sites(project_root=project_root, enabled_only=enabled_only)
    }
    groups.discard("")
    return sorted(groups)


def save_multi_site_registry_sites(
    sites: list[MultiSiteRegistrySite | dict[str, Any]],
    *,
    project_root: str | Path | None = None,
) -> list[MultiSiteRegistrySite]:
    """保存多站点注册表。"""

    normalized: list[MultiSiteRegistrySite] = []
    seen: set[str] = set()
    for item in sites:
        record = _coerce_registry_site(item)
        if record is None:
            continue
        dedupe_key = f"{record.site_id}|{record.project_root}".lower()
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        normalized.append(record)
    _write_list_payload(_multi_site_registry_path(project_root), "sites", [asdict(item) for item in normalized])
    return normalized


def register_multi_site_project(
    site_name: str,
    site_root: str | Path,
    *,
    project_root: str | Path | None = None,
    site_id: str = "",
    note: str = "",
    enabled: bool = True,
    group_name: str = "",
) -> MultiSiteRegistrySite:
    """把一个站点加入多站点注册表。"""

    target_root = Path(site_root).resolve()
    records = list_multi_site_registry_sites(project_root=project_root)
    desired_id = str(site_id or _slug(site_name or target_root.name, "site"))
    updated = False
    for index, item in enumerate(records):
        if Path(item.project_root).resolve() == target_root or item.site_id == desired_id:
            records[index] = MultiSiteRegistrySite(
                site_id=desired_id,
                site_name=site_name or item.site_name,
                project_root=str(target_root),
                enabled=enabled,
                group_name=group_name or getattr(item, "group_name", ""),
                note=note or item.note,
            )
            updated = True
            break
    if not updated:
        records.append(
            MultiSiteRegistrySite(
                site_id=desired_id,
                site_name=site_name or target_root.name or desired_id,
                project_root=str(target_root),
                enabled=enabled,
                group_name=group_name,
                note=note,
            )
        )
    saved = save_multi_site_registry_sites(records, project_root=project_root)
    for item in saved:
        if item.site_id == desired_id:
            return item
    return saved[-1]
