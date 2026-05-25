"""运维策略状态与台账 helper。"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import yolov8.utils.ops_feature_hub as _hub
from yolov8.utils.ops_feature_hub import (
    OpsPolicyExecutionRecord,
    OpsPolicyRollbackRecord,
    OpsPolicyRule,
)
from yolov8.utils.ops_policy_runtime import (
    _list_policy_registry_sites,
    _resolve_policy_callable,
    _save_policy_registry_sites,
)


def _policy_path(project_root: str | Path | None = None) -> Path:
    return _hub._ops_policy_orchestration_path(project_root)


def _read_policy_rows(project_root: str | Path | None, key: str) -> list[dict[str, Any]]:
    return _hub._read_list_payload(_policy_path(project_root), key)


def _write_policy_rows(
    project_root: str | Path | None,
    key: str,
    rows: list[dict[str, Any]],
    *,
    limit: int | None = None,
) -> None:
    payload = rows[:limit] if limit is not None else rows
    _hub._write_list_payload(_policy_path(project_root), key, payload)


def _list_policy_records(
    project_root: str | Path | None,
    key: str,
    record_cls: type[Any],
) -> list[Any]:
    return _hub._list_records_from_index(_policy_path(project_root), key, record_cls)


def _run_ops_policy_orchestration_entry(
    *,
    project_root: str | Path | None = None,
    rule_ids: list[str] | tuple[str, ...] | None = None,
    site_ids: list[str] | tuple[str, ...] | None = None,
    dry_run: bool = False,
) -> list[OpsPolicyExecutionRecord]:
    runner = _resolve_policy_callable(
        "run_ops_policy_orchestration",
        module_name="yolov8.utils.ops_policy",
    )
    if callable(runner):
        return list(
            runner(
                project_root=project_root,
                rule_ids=rule_ids,
                site_ids=site_ids,
                dry_run=dry_run,
            )
        )
    return []


def _recent_ops_policy_cooldown_hit(
    rule: OpsPolicyRule,
    *,
    site_id: str,
    project_root: str | Path | None = None,
) -> bool:
    loader = _resolve_policy_callable(
        "list_ops_policy_orchestration_runs",
        module_name="yolov8.utils.ops_policy",
    )
    records = list(loader(project_root=project_root, limit=300)) if callable(loader) else []
    cutoff = datetime.now() - _hub.timedelta(minutes=max(int(rule.cooldown_minutes or 60), 1))
    for record in records:
        if record.rule_id != rule.rule_id or str(record.site_id or "") != str(site_id or ""):
            continue
        executed = _hub._parse_time(record.executed_at)
        if executed is not None and executed >= cutoff:
            return True
    return False


def _clear_ops_policy_sync_pause_marker(
    *,
    project_root: str | Path | None = None,
    site_id: str = "",
) -> list[Any]:
    records = _list_policy_registry_sites(project_root=project_root, enabled_only=False)
    selected = str(site_id or "").strip()
    changed = []
    updated = []
    for site in records:
        if selected and site.site_id != selected:
            updated.append(site)
            continue
        note = str(site.note or "")
        if _hub._OPS_POLICY_SYNC_PAUSE_MARKER not in note:
            updated.append(site)
            continue
        kept_lines = [line for line in note.splitlines() if _hub._OPS_POLICY_SYNC_PAUSE_MARKER not in line]
        new_site = _hub.MultiSiteRegistrySite(
            site_id=site.site_id,
            site_name=site.site_name,
            project_root=site.project_root,
            enabled=site.enabled,
            group_name=site.group_name,
            note="\n".join(kept_lines).strip(),
        )
        changed.append(new_site)
        updated.append(new_site)
    if changed:
        _save_policy_registry_sites(updated, project_root=project_root)
    return changed


def _record_ops_policy_rollback(
    record: OpsPolicyRollbackRecord,
    *,
    project_root: str | Path | None = None,
) -> OpsPolicyRollbackRecord:
    rows = _read_policy_rows(project_root, "rollbacks")
    rows.insert(0, asdict(record))
    _write_policy_rows(project_root, "rollbacks", rows, limit=300)
    return record
