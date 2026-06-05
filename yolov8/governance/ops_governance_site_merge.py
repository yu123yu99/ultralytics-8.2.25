from __future__ import annotations

from pathlib import Path
from typing import Any

from yolov8.governance.ops_governance_site_merge_apply import apply_multi_site_three_way_merge as _apply_multi_site_three_way_merge
from yolov8.governance.ops_governance_site_merge_baseline import (
    _resolve_baseline_template,
    list_multi_site_baseline_templates as _list_multi_site_baseline_templates,
    save_multi_site_baseline_template as _save_multi_site_baseline_template,
)
from yolov8.governance.ops_governance_site_merge_diff import (
    build_multi_site_three_way_diff as _build_multi_site_three_way_diff,
    list_multi_site_three_way_diffs as _list_multi_site_three_way_diffs,
)
from yolov8.governance.ops_governance_site_merge_records import (
    OpsSiteBaselineTemplateRecord as _OpsSiteBaselineTemplateRecord,
    OpsSiteThreeWayDiffRecord as _OpsSiteThreeWayDiffRecord,
)
from yolov8.governance.ops_governance_site_merge_store import (
    _baseline_index_path,
    _build_item_diff_rows,
    _coerce_baseline,
    _coerce_three_way,
    _compare_component,
    _load_baseline_rows,
    _load_three_way_rows,
    _policy_summary,
    _policy_to_row,
    _rule_summary,
    _rule_to_row,
)


class _HubProxy:
    def __getattr__(self, name: str):
        import yolov8.utils.ops_feature_hub as hub

        return getattr(hub, name)


_hub = _HubProxy()


class OpsSiteBaselineTemplateRecord(_OpsSiteBaselineTemplateRecord):
    pass


class OpsSiteThreeWayDiffRecord(_OpsSiteThreeWayDiffRecord):
    pass


def _read_site_default_models(project_root: str | Path | None = None):
    return _hub._read_site_default_models(project_root)


def _read_alert_rules_for_site(project_root: str | Path | None = None):
    return _hub._read_alert_rules_for_site(project_root)


def list_camera_inference_policies(*, project_root: str | Path | None = None):
    return _hub.list_camera_inference_policies(project_root=project_root)


def build_multi_site_sync_previews(*, project_root: str | Path | None = None, target_site_ids=None):
    return _hub.build_multi_site_sync_previews(project_root=project_root, target_site_ids=target_site_ids)


def list_multi_site_registry_sites(*, project_root: str | Path | None = None):
    return _hub.list_multi_site_registry_sites(project_root=project_root)


def sync_multi_site_configuration(*, project_root: str | Path | None = None, **kwargs):
    return _hub.sync_multi_site_configuration(project_root=project_root, **kwargs)


def _write_site_default_models(project_root: str | Path | None, inference_model: str, training_model: str):
    return _hub._write_site_default_models(project_root, inference_model, training_model)


def _write_list_payload(path: str | Path, key: str, rows: list[dict[str, Any]]):
    return _hub._write_list_payload(path, key, rows)


def _write_alert_rules_for_site(project_root: str | Path | None, rows: list[dict[str, Any]]):
    return _hub._write_alert_rules_for_site(project_root, rows)


def save_multi_site_baseline_template(
    *,
    project_root: str | Path | None = None,
    name: str = "",
    site_group: str = "",
    note: str = "",
    template_id: str = "",
) -> OpsSiteBaselineTemplateRecord:
    return _save_multi_site_baseline_template(
        project_root=project_root,
        name=name,
        site_group=site_group,
        note=note,
        template_id=template_id,
    )


def list_multi_site_baseline_templates(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsSiteBaselineTemplateRecord]:
    return _list_multi_site_baseline_templates(project_root=project_root, limit=limit)


def build_multi_site_three_way_diff(
    *,
    project_root: str | Path | None = None,
    template_id: str = "",
    target_site_ids: list[str] | tuple[str, ...] | None = None,
) -> list[OpsSiteThreeWayDiffRecord]:
    return _build_multi_site_three_way_diff(
        project_root=project_root,
        template_id=template_id,
        target_site_ids=target_site_ids,
    )


def list_multi_site_three_way_diffs(
    *,
    project_root: str | Path | None = None,
    site_id: str = "",
    limit: int | None = None,
) -> list[OpsSiteThreeWayDiffRecord]:
    return _list_multi_site_three_way_diffs(project_root=project_root, site_id=site_id, limit=limit)


def apply_multi_site_three_way_merge(
    *,
    project_root: str | Path | None = None,
    template_id: str = "",
    target_site_ids: list[str] | tuple[str, ...] | None = None,
    merge_default_model: bool | None = None,
    selected_camera_ids: list[str] | tuple[str, ...] | None = None,
    selected_rule_ids: list[str] | tuple[str, ...] | None = None,
):
    return _apply_multi_site_three_way_merge(
        project_root=project_root,
        template_id=template_id,
        target_site_ids=target_site_ids,
        merge_default_model=merge_default_model,
        selected_camera_ids=selected_camera_ids,
        selected_rule_ids=selected_rule_ids,
    )


__all__ = [
    "OpsSiteBaselineTemplateRecord",
    "OpsSiteThreeWayDiffRecord",
    "apply_multi_site_three_way_merge",
    "build_multi_site_three_way_diff",
    "list_multi_site_baseline_templates",
    "list_multi_site_three_way_diffs",
    "save_multi_site_baseline_template",
]
