"""Shared helpers for multi-site registry modules."""
from __future__ import annotations

import sys

from yolov8.utils.ops_feature_hub_compat import (
    Any,
    CameraInferencePolicy,
    MultiSiteOpsSnapshot,
    MultiSiteRegistrySite,
    MultiSiteSyncExportBundle,
    MultiSiteSyncPreview,
    MultiSiteSyncRecord,
    Path,
    _OPS_POLICY_SYNC_PAUSE_MARKER,
    _camera_policy_path,
    _get_project_root,
    _list_records_from_index,
    _multi_site_overview_path,
    _multi_site_registry_path,
    _multi_site_sync_path,
    _normalize_path_text,
    _now_text,
    _ops_center_dir,
    _read_json,
    _read_list_payload,
    _risk_level,
    _sha1_text,
    _slug,
    _to_bool,
    _to_float,
    _write_json,
    _write_list_payload,
    asdict,
    build_production_dashboard_snapshot,
    csv,
    datetime,
    hashlib,
    json,
    list_camera_inference_policies,
    yaml,
)

__all__ = [
    "Any",
    "CameraInferencePolicy",
    "MultiSiteOpsSnapshot",
    "MultiSiteRegistrySite",
    "MultiSiteSyncExportBundle",
    "MultiSiteSyncPreview",
    "MultiSiteSyncRecord",
    "Path",
    "_OPS_POLICY_SYNC_PAUSE_MARKER",
    "_camera_policy_path",
    "_get_project_root",
    "_list_records_from_index",
    "_multi_site_overview_path",
    "_multi_site_registry_path",
    "_multi_site_sync_path",
    "_normalize_path_text",
    "_now_text",
    "_ops_center_dir",
    "_read_json",
    "_read_list_payload",
    "_risk_level",
    "_sha1_text",
    "_slug",
    "_to_bool",
    "_to_float",
    "_write_json",
    "_write_list_payload",
    "asdict",
    "build_production_dashboard_snapshot",
    "csv",
    "datetime",
    "hashlib",
    "json",
    "list_camera_inference_policies",
    "yaml",
]

def _facade():
    return sys.modules["yolov8.utils.ops_multi_site_registry"]


def _resolve_local_site_identity(project_root: str | Path | None = None) -> tuple[str, str]:
    root = _get_project_root(project_root)
    for item in _facade().list_multi_site_registry_sites(project_root=root):
        try:
            if Path(item.project_root).resolve() == root.resolve():
                return item.site_id, item.site_name
        except OSError:
            continue  # noqa: S112 - an inaccessible remote site path cannot identify the local site
    return "local", (root.name or "本站点")


def _resolve_site_group_name(site: MultiSiteRegistrySite | Any) -> str:
    return str(getattr(site, "group_name", "") or "").strip() or "未分组"


def _site_config_path(site_root: str | Path) -> Path:
    return Path(site_root) / "config.yaml"


def _read_site_config(site_root: str | Path) -> dict[str, Any]:
    path = _site_config_path(site_root)
    if not path.is_file():
        return {}
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_site_config(site_root: str | Path, payload: dict[str, Any]) -> Path:
    path = _site_config_path(site_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)
    path.write_text(text, encoding="utf-8")
    return path


def _get_nested_value(payload: dict[str, Any], *keys: str, default: Any = "") -> Any:
    current: Any = payload
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key)
    return default if current in (None, "") else current


def _set_nested_value(payload: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    current = payload
    for key in path[:-1]:
        branch = current.get(key)
        if not isinstance(branch, dict):
            branch = {}
            current[key] = branch
        current = branch
    current[path[-1]] = value


def _read_site_default_models(site_root: str | Path) -> tuple[str, str]:
    payload = _read_site_config(site_root)
    inference_model = _normalize_path_text(
        _get_nested_value(payload, "prediction", "model_path", default="")
        or _get_nested_value(payload, "prediction", "model", default="")
        or _get_nested_value(payload, "model", "path", default="")
    )
    training_model = _normalize_path_text(
        _get_nested_value(payload, "training", "model_path", default="") or inference_model
    )
    return inference_model, training_model


def _write_site_default_models(site_root: str | Path, inference_model: str, training_model: str) -> str:
    payload = _read_site_config(site_root)
    _set_nested_value(payload, ("prediction", "model_path"), inference_model)
    _set_nested_value(payload, ("training", "model_path"), training_model or inference_model)
    _write_site_config(site_root, payload)
    return inference_model


def _alert_rule_file(site_root: str | Path) -> Path:
    return Path(site_root) / "yolov8" / "config" / "alert_rules.json"


def _read_alert_rules_for_site(site_root: str | Path) -> list[dict[str, Any]]:
    path = _alert_rule_file(site_root)
    payload = _read_json(path, [])
    return [dict(item) for item in payload if isinstance(item, dict)] if isinstance(payload, list) else []


def _write_alert_rules_for_site(site_root: str | Path, rules: list[dict[str, Any]]) -> Path:
    path = _alert_rule_file(site_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, rules)
    return path


def _camera_policy_signature(policy: CameraInferencePolicy | dict[str, Any]) -> tuple[Any, ...]:
    payload = asdict(policy) if isinstance(policy, CameraInferencePolicy) else dict(policy or {})
    return (
        str(payload.get("camera_id", "")),
        _normalize_path_text(payload.get("model_path", "")),
        round(_to_float(payload.get("confidence", 0.25)), 4),
        str(payload.get("roi", "")),
        str(payload.get("alert_rule", "")),
        _to_bool(payload.get("enabled", True), True),
    )


def _count_camera_policy_differences(
    source_policies: list[CameraInferencePolicy],
    target_policies: list[CameraInferencePolicy],
) -> int:
    source_map = {item.camera_id: _camera_policy_signature(item) for item in source_policies}
    target_map = {item.camera_id: _camera_policy_signature(item) for item in target_policies}
    diff_count = 0
    for key in sorted(set(source_map) | set(target_map)):
        if source_map.get(key) != target_map.get(key):
            diff_count += 1
    return diff_count


def _count_alert_rule_differences(
    source_rules: list[dict[str, Any]],
    target_rules: list[dict[str, Any]],
) -> int:
    source_signatures = {json.dumps(item, ensure_ascii=False, sort_keys=True) for item in source_rules}
    target_signatures = {json.dumps(item, ensure_ascii=False, sort_keys=True) for item in target_rules}
    return len(source_signatures.symmetric_difference(target_signatures))

__all__ += [
    "_facade",
    "_resolve_local_site_identity",
    "_resolve_site_group_name",
    "_site_config_path",
    "_read_site_config",
    "_write_site_config",
    "_get_nested_value",
    "_set_nested_value",
    "_read_site_default_models",
    "_write_site_default_models",
    "_alert_rule_file",
    "_read_alert_rules_for_site",
    "_write_alert_rules_for_site",
    "_camera_policy_signature",
    "_count_camera_policy_differences",
    "_count_alert_rule_differences",
]
