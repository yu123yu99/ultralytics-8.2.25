"""Camera inference policy facade and resource-queue re-exports."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from yolov8.utils.ops_camera_resource_runtime import (
    build_camera_policy_summary,
    check_training_resource_guard,
    run_field_upgrade_assistant,
)
from yolov8.utils.ops_feature_hub_compat_common import (
    _normalize_path_text,
    _now_text,
    _to_bool,
    _to_float,
)
from yolov8.utils.ops_feature_hub_compat_paths import _camera_policy_path
from yolov8.utils.ops_feature_hub_compat_state import _read_list_payload, _write_list_payload
from yolov8.utils.ops_feature_hub_records import CameraInferencePolicy
from yolov8.utils.ops_resource_queue import (
    enqueue_resource_guard_task,
    list_resource_queue_items,
    retry_ready_resource_queue,
    update_resource_queue_item,
)

__all__ = [
    "save_camera_inference_policy",
    "list_camera_inference_policies",
    "save_camera_inference_policy_batch",
    "get_camera_inference_policy",
    "build_camera_policy_summary",
    "run_field_upgrade_assistant",
    "check_training_resource_guard",
    "enqueue_resource_guard_task",
    "list_resource_queue_items",
    "update_resource_queue_item",
    "retry_ready_resource_queue",
]


_DEFAULT_CONFIDENCE = CameraInferencePolicy.__dataclass_fields__["confidence"].default
_MIN_CONFIDENCE = 0.01
_MAX_CONFIDENCE = 1.0


def _safe_text(value: Any, default: str = "") -> str:
    text = str(value if value is not None else default).strip()
    return text or default


def _safe_confidence(value: Any, default: Any = _DEFAULT_CONFIDENCE) -> float:
    fallback = _to_float(default, _DEFAULT_CONFIDENCE)
    number = _to_float(value, fallback)
    return max(_MIN_CONFIDENCE, min(number, _MAX_CONFIDENCE))


def _normalize_policy_row(row: dict[str, Any]) -> dict[str, Any] | None:
    camera_id = _safe_text(row.get("camera_id"))
    if not camera_id:
        return None
    return {
        "camera_id": camera_id,
        "camera_label": _safe_text(row.get("camera_label"), camera_id),
        "source": _safe_text(row.get("source")),
        "model_path": _normalize_path_text(row.get("model_path")),
        "confidence": _safe_confidence(row.get("confidence")),
        "roi": _safe_text(row.get("roi")),
        "alert_rule": _safe_text(row.get("alert_rule")),
        "enabled": _to_bool(row.get("enabled", True), True),
        "updated_at": _safe_text(row.get("updated_at")),
    }


def save_camera_inference_policy(
    camera_id: str,
    camera_label: str,
    *,
    source: str = "",
    model_path: str | Path | None = None,
    confidence: float = 0.25,
    roi: str = "",
    alert_rule: str = "",
    enabled: bool = True,
    project_root: str | Path | None = None,
) -> CameraInferencePolicy:
    camera_id_text = _safe_text(camera_id)
    if not camera_id_text:
        raise ValueError("camera_id must be a non-empty string")
    path = _camera_policy_path(project_root)
    rows = _read_list_payload(path, "policies")
    now_text = _now_text()
    payload = {
        "camera_id": camera_id_text,
        "camera_label": _safe_text(camera_label, camera_id_text),
        "source": _safe_text(source),
        "model_path": _normalize_path_text(model_path),
        "confidence": _safe_confidence(confidence),
        "roi": _safe_text(roi),
        "alert_rule": _safe_text(alert_rule),
        "enabled": _to_bool(enabled, True),
        "updated_at": now_text,
    }
    updated = None
    for row in rows:
        if isinstance(row, dict) and _safe_text(row.get("camera_id")) == camera_id_text:
            row.update(payload)
            updated = row
            break
    if updated is None:
        updated = asdict(CameraInferencePolicy(**payload))
        rows.insert(0, updated)
    _write_list_payload(path, "policies", rows[:200])
    return CameraInferencePolicy(**updated)


def list_camera_inference_policies(
    *,
    project_root: str | Path | None = None,
) -> list[CameraInferencePolicy]:
    rows = _read_list_payload(_camera_policy_path(project_root), "policies")
    records: list[CameraInferencePolicy] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        normalized = _normalize_policy_row(row)
        if normalized is None:
            continue
        records.append(CameraInferencePolicy(**normalized))
    return sorted(records, key=lambda item: item.camera_id.lower())


def save_camera_inference_policy_batch(
    camera_items: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    enabled: bool,
    project_root: str | Path | None = None,
) -> list[CameraInferencePolicy]:
    updated: list[CameraInferencePolicy] = []
    existing = {item.camera_id: item for item in list_camera_inference_policies(project_root=project_root)}
    enabled_value = _to_bool(enabled, True)
    for item in camera_items:
        if not isinstance(item, dict):
            continue
        camera_id = str(item.get("camera_id", "") or "").strip()
        if not camera_id:
            continue
        policy = existing.get(camera_id)
        updated.append(
            save_camera_inference_policy(
                camera_id,
                _safe_text(
                    item.get("camera_label"),
                    _safe_text(getattr(policy, "camera_label", ""), camera_id),
                ),
                source=_safe_text(item.get("source"), _safe_text(getattr(policy, "source", ""))),
                model_path=_safe_text(item.get("model_path"), _safe_text(getattr(policy, "model_path", ""))),
                confidence=_safe_confidence(
                    item.get("confidence", getattr(policy, "confidence", _DEFAULT_CONFIDENCE)),
                    getattr(policy, "confidence", _DEFAULT_CONFIDENCE),
                ),
                roi=_safe_text(item.get("roi"), _safe_text(getattr(policy, "roi", ""))),
                alert_rule=_safe_text(item.get("alert_rule"), _safe_text(getattr(policy, "alert_rule", ""))),
                enabled=enabled_value,
                project_root=project_root,
            )
        )
    return updated


def get_camera_inference_policy(
    camera_id: str,
    *,
    project_root: str | Path | None = None,
) -> CameraInferencePolicy | None:
    camera_id_text = _safe_text(camera_id)
    for record in list_camera_inference_policies(project_root=project_root):
        if record.camera_id == camera_id_text:
            return record
    return None
