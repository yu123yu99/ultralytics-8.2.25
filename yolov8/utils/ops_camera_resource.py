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
from yolov8.utils.ops_feature_hub_compat_common import _normalize_path_text, _now_text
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
    path = _camera_policy_path(project_root)
    rows = _read_list_payload(path, "policies")
    model_text = _normalize_path_text(model_path)
    now_text = _now_text()
    updated = None
    for row in rows:
        if isinstance(row, dict) and str(row.get("camera_id", "")) == str(camera_id):
            row.update(
                {
                    "camera_label": camera_label,
                    "source": source,
                    "model_path": model_text,
                    "confidence": max(0.01, min(float(confidence), 1.0)),
                    "roi": roi.strip(),
                    "alert_rule": alert_rule.strip(),
                    "enabled": bool(enabled),
                    "updated_at": now_text,
                }
            )
            updated = row
            break
    if updated is None:
        updated = asdict(
            CameraInferencePolicy(
                camera_id=str(camera_id),
                camera_label=camera_label,
                source=source,
                model_path=model_text,
                confidence=max(0.01, min(float(confidence), 1.0)),
                roi=roi.strip(),
                alert_rule=alert_rule.strip(),
                enabled=bool(enabled),
                updated_at=now_text,
            )
        )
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
        try:
            records.append(CameraInferencePolicy(**row))
        except TypeError:
            continue
    return sorted(records, key=lambda item: item.camera_id.lower())


def save_camera_inference_policy_batch(
    camera_items: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    enabled: bool,
    project_root: str | Path | None = None,
) -> list[CameraInferencePolicy]:
    updated: list[CameraInferencePolicy] = []
    existing = {item.camera_id: item for item in list_camera_inference_policies(project_root=project_root)}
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
                str(item.get("camera_label", "") or getattr(policy, "camera_label", "") or camera_id),
                source=str(item.get("source", "") or getattr(policy, "source", "")),
                model_path=str(item.get("model_path", "") or getattr(policy, "model_path", "")),
                confidence=float(
                    item.get("confidence", getattr(policy, "confidence", 0.25))
                    or getattr(policy, "confidence", 0.25)
                    or 0.25
                ),
                roi=str(item.get("roi", "") or getattr(policy, "roi", "")),
                alert_rule=str(item.get("alert_rule", "") or getattr(policy, "alert_rule", "")),
                enabled=enabled,
                project_root=project_root,
            )
        )
    return updated


def get_camera_inference_policy(
    camera_id: str,
    *,
    project_root: str | Path | None = None,
) -> CameraInferencePolicy | None:
    for record in list_camera_inference_policies(project_root=project_root):
        if record.camera_id == camera_id:
            return record
    return None
