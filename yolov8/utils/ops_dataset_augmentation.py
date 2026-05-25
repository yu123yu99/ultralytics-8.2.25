"""Dataset augmentation preset helpers extracted from the ops compatibility hub."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class DatasetAugmentationPresetRecord:
    preset_id: str
    name: str
    task_type: str = "detect"
    updated_at: str = ""
    strategies: dict[str, bool] = field(default_factory=dict)
    num_per_image: int = 1
    copy_original: bool = True
    note: str = ""
    summary: str = ""


@dataclass(slots=True)
class DatasetAugmentationPresetComparison:
    preset_id: str
    preset_name: str
    task_type: str = "detect"
    enabled_only_in_preset: list[str] = field(default_factory=list)
    enabled_only_in_current: list[str] = field(default_factory=list)
    changed_values: list[str] = field(default_factory=list)
    summary: str = ""


def _compat():
    from yolov8.utils import ops_feature_hub_compat

    return ops_feature_hub_compat


def save_dataset_augmentation_preset(
    name: str,
    *,
    preset_id: str = "",
    project_root: str | Path | None = None,
    task_type: str = "detect",
    strategies: dict[str, Any] | None = None,
    num_per_image: int = 3,
    copy_original: bool = True,
    note: str = "",
) -> DatasetAugmentationPresetRecord:
    hub = _compat()
    root = hub._get_project_root(project_root)
    current = hub._now_text()
    rows = hub._read_list_payload(hub._ops_governance_path(root), "dataset_augmentation_presets")
    normalized_id = hub._slug(preset_id or name or "augmentation_preset", "augmentation_preset")
    enabled_count = sum(1 for value in dict(strategies or {}).values() if bool(value))
    per_image = max(int(num_per_image or 1), 1)
    payload = {
        "preset_id": normalized_id,
        "name": str(name or normalized_id).strip(),
        "task_type": str(task_type or "detect").strip() or "detect",
        "updated_at": current,
        "strategies": {str(key): bool(value) for key, value in dict(strategies or {}).items()},
        "num_per_image": per_image,
        "copy_original": bool(copy_original),
        "note": str(note or ""),
        "summary": f"{task_type or 'detect'} | 已启用 {enabled_count} 项增强，每图 {per_image} 次",
    }
    rows = [row for row in rows if not (isinstance(row, dict) and str(row.get("preset_id", "")) == normalized_id)]
    rows.insert(0, payload)
    hub._write_list_payload(hub._ops_governance_path(root), "dataset_augmentation_presets", rows[:120])
    return DatasetAugmentationPresetRecord(**payload)


def list_dataset_augmentation_presets(
    *,
    project_root: str | Path | None = None,
    task_type: str = "",
    limit: int | None = None,
) -> list[DatasetAugmentationPresetRecord]:
    hub = _compat()
    records = hub._list_records_from_index(
        hub._ops_governance_path(project_root),
        "dataset_augmentation_presets",
        DatasetAugmentationPresetRecord,
    )
    task_text = str(task_type or "").strip()
    if task_text:
        records = [item for item in records if item.task_type == task_text]
    records = sorted(records, key=lambda item: item.updated_at, reverse=True)
    return records[:limit] if limit else records


def compare_dataset_augmentation_preset(
    preset_id: str,
    *,
    project_root: str | Path | None = None,
    current_strategies: dict[str, Any] | None = None,
    current_num_per_image: int = 3,
    current_copy_original: bool = True,
) -> DatasetAugmentationPresetComparison:
    wanted = str(preset_id or "").strip()
    preset = next((item for item in list_dataset_augmentation_presets(project_root=project_root) if item.preset_id == wanted), None)
    if preset is None:
        raise KeyError(f"未找到数据增强预设：{preset_id}")
    preset_enabled = {key for key, value in dict(preset.strategies or {}).items() if bool(value)}
    current_enabled = {key for key, value in dict(current_strategies or {}).items() if bool(value)}
    changed_values: list[str] = []
    current_count = int(current_num_per_image or 0)
    if int(preset.num_per_image or 0) != current_count:
        changed_values.append(f"每图次数：{preset.num_per_image} -> {current_count}")
    if bool(preset.copy_original) != bool(current_copy_original):
        changed_values.append(
            f"保留原图：{'是' if preset.copy_original else '否'} -> {'是' if current_copy_original else '否'}"
        )
    summary = "当前配置与预设一致" if not (preset_enabled ^ current_enabled or changed_values) else "当前配置与预设存在差异"
    return DatasetAugmentationPresetComparison(
        preset_id=preset.preset_id,
        preset_name=preset.name,
        task_type=preset.task_type,
        enabled_only_in_preset=sorted(preset_enabled - current_enabled),
        enabled_only_in_current=sorted(current_enabled - preset_enabled),
        changed_values=changed_values,
        summary=summary,
    )


__all__ = [
    "DatasetAugmentationPresetRecord",
    "DatasetAugmentationPresetComparison",
    "save_dataset_augmentation_preset",
    "list_dataset_augmentation_presets",
    "compare_dataset_augmentation_preset",
]
