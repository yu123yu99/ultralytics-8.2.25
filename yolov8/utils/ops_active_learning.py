"""Active-learning pool helpers for hard-example review and validation feedback."""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

from yolov8.utils.ops_feature_hub_compat import (
    ACTIVE_LEARNING_STATUSES,
    ACTIVE_LEARNING_STATUS_ACCEPTED,
    ACTIVE_LEARNING_STATUS_PENDING,
    ACTIVE_LEARNING_STATUS_REJECTED,
    ACTIVE_LEARNING_STATUS_TRAINING,
    ActiveLearningSample,
    _ACTIVE_INDEX_FILE,
    _ACTIVE_LOG_FILE,
    _IMG_EXTS,
    _get_project_root,
    _now_text,
    _read_json,
    _sha1_text,
    _write_json,
)

__all__ = [
    "normalize_active_learning_status",
    "summarize_active_learning_status",
    "record_active_learning_sample",
    "record_active_learning_batch",
    "list_active_learning_samples",
    "update_active_learning_sample_status",
    "export_active_learning_manifest",
]

logger = logging.getLogger(__name__)

def _active_dir(project_root: str | Path | None = None) -> Path:
    return _get_project_root(project_root) / "runs" / "active_learning"

def _find_label_for_image(image_path: Path) -> Path | None:
    candidates = [
        image_path.with_suffix(".txt"),
        image_path.parent / f"{image_path.stem}.txt",
        image_path.parent.parent / "labels" / f"{image_path.stem}.txt",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None

def normalize_active_learning_status(status: str | None) -> str:
    text = str(status or "").strip()
    if not text:
        return ACTIVE_LEARNING_STATUS_PENDING
    aliases = {
        "pending": ACTIVE_LEARNING_STATUS_PENDING,
        "approved": ACTIVE_LEARNING_STATUS_ACCEPTED,
        "accepted": ACTIVE_LEARNING_STATUS_ACCEPTED,
        "rejected": ACTIVE_LEARNING_STATUS_REJECTED,
        "ignored": ACTIVE_LEARNING_STATUS_REJECTED,
        "training": ACTIVE_LEARNING_STATUS_TRAINING,
        "queued": ACTIVE_LEARNING_STATUS_TRAINING,
    }
    mapped = aliases.get(text.lower())
    if mapped:
        return mapped
    return text if text in ACTIVE_LEARNING_STATUSES else ACTIVE_LEARNING_STATUS_PENDING

def summarize_active_learning_status(
    samples: list[ActiveLearningSample] | None = None,
    *,
    project_root: str | Path | None = None,
) -> dict[str, int]:
    records = samples if samples is not None else list_active_learning_samples(project_root=project_root)
    summary = {status: 0 for status in ACTIVE_LEARNING_STATUSES}
    for sample in records:
        summary[normalize_active_learning_status(sample.status)] = (
            summary.get(normalize_active_learning_status(sample.status), 0) + 1
        )
    summary["总计"] = len(records)
    return summary

def record_active_learning_sample(
    image_path: str | Path,
    *,
    reason: str,
    source: str,
    model_path: str = "",
    dataset_path: str = "",
    confidence: float | None = None,
    metadata: dict[str, Any] | None = None,
    project_root: str | Path | None = None,
) -> ActiveLearningSample:
    """把低置信度、误检、漏检、漂移或人工标记样本登记到待复核样本池。"""
    root = _get_project_root(project_root)
    source_image = Path(image_path)
    if not source_image.is_file():
        raise FileNotFoundError(f"样本图片不存在: {source_image}")

    queue_dir = _active_dir(root)
    image_dir = queue_dir / "images"
    label_dir = queue_dir / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    key_source = f"{source_image.resolve()}|{reason}|{source}|{model_path}|{dataset_path}"
    sample_id = _sha1_text(key_source)[:16]
    stored_image = image_dir / f"{sample_id}_{source_image.name}"
    if not stored_image.exists():
        shutil.copy2(source_image, stored_image)

    label_path = _find_label_for_image(source_image)
    stored_label = ""
    if label_path:
        stored_label_path = label_dir / f"{sample_id}_{label_path.name}"
        if not stored_label_path.exists():
            shutil.copy2(label_path, stored_label_path)
        stored_label = str(stored_label_path)

    index_path = queue_dir / _ACTIVE_INDEX_FILE
    payload = _read_json(index_path, {"samples": {}})
    samples = payload.setdefault("samples", {})
    if sample_id in samples:
        item = samples[sample_id]
        item.setdefault("updated_at", item.get("created_at", ""))
        item.setdefault("status_history", [])
        item["status"] = normalize_active_learning_status(item.get("status"))
        return ActiveLearningSample(**item)

    sample = ActiveLearningSample(
        sample_id=sample_id,
        image_path=str(source_image),
        stored_image=str(stored_image),
        label_path=str(label_path or ""),
        stored_label=stored_label,
        reason=reason,
        source=source,
        model_path=model_path,
        dataset_path=dataset_path,
        confidence=confidence,
        created_at=_now_text(),
        updated_at="",
        metadata=metadata or {},
    )
    sample.updated_at = sample.created_at
    sample.status = normalize_active_learning_status(sample.status)
    sample.status_history = [
        {
            "at": sample.created_at,
            "status": sample.status,
            "reason": "创建样本",
        }
    ]
    samples[sample_id] = asdict(sample)
    payload["updated_at"] = sample.created_at
    _write_json(index_path, payload)
    with (queue_dir / _ACTIVE_LOG_FILE).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(sample), ensure_ascii=False) + "\n")
    return sample

def record_active_learning_batch(
    directory: str | Path,
    *,
    reason: str,
    source: str,
    model_path: str = "",
    dataset_path: str = "",
    max_samples: int = 500,
    project_root: str | Path | None = None,
) -> list[ActiveLearningSample]:
    """批量把目录中的样本登记到主动学习待复核样本池。"""
    root_dir = Path(directory)
    if not root_dir.is_dir():
        return []
    images = [
        item for item in sorted(root_dir.rglob("*"))
        if item.is_file() and item.suffix.lower() in _IMG_EXTS
    ][:max_samples]
    samples: list[ActiveLearningSample] = []
    for image in images:
        try:
            samples.append(
                record_active_learning_sample(
                    image,
                    reason=reason,
                    source=source,
                    model_path=model_path,
                    dataset_path=dataset_path,
                    project_root=project_root,
                )
            )
        except Exception as exc:
            logger.warning("Failed to register active-learning sample %s: %s", image, exc)
            continue
    return samples

def list_active_learning_samples(
    *,
    project_root: str | Path | None = None,
    status: str | None = None,
) -> list[ActiveLearningSample]:
    """读取主动学习待复核样本池。"""
    payload = _read_json(_active_dir(project_root) / _ACTIVE_INDEX_FILE, {"samples": {}})
    samples: list[ActiveLearningSample] = []
    for item in (payload.get("samples", {}) or {}).values():
        if not isinstance(item, dict):
            continue
        try:
            item.setdefault("updated_at", item.get("created_at", ""))
            item.setdefault("status_history", [])
            item["status"] = normalize_active_learning_status(item.get("status"))
            sample = ActiveLearningSample(**item)
        except TypeError:
            continue
        if status and sample.status != normalize_active_learning_status(status):
            continue
        samples.append(sample)
    return sorted(samples, key=lambda item: item.created_at, reverse=True)

def update_active_learning_sample_status(
    sample_id: str,
    status: str,
    *,
    note: str = "",
    metadata: dict[str, Any] | None = None,
    project_root: str | Path | None = None,
) -> ActiveLearningSample:
    """更新主动学习样本池状态，并追加状态历史。"""
    root = _get_project_root(project_root)
    index_path = _active_dir(root) / _ACTIVE_INDEX_FILE
    payload = _read_json(index_path, {"samples": {}})
    samples = payload.setdefault("samples", {})
    item = samples.get(sample_id)
    if not isinstance(item, dict):
        raise KeyError(f"未找到主动学习样本：{sample_id}")

    now_text = _now_text()
    normalized_status = normalize_active_learning_status(status)
    item.setdefault("updated_at", item.get("created_at", ""))
    item.setdefault("status_history", [])
    item["status"] = normalized_status
    item["updated_at"] = now_text
    if metadata:
        merged_metadata = dict(item.get("metadata", {}) or {})
        merged_metadata.update(metadata)
        item["metadata"] = merged_metadata
    item["status_history"].insert(
        0,
        {
            "at": now_text,
            "status": normalized_status,
            "note": note,
        },
    )
    item["status_history"] = item["status_history"][:20]
    payload["updated_at"] = now_text
    _write_json(index_path, payload)
    return ActiveLearningSample(**item)

def export_active_learning_manifest(
    *,
    project_root: str | Path | None = None,
    output_path: str | Path | None = None,
    status: str | None = None,
) -> Path:
    """导出主动学习样本清单，供人工标注和增量训练交接使用。"""
    root = _get_project_root(project_root)
    samples = list_active_learning_samples(project_root=root, status=status)
    summary = summarize_active_learning_status(samples)
    path = Path(output_path) if output_path else _active_dir(root) / "待复核样本清单.md"
    lines = [
        "# 主动学习待复核样本清单",
        "",
        f"- 导出时间：{_now_text()}",
        f"- 样本数量：{len(samples)}",
        "",
    ]
    lines.extend(
        [
            f"- 待复核：{summary.get(ACTIVE_LEARNING_STATUS_PENDING, 0)}",
            f"- 已采纳：{summary.get(ACTIVE_LEARNING_STATUS_ACCEPTED, 0)}",
            f"- 已忽略：{summary.get(ACTIVE_LEARNING_STATUS_REJECTED, 0)}",
            f"- 已送训练：{summary.get(ACTIVE_LEARNING_STATUS_TRAINING, 0)}",
            "",
        ]
    )
    for idx, sample in enumerate(samples, start=1):
        lines.append(
            f"{idx}. {Path(sample.stored_image).name} | 来源：{sample.source} | 原因：{sample.reason} | 状态：{sample.status}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
