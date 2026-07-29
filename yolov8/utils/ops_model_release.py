"""Model release history and dataset version snapshot helpers."""

from __future__ import annotations

from yolov8.utils.ops_feature_hub_compat import (
    Any,
    DatasetQualityRecord,
    DatasetVersionDiff,
    DatasetVersionSnapshot,
    ModelReleaseRecord,
    Path,
    _DATASET_SNAPSHOT_FILE,
    _MODEL_RELEASE_FILE,
    _get_project_root,
    _normalize_path_text,
    _now_text,
    _ops_center_dir,
    _read_list_payload,
    _safe_config_get,
    _safe_config_set_prediction_model,
    _sha1_text,
    _write_list_payload,
    asdict,
    datetime,
    resolve_project_path,
    to_unified_relative_path,
)
from yolov8.utils.ops_operator import resolve_ops_operator

__all__ = [
    "list_model_release_records",
    "summarize_model_release_status",
    "publish_model_gray_release",
    "record_dataset_version_snapshot",
    "list_dataset_version_snapshots",
    "build_dataset_version_diff",
    "build_dataset_version_diff_text",
]

_COMPAT_NAMES = (
    "Any",
    "DatasetQualityRecord",
    "DatasetVersionDiff",
    "DatasetVersionSnapshot",
    "ModelReleaseRecord",
    "Path",
    "_DATASET_SNAPSHOT_FILE",
    "_MODEL_RELEASE_FILE",
    "_get_project_root",
    "_normalize_path_text",
    "_now_text",
    "_ops_center_dir",
    "_read_list_payload",
    "_safe_config_get",
    "_safe_config_set_prediction_model",
    "_sha1_text",
    "_write_list_payload",
    "asdict",
    "datetime",
    "resolve_project_path",
    "to_unified_relative_path",
)

def _release_history_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _MODEL_RELEASE_FILE


def list_model_release_records(
    *,
    project_root: str | Path | None = None,
) -> list[ModelReleaseRecord]:
    rows = _read_list_payload(_release_history_path(project_root), "releases")
    records: list[ModelReleaseRecord] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            records.append(ModelReleaseRecord(**row))
        except TypeError:
            continue
    return sorted(records, key=lambda item: item.released_at, reverse=True)


def summarize_model_release_status(
    *,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    records = list_model_release_records(project_root=project_root)
    latest = records[0] if records else None
    rollback_ready = any(
        bool(record.previous_model_path) and not bool(record.rolled_back)
        for record in records
    )
    return {
        "count": len(records),
        "latest_model": latest.model_path if latest else "",
        "latest_stage": latest.stage if latest else "",
        "latest_time": latest.released_at if latest else "",
        "rollback_ready": rollback_ready,
    }


def publish_model_gray_release(
    model_path: str | Path,
    *,
    config=None,
    dataset_path: str | Path | None = None,
    operator: str | None = None,
    note: str = "",
    stage: str = "灰度发布",
    approved_by: str = "",
    release_signature: str = "",
    project_root: str | Path | None = None,
) -> ModelReleaseRecord:
    root = _get_project_root(project_root)
    resolved_model = resolve_project_path(model_path, root)
    if not resolved_model.is_file():
        raise FileNotFoundError(f"模型文件不存在: {resolved_model}")
    relative_model_path = to_unified_relative_path(resolved_model, root)
    previous_model_path = str(_safe_config_get(config, "prediction.model_path", "") or "")
    if config is not None:
        _safe_config_set_prediction_model(config, relative_model_path)

    now_text = _now_text()
    resolved_operator = resolve_ops_operator(operator)
    approver = str(approved_by or resolved_operator).strip()
    signature = str(release_signature or "").strip()
    if not signature:
        signature = _sha1_text("|".join([relative_model_path, previous_model_path, now_text, approver]))[:16]
    release = ModelReleaseRecord(
        release_id=f"release_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{_sha1_text(relative_model_path)[:6]}",
        released_at=now_text,
        model_path=relative_model_path,
        previous_model_path=previous_model_path,
        dataset_path=_normalize_path_text(dataset_path),
        operator=resolved_operator,
        note=note,
        stage=stage,
        approval_status="已审批",
        approved_by=approver,
        approved_at=now_text,
        release_signature=signature,
    )
    path = _release_history_path(root)
    rows = _read_list_payload(path, "releases")
    rows.insert(0, asdict(release))
    _write_list_payload(path, "releases", rows[:200])
    return release


def _snapshot_path(project_root: str | Path | None = None) -> Path:
    return _ops_center_dir(project_root) / _DATASET_SNAPSHOT_FILE


def record_dataset_version_snapshot(
    record: DatasetQualityRecord,
    *,
    project_root: str | Path | None = None,
) -> DatasetVersionSnapshot:
    snapshot = DatasetVersionSnapshot(
        snapshot_id=f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{record.dataset_key[:6]}",
        dataset_key=record.dataset_key,
        dataset_name=Path(record.image_dir).parent.name or Path(record.image_dir).name or record.dataset_key,
        image_dir=record.image_dir,
        label_dir=record.label_dir,
        created_at=_now_text(),
        score=record.score,
        sample_count=record.sample_count,
        label_count=record.label_count,
        class_distribution=dict(record.class_distribution),
        bad_images=record.bad_images,
        empty_labels=record.empty_labels,
        out_of_bounds_labels=record.out_of_bounds_labels,
        long_tail_classes=list(record.long_tail_classes),
        recommendations=list(record.recommendations),
        source_quality_checked_at=record.checked_at,
    )
    path = _snapshot_path(project_root)
    rows = _read_list_payload(path, "snapshots")
    rows.insert(0, asdict(snapshot))
    _write_list_payload(path, "snapshots", rows[:500])
    return snapshot


def list_dataset_version_snapshots(
    *,
    project_root: str | Path | None = None,
    dataset_key: str | None = None,
    image_dir: str | Path | None = None,
) -> list[DatasetVersionSnapshot]:
    rows = _read_list_payload(_snapshot_path(project_root), "snapshots")
    records: list[DatasetVersionSnapshot] = []
    image_text = _normalize_path_text(image_dir)
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            record = DatasetVersionSnapshot(**row)
        except TypeError:
            continue
        if dataset_key and record.dataset_key != dataset_key:
            continue
        if image_text and _normalize_path_text(record.image_dir) != image_text:
            continue
        records.append(record)
    return sorted(records, key=lambda item: item.created_at, reverse=True)


def build_dataset_version_diff(
    current: DatasetVersionSnapshot,
    previous: DatasetVersionSnapshot | None = None,
) -> DatasetVersionDiff:
    if previous is None:
        return DatasetVersionDiff(
            dataset_name=current.dataset_name,
            current_snapshot_id=current.snapshot_id,
            current_created_at=current.created_at,
        )
    class_delta = {
        key: current.class_distribution.get(key, 0) - previous.class_distribution.get(key, 0)
        for key in sorted(set(current.class_distribution) | set(previous.class_distribution))
        if current.class_distribution.get(key, 0) != previous.class_distribution.get(key, 0)
    }
    return DatasetVersionDiff(
        dataset_name=current.dataset_name,
        current_snapshot_id=current.snapshot_id,
        previous_snapshot_id=previous.snapshot_id,
        current_created_at=current.created_at,
        previous_created_at=previous.created_at,
        score_delta=round(current.score - previous.score, 2),
        sample_delta=current.sample_count - previous.sample_count,
        label_delta=current.label_count - previous.label_count,
        bad_images_delta=current.bad_images - previous.bad_images,
        empty_labels_delta=current.empty_labels - previous.empty_labels,
        out_of_bounds_delta=current.out_of_bounds_labels - previous.out_of_bounds_labels,
        class_distribution_delta=class_delta,
        added_long_tail=sorted(set(current.long_tail_classes) - set(previous.long_tail_classes)),
        resolved_long_tail=sorted(set(previous.long_tail_classes) - set(current.long_tail_classes)),
    )


def build_dataset_version_diff_text(diff: DatasetVersionDiff) -> str:
    lines = [
        "数据集版本快照对比",
        "",
        f"数据集: {diff.dataset_name}",
        f"当前版本: {diff.current_created_at or '-'}",
        f"对比版本: {diff.previous_created_at or '无历史版本'}",
    ]
    if not diff.previous_snapshot_id:
        lines.extend(
            [
                "",
                "这是该数据集的第一版快照，后续继续执行质量检查后即可看到样本量、坏图和长尾类别的变化趋势。",
            ]
        )
        return "\n".join(lines)

    lines.extend(
        [
            "",
            f"评分变化: {diff.score_delta:+.2f}",
            f"样本变化: {diff.sample_delta:+d}",
            f"标签变化: {diff.label_delta:+d}",
            f"坏图变化: {diff.bad_images_delta:+d}",
            f"空标签变化: {diff.empty_labels_delta:+d}",
            f"越界标签变化: {diff.out_of_bounds_delta:+d}",
        ]
    )
    if diff.class_distribution_delta:
        lines.append("")
        lines.append("类别分布变化:")
        for name, delta in list(diff.class_distribution_delta.items())[:12]:
            lines.append(f"- {name}: {delta:+d}")
    if diff.added_long_tail or diff.resolved_long_tail:
        lines.append("")
        lines.append(f"新增长尾类别: {'、'.join(diff.added_long_tail) if diff.added_long_tail else '无'}")
        lines.append(f"缓解长尾类别: {'、'.join(diff.resolved_long_tail) if diff.resolved_long_tail else '无'}")
    return "\n".join(lines)


def _select_dataset_snapshot_for_release(
    snapshots: list[DatasetVersionSnapshot],
    release: ModelReleaseRecord | None,
) -> DatasetVersionSnapshot | None:
    if not snapshots:
        return None
    if release is None or not release.dataset_path:
        return snapshots[0]
    dataset_text = _normalize_path_text(release.dataset_path)
    for snapshot in snapshots:
        fields = (
            snapshot.dataset_key,
            snapshot.dataset_name,
            snapshot.image_dir,
            snapshot.label_dir,
        )
        normalized_fields = [_normalize_path_text(item) for item in fields]
        if any(dataset_text == item or dataset_text in item or item in dataset_text for item in normalized_fields if item):
            return snapshot
    return snapshots[0]

