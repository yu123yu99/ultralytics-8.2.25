"""Asset lifecycle compatibility forwards for ops feature hub."""
from __future__ import annotations

from pathlib import Path

from yolov8.utils.ops_feature_hub_extra_records import (
    OpsAssetLifecycleDiffRecord,
    OpsAssetLifecycleSnapshotRecord,
)
from yolov8.utils.ops_feature_hub_records import OpsAssetLifecycleRecord


def build_ops_asset_lifecycle_snapshot(
    *,
    project_root: str | Path | None = None,
) -> list[OpsAssetLifecycleRecord]:
    from yolov8.utils import ops_asset

    return ops_asset.build_ops_asset_lifecycle_snapshot(project_root=project_root)


def capture_ops_asset_lifecycle_snapshot(
    *,
    project_root: str | Path | None = None,
) -> list[OpsAssetLifecycleRecord]:
    from yolov8.utils import ops_asset

    return ops_asset.capture_ops_asset_lifecycle_snapshot(project_root=project_root)


def list_ops_asset_lifecycle_snapshots(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsAssetLifecycleSnapshotRecord]:
    from yolov8.utils import ops_asset

    return ops_asset.list_ops_asset_lifecycle_snapshots(project_root=project_root, limit=limit)


def compare_ops_asset_lifecycle_snapshots(
    *,
    project_root: str | Path | None = None,
) -> OpsAssetLifecycleDiffRecord:
    from yolov8.utils import ops_asset

    return ops_asset.compare_ops_asset_lifecycle_snapshots(project_root=project_root)


def list_ops_asset_lifecycle_diffs(
    *,
    project_root: str | Path | None = None,
    limit: int | None = None,
) -> list[OpsAssetLifecycleDiffRecord]:
    from yolov8.utils import ops_asset

    return ops_asset.list_ops_asset_lifecycle_diffs(project_root=project_root, limit=limit)


__all__ = [
    "build_ops_asset_lifecycle_snapshot",
    "capture_ops_asset_lifecycle_snapshot",
    "list_ops_asset_lifecycle_snapshots",
    "compare_ops_asset_lifecycle_snapshots",
    "list_ops_asset_lifecycle_diffs",
]
