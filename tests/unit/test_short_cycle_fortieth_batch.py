from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from yolov8.utils import ops_governance_storage as storage
from yolov8.utils.ops_dataset_governance import (
    create_dataset_governance_tasks,
    list_dataset_governance_tasks,
    update_dataset_governance_task,
)
from yolov8.utils.ops_feature_hub import (
    build_camera_health_history_preview,
    generate_camera_health_period_report,
    list_camera_health_period_reports,
)


def _write_index(path: Path, key: str, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({key: rows}, ensure_ascii=False), encoding="utf-8")


def test_dataset_governance_filters_and_status_trim_whitespace(tmp_path):
    record = SimpleNamespace(
        dataset_key="  plant-line  ",
        image_dir="images",
        bad_images=0,
        empty_labels=0,
        out_of_bounds_labels=0,
        long_tail_classes=[],
    )

    tasks = create_dataset_governance_tasks(record, project_root=tmp_path)
    filtered = list_dataset_governance_tasks(project_root=tmp_path, dataset_key=" plant-line ")
    updated = update_dataset_governance_task(tasks[0].task_id, project_root=tmp_path, status=" 已完成 ")

    assert len(tasks) == 1
    assert len(filtered) == 1
    assert filtered[0].dataset_key == "plant-line"
    assert updated.status == "已完成"


def test_camera_health_reports_coerce_bad_numeric_snapshot_fields(tmp_path):
    checked_at = "2026-06-01 09:00:00"
    _write_index(
        tmp_path / "runs" / "ops_center" / "camera_health_records.json",
        "records",
        [
            {
                "checked_at": checked_at,
                "records": [
                    {
                        "camera_id": "cam-a",
                        "camera_label": "A",
                        "checked_at": checked_at,
                        "score": 92.0,
                        "status": "在线",
                        "fps": "bad",
                        "online": True,
                        "policy_enabled": True,
                        "drop_count": "bad",
                        "error_count": 0,
                        "degrade_action": None,
                        "issues": [],
                        "suggestions": [],
                    },
                    {
                        "camera_id": "cam-b",
                        "camera_label": "B",
                        "checked_at": checked_at,
                        "score": 55.0,
                        "status": "离线",
                        "fps": "12.5",
                        "online": False,
                        "policy_enabled": True,
                        "drop_count": "4.8",
                        "error_count": 1,
                        "degrade_action": "降低帧率",
                        "issues": [],
                        "suggestions": [],
                    },
                ],
            }
        ],
    )

    report = generate_camera_health_period_report(
        project_root=tmp_path,
        period="daily",
        now=datetime(2026, 6, 1, 12, 0, 0),
    )
    preview = build_camera_health_history_preview(project_root=tmp_path, snapshot_limit="bad")

    assert report.snapshot_count == 1
    assert report.camera_count == 2
    assert report.total_drop_count == 4
    assert report.offline_event_count == 1
    assert report.degrade_action_count == 1
    assert "掉帧 4" in preview
    assert list_camera_health_period_reports(project_root=tmp_path)


def test_storage_lists_and_restore_validate_bad_inputs(tmp_path):
    _write_index(
        tmp_path / "runs" / "ops_center" / "ops_center_storage_tiering.json",
        "records",
        [
            {
                "tiering_id": "tier-1",
                "created_at": "2026-06-01 09:00:00",
                "archive_dir": str(tmp_path / "missing-archive"),
            }
        ],
    )
    _write_index(
        tmp_path / "runs" / "ops_center" / "ops_center_storage_restore_history.json",
        "records",
        [
            {
                "restore_id": "restore-1",
                "restored_at": "2026-06-01 10:00:00",
                "tiering_id": "tier-1",
                "restore_dir": str(tmp_path / "restored"),
            }
        ],
    )

    assert len(storage._list_ops_center_storage_tiering_records_impl(project_root=tmp_path, limit="bad")) == 1
    assert len(storage._list_ops_center_storage_tiering_records_impl(project_root=tmp_path, limit="1")) == 1
    assert len(storage._list_ops_center_storage_restore_records_impl(project_root=tmp_path, limit="bad")) == 1
    with pytest.raises(ValueError, match="tiering_id"):
        storage._restore_ops_center_archive_bundle_impl("  ", project_root=tmp_path)
    with pytest.raises(FileNotFoundError):
        storage._restore_ops_center_archive_bundle_impl(" tier-1 ", project_root=tmp_path)
