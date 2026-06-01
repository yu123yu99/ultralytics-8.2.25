from __future__ import annotations

import json
from pathlib import Path

from yolov8.utils import ops_governance_storage as storage
from yolov8.utils.ops_feature_hub import (
    evaluate_camera_health_and_degrade,
    list_camera_health_snapshots,
    list_stability_inspections,
    run_stability_inspection,
    save_camera_inference_policy,
)


class ExplodingFloat:
    def __float__(self) -> float:
        raise OverflowError("not finite")


def _write_index(path: Path, key: str, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({key: rows}, ensure_ascii=False), encoding="utf-8")


def test_camera_health_evaluation_coerces_bad_stats_inputs(tmp_path):
    save_camera_inference_policy(
        "cam-a",
        "A",
        source="rtsp://camera-a",
        confidence=0.25,
        project_root=tmp_path,
    )

    records = evaluate_camera_health_and_degrade(
        project_root=tmp_path,
        stats_by_camera={
            "cam-a": {
                "fps": "-10",
                "last_seen": 0,
                "drop_count": "-5",
                "error_count": "-8",
                "online": True,
            },
            "cam-b": ["bad"],
        },
        stale_after_s="bad",
        persist=True,
    )

    cam_a = next(record for record in records if record.camera_id == "cam-a")
    cam_b = next(record for record in records if record.camera_id == "cam-b")

    assert cam_a.fps == 0.0
    assert cam_a.drop_count == 0
    assert cam_a.error_count == 0
    assert cam_b.online is False
    assert list_camera_health_snapshots(project_root=tmp_path, limit="bad")


def test_stability_inspection_coerces_public_inputs_and_sorts_bad_history(tmp_path):
    _write_index(
        tmp_path / "runs" / "ops_center" / "stability_inspection.json",
        "records",
        [
            {"checked_at": 123, "uptime_s": 1.0, "memory_mb": 2.0, "gpu_summary": "CPU"},
            {"checked_at": "2026-06-01 09:00:00", "uptime_s": 1.0, "memory_mb": 2.0, "gpu_summary": "CPU"},
        ],
    )

    record = run_stability_inspection(project_root=tmp_path, app_started_at=ExplodingFloat(), fps=ExplodingFloat())
    inspections = list_stability_inspections(project_root=tmp_path)

    assert record.fps == 0.0
    assert record.uptime_s >= 0.0
    assert Path(record.report_path).is_file()
    assert len(inspections) == 3


def test_storage_restore_and_repair_lists_sort_mixed_history_fields(tmp_path):
    _write_index(
        tmp_path / "runs" / "ops_center" / "ops_center_storage_restore_history.json",
        "records",
        [
            {"restore_id": "restore-int", "restored_at": 123, "tiering_id": "tier-a", "restore_dir": "a"},
            {
                "restore_id": "restore-text",
                "restored_at": "2026-06-01 10:00:00",
                "tiering_id": "tier-b",
                "restore_dir": "b",
            },
        ],
    )
    _write_index(
        tmp_path / "runs" / "ops_center" / "ops_governance_center.json",
        "ledger_index_repairs",
        [
            {"repair_id": "repair-int", "created_at": 456},
            {"repair_id": "repair-text", "created_at": "2026-06-01 11:00:00"},
        ],
    )

    restores = storage._list_ops_center_storage_restore_records_impl(project_root=tmp_path, limit="bad")
    repairs = storage._list_ops_ledger_index_repairs_impl(project_root=tmp_path, limit="bad")

    assert {record.restore_id for record in restores} == {"restore-int", "restore-text"}
    assert {record.repair_id for record in repairs} == {"repair-int", "repair-text"}
    assert len(storage._list_ops_center_storage_restore_records_impl(project_root=tmp_path, limit="1")) == 1
    assert len(storage._list_ops_ledger_index_repairs_impl(project_root=tmp_path, limit="1")) == 1
