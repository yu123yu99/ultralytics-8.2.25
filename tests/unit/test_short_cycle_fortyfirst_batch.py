from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from yolov8.utils import ops_governance_storage as storage
from yolov8.utils.ops_feature_hub import (
    generate_stability_period_report,
    list_camera_health_snapshots,
    list_stability_period_reports,
)


def _write_index(path: Path, key: str, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({key: rows}, ensure_ascii=False), encoding="utf-8")


def test_camera_health_snapshots_coerce_bad_limit(tmp_path):
    rows = [
        {
            "checked_at": "2026-06-01 10:00:00",
            "records": [
                {
                    "camera_id": "cam-a",
                    "camera_label": "A",
                    "checked_at": "2026-06-01 10:00:00",
                    "score": 90.0,
                    "status": "健康",
                }
            ],
        },
        {
            "checked_at": "2026-06-01 09:00:00",
            "records": [
                {
                    "camera_id": "cam-b",
                    "camera_label": "B",
                    "checked_at": "2026-06-01 09:00:00",
                    "score": 88.0,
                    "status": "健康",
                }
            ],
        },
    ]
    _write_index(tmp_path / "runs" / "ops_center" / "camera_health_records.json", "records", rows)

    assert len(list_camera_health_snapshots(project_root=tmp_path, limit="bad")) == 2
    assert len(list_camera_health_snapshots(project_root=tmp_path, limit=0)) == 2
    assert len(list_camera_health_snapshots(project_root=tmp_path, limit="1")) == 1


def test_stability_period_report_coerces_bad_sample_numeric_fields(tmp_path):
    _write_index(
        tmp_path / "runs" / "ops_center" / "stability_samples.json",
        "samples",
        [
            {
                "sampled_at": "2026-06-01 09:00:00",
                "uptime_s": 10,
                "memory_mb": "bad",
                "cpu_percent": 10,
                "gpu_summary": "CPU",
                "fps": "12.8",
                "thread_count": 3,
                "error_count": "bad",
                "warnings": "single warning",
            },
            {
                "sampled_at": "bad-time",
                "memory_mb": 999,
                "fps": 999,
                "error_count": 999,
            },
        ],
    )

    report = generate_stability_period_report(
        project_root=tmp_path,
        period="monthly",
        now=datetime(2026, 6, 1, 12, 0, 0),
    )

    assert report.period == "daily"
    assert report.sample_count == 1
    assert report.avg_memory_mb == 0.0
    assert report.avg_fps == 12.8
    assert report.max_error_count == 0
    assert Path(report.report_path).is_file()
    assert list_stability_period_reports(project_root=tmp_path)


def test_ops_storage_slow_query_and_repair_lists_coerce_bad_inputs(tmp_path):
    record = storage._record_ops_ledger_slow_query_impl(
        project_root=tmp_path,
        query=None,
        filters=["bad"],
        duration_ms="bad",
        threshold_ms=float("inf"),
        result_count="-7",
    )

    assert record.query == ""
    assert record.filters == {}
    assert record.duration_ms == 0.0
    assert record.threshold_ms == 0.0
    assert record.result_count == 0

    _write_index(
        tmp_path / "runs" / "ops_center" / "ops_governance_center.json",
        "ledger_index_repairs",
        [
            {"repair_id": "repair-1", "created_at": "2026-06-01 10:00:00"},
            {"repair_id": "repair-2", "created_at": "2026-06-01 09:00:00"},
        ],
    )

    assert len(storage._list_ops_ledger_index_repairs_impl(project_root=tmp_path, limit="bad")) == 2
    assert len(storage._list_ops_ledger_index_repairs_impl(project_root=tmp_path, limit="1")) == 1
