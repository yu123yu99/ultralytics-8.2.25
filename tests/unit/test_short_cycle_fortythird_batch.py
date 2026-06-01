from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

from yolov8.utils import ops_governance_storage as storage
from yolov8.utils.ops_feature_hub import (
    evaluate_camera_health_and_degrade,
    generate_camera_health_period_report,
    list_camera_health_snapshots,
    save_camera_inference_policy,
)


def _write_index(path: Path, key: str, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({key: rows}, ensure_ascii=False), encoding="utf-8")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_camera_health_evaluation_parses_string_online_flags(tmp_path):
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
            "cam-a": {"fps": 15, "online": "false", "last_seen": time.time()},
            "cam-b": {"fps": 12, "online": "0", "last_seen": time.time()},
        },
        persist=True,
    )

    by_id = {record.camera_id: record for record in records}

    assert by_id["cam-a"].online is False
    assert by_id["cam-a"].fps == 15
    assert by_id["cam-b"].online is False
    assert len(list_camera_health_snapshots(project_root=tmp_path, limit="1")) == 1


def test_camera_health_period_report_coerces_status_online_and_camera_id(tmp_path):
    checked_at = "2026-06-01 09:00:00"
    _write_index(
        tmp_path / "runs" / "ops_center" / "camera_health_records.json",
        "records",
        [
            {
                "checked_at": checked_at,
                "records": [
                    {
                        "camera_id": None,
                        "camera_label": "empty",
                        "checked_at": checked_at,
                        "score": 90.0,
                        "status": None,
                        "fps": 10.0,
                        "online": "false",
                    },
                    {
                        "camera_id": "cam-b",
                        "camera_label": "B",
                        "checked_at": checked_at,
                        "score": 70.0,
                        "status": "离线",
                        "fps": 11.0,
                        "online": True,
                        "drop_count": 2,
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

    assert report.camera_count == 1
    assert report.offline_event_count == 2
    assert report.total_drop_count == 2
    assert report.average_fps == 10.5


def test_storage_policy_bool_note_and_bad_manifest_layers(tmp_path):
    policy = storage._set_ops_center_storage_policy_impl(
        project_root=tmp_path,
        cleanup_enabled="false",
        compress="false",
        note=123,
    )

    assert policy.cleanup_enabled is False
    assert policy.compress is False
    assert policy.notes[0] == "123"

    ops_root = tmp_path / "runs" / "ops_center"
    cold_file = ops_root / "history" / "old.txt"
    cold_file.parent.mkdir(parents=True, exist_ok=True)
    cold_file.write_text("old", encoding="utf-8")
    old_ts = time.time() - 86400 * 3
    os.utime(cold_file, (old_ts, old_ts))

    tiering = storage._run_ops_center_storage_tiering_impl(
        project_root=tmp_path,
        retention_days=1,
        compress="false",
    )

    assert tiering.cold_file_total >= 1
    assert tiering.archive_zip_path == ""

    manifest_path = tmp_path / "runs" / "ops_center" / "ops_center_storage_active_manifest.json"
    manifest_path.write_text(json.dumps({"active_layers": "bad"}, ensure_ascii=False), encoding="utf-8")
    storage._write_ops_storage_active_manifest_impl(
        root=tmp_path,
        hot_files=[],
        latest_tiering_id="tier-direct",
        latest_archive_dir="archive/tier-direct",
        policy=policy,
    )

    manifest = _read_json(manifest_path)
    assert manifest["active_layers"] == [
        {
            "activated_at": manifest["active_layers"][0]["activated_at"],
            "archive_dir": "archive/tier-direct",
            "layer_type": "cold_archive",
            "tiering_id": "tier-direct",
        }
    ]
