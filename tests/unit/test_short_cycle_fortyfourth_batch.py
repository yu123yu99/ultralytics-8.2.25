from __future__ import annotations

import json
from pathlib import Path

from yolov8.utils import ops_governance_storage as storage
from yolov8.utils.ops_feature_hub import (
    build_camera_health_history_preview,
    evaluate_camera_health_and_degrade,
    list_camera_health_period_reports,
    save_camera_inference_policy,
)


def _write_index(path: Path, key: str, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({key: rows}, ensure_ascii=False), encoding="utf-8")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_camera_health_evaluation_handles_more_bool_shapes(tmp_path):
    for camera_id in ("cam-default-text", "cam-empty", "cam-none", "cam-zero", "cam-numeric"):
        save_camera_inference_policy(
            camera_id,
            camera_id,
            source=f"rtsp://{camera_id}",
            confidence=0.25,
            project_root=tmp_path,
        )

    records = evaluate_camera_health_and_degrade(
        project_root=tmp_path,
        stats_by_camera={
            "cam-default-text": {"fps": 12, "online": "unknown"},
            "cam-empty": {"fps": 12, "online": ""},
            "cam-none": {"fps": 12, "online": None},
            "cam-zero": {"fps": 12, "online": "0.0"},
            "cam-numeric": {"fps": 12, "online": "2"},
        },
        persist=False,
    )
    by_id = {record.camera_id: record for record in records}

    assert by_id["cam-default-text"].online is True
    assert by_id["cam-empty"].online is True
    assert by_id["cam-none"].online is True
    assert by_id["cam-zero"].online is False
    assert by_id["cam-numeric"].online is True


def test_camera_health_period_reports_preview_coerces_bad_history_fields(tmp_path):
    _write_index(
        tmp_path / "runs" / "ops_center" / "camera_health_period_reports.json",
        "reports",
        [
            {
                "report_id": "report-int",
                "period": None,
                "generated_at": 123,
                "start_at": "2026-06-01 00:00:00",
                "end_at": "2026-06-02 00:00:00",
                "markdown_path": "",
                "json_path": "",
                "snapshot_count": "bad",
                "camera_count": "-5",
                "average_fps": "bad",
            },
            {
                "report_id": "report-text",
                "period": "daily",
                "generated_at": "2026-06-01 12:00:00",
                "start_at": "2026-06-01 00:00:00",
                "end_at": "2026-06-02 00:00:00",
                "markdown_path": "",
                "json_path": "",
                "snapshot_count": 2,
                "camera_count": 1,
                "average_fps": 9.5,
            },
        ],
    )

    reports = list_camera_health_period_reports(project_root=tmp_path)
    preview = build_camera_health_history_preview(project_root=tmp_path, snapshot_limit="bad")

    assert reports[0].report_id == "report-text"
    assert "平均 FPS 0.0" in preview
    assert "快照 0" in preview


def test_storage_policy_bool_shapes_and_restore_manifest_bad_layers(tmp_path):
    policy = storage._set_ops_center_storage_policy_impl(
        project_root=tmp_path,
        compress="0.0",
        cleanup_enabled="unknown",
        note="",
    )

    assert policy.compress is False
    assert policy.cleanup_enabled is True

    archive_dir = tmp_path / "runs" / "ops_center" / "archive" / "tier-restore"
    archive_dir.mkdir(parents=True)
    (archive_dir / "payload.txt").write_text("payload", encoding="utf-8")
    _write_index(
        tmp_path / "runs" / "ops_center" / "ops_center_storage_tiering.json",
        "records",
        [
            {
                "tiering_id": "tier-restore",
                "created_at": "2026-06-01 12:00:00",
                "archive_dir": str(archive_dir),
                "archive_zip_path": "",
            }
        ],
    )
    active_manifest = tmp_path / "runs" / "ops_center" / "ops_center_storage_active_manifest.json"
    active_manifest.write_text(json.dumps({"active_layers": "bad"}, ensure_ascii=False), encoding="utf-8")

    restored = storage._restore_ops_center_archive_bundle_impl("tier-restore", project_root=tmp_path)
    manifest = _read_json(active_manifest)

    assert restored.restored_file_total == 1
    assert manifest["active_layers"][0]["tiering_id"] == "tier-restore"
    assert manifest["active_layers"][0]["layer_type"] == "restored_layer"
    assert len(manifest["active_layers"]) == 1
