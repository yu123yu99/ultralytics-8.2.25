from datetime import datetime, timedelta
from pathlib import Path

from yolov8.utils.ops_feature_hub import (
    backup_ops_ledger_module,
    build_model_release_effect_review_v2,
    create_alert_ticket,
    detect_ops_quick_fix_issues,
    estimate_ops_config_change_impact,
    list_model_release_effect_review_v2_reports,
    list_ops_config_impact_reports,
    list_ops_ledger_module_backups,
    list_ops_quick_fix_runs,
    publish_model_gray_release,
    record_dataset_quality_result,
    record_dataset_version_snapshot,
    record_stability_sample,
    restore_ops_ledger_module_backup,
    run_ops_quick_fix_center,
    save_camera_inference_policy,
    search_ops_center_ledger,
    sync_ops_center_sqlite_ledger,
)


def test_ops_center_sqlite_ledger_search_backup_and_restore(tmp_path):
    create_alert_ticket(
        {
            "id": "alert_001",
            "rule_name": "安全帽检测",
            "camera_id": "cam_001",
            "matched_classes": "安全帽",
            "matched_count": 2,
        },
        project_root=tmp_path,
        note="测试告警工单",
    )

    snapshot = sync_ops_center_sqlite_ledger(project_root=tmp_path)
    assert snapshot.record_count >= 1
    assert Path(snapshot.db_path).is_file()

    results = search_ops_center_ledger("安全帽", project_root=tmp_path)
    assert results
    assert any(item.module == "告警工单" for item in results)

    backup = backup_ops_ledger_module("告警工单", project_root=tmp_path)
    assert backup.record_count >= 1
    assert Path(backup.backup_zip_path).is_file()

    restored = restore_ops_ledger_module_backup(backup.backup_zip_path, project_root=tmp_path)
    assert restored.mode == "恢复"
    assert list_ops_ledger_module_backups(project_root=tmp_path)


def test_config_impact_and_quick_fix_center(tmp_path):
    missing_model = tmp_path / "missing.pt"
    save_camera_inference_policy(
        "cam_impact",
        "影响预估摄像头",
        model_path=missing_model,
        alert_rule="",
        enabled=True,
        project_root=tmp_path,
    )

    impact = estimate_ops_config_change_impact(
        project_root=tmp_path,
        change_type="camera_policy",
        camera_id="cam_impact",
        target="cam_impact",
    )
    assert impact.affected_cameras >= 1
    assert impact.risk_level in {"低", "提醒", "中", "高"}
    assert Path(impact.markdown_path).is_file()
    assert list_ops_config_impact_reports(project_root=tmp_path)

    issues = detect_ops_quick_fix_issues(project_root=tmp_path)
    assert any(item.category == "模型路径" for item in issues)

    run = run_ops_quick_fix_center(project_root=tmp_path, auto_fix=True)
    assert run.issue_count >= 1
    assert Path(run.markdown_path).is_file()
    assert list_ops_quick_fix_runs(project_root=tmp_path)


def test_model_release_effect_review_v2_links_runtime_dataset_and_alerts(tmp_path):
    model_path = tmp_path / "yolov8" / "weights" / "release.pt"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"fake model")

    record_stability_sample(project_root=tmp_path, fps=18.0, sampled_at=datetime.now() - timedelta(minutes=20))
    release = publish_model_gray_release(
        model_path,
        dataset_path=tmp_path / "dataset",
        project_root=tmp_path,
        note="测试发布",
    )
    record_stability_sample(project_root=tmp_path, fps=16.0, sampled_at=datetime.now() + timedelta(minutes=2))

    quality = record_dataset_quality_result(
        tmp_path / "dataset" / "images",
        tmp_path / "dataset" / "labels",
        {
            "score": 86,
            "sample_count": 12,
            "label_count": 10,
            "class_distribution": {"person": 8, "helmet": 2},
            "long_tail_classes": ["helmet"],
        },
        project_root=tmp_path,
    )
    record_dataset_version_snapshot(quality, project_root=tmp_path)
    create_alert_ticket(
        {
            "id": "alert_release_001",
            "rule_name": "上线后告警",
            "camera_id": "cam_release",
            "matched_classes": "helmet",
            "matched_count": 2,
        },
        project_root=tmp_path,
        note="上线后告警样本",
    )

    report = build_model_release_effect_review_v2(project_root=tmp_path, release_id=release.release_id)
    assert report.release_id == release.release_id
    assert report.before_after_rows
    assert report.dataset_rows
    assert Path(report.markdown_path).is_file()
    markdown = Path(report.markdown_path).read_text(encoding="utf-8")
    assert "??" not in markdown
    assert report.verdict in {"建议保留", "建议回滚"}
    assert list_model_release_effect_review_v2_reports(project_root=tmp_path)
