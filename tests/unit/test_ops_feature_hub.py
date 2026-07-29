import json
import time
from datetime import datetime
from pathlib import Path

import yolov8.utils.ops_feature_hub as ops_hub
from yolov8.utils.model_artifacts import record_model_validation_result
from yolov8.utils.ops_feature_hub import (
    ACTIVE_LEARNING_STATUS_ACCEPTED,
    ACTIVE_LEARNING_STATUS_TRAINING,
    apply_model_recommendation,
    apply_gui_localization_fix_candidates,
    archive_field_acceptance_report,
    build_camera_health_history_preview,
    build_camera_policy_summary,
    build_dataset_version_diff,
    build_dataset_version_diff_text,
    build_dataset_quality_leaderboard_text,
    build_field_acceptance_report_preview,
    build_gui_localization_fix_candidates,
    build_production_dashboard_snapshot,
    check_training_resource_guard,
    create_alert_ticket,
    create_dataset_governance_tasks,
    create_field_delivery_package,
    create_site_backup_package,
    enqueue_resource_guard_task,
    evaluate_camera_health_and_degrade,
    export_active_learning_manifest,
    export_field_acceptance_report,
    export_production_audit_report,
    export_production_review_report,
    execute_scheduled_validation_job,
    generate_camera_health_period_report,
    generate_stability_period_report,
    generate_validation_report_bundle,
    get_camera_inference_policy,
    list_active_learning_samples,
    list_alert_tickets,
    list_camera_health_period_reports,
    list_camera_health_snapshots,
    list_dataset_governance_tasks,
    list_dataset_quality_rankings,
    list_dataset_version_snapshots,
    list_field_acceptance_reports,
    list_gui_localization_fix_candidates,
    list_model_release_records,
    list_resource_queue_items,
    list_site_restore_events,
    list_site_backup_records,
    list_stability_inspections,
    list_stability_period_reports,
    list_stability_samples,
    list_training_schedule_records,
    preview_site_backup_restore,
    recommend_model_for_dataset,
    record_active_learning_sample,
    record_dataset_quality_result,
    record_dataset_version_snapshot,
    record_stability_sample,
    ResourceGuardResult,
    retry_ready_resource_queue,
    restore_site_backup_package,
    rollback_latest_gray_release,
    run_alert_rule_replay_simulation,
    run_gui_localization_audit,
    run_operation_gate_check,
    run_due_training_schedules,
    run_field_upgrade_assistant,
    run_stability_inspection,
    save_camera_inference_policy,
    save_training_schedule,
    summarize_active_learning_status,
    summarize_dataset_governance_tasks,
    summarize_model_release_status,
    publish_model_gray_release,
    update_active_learning_sample_status,
    update_alert_ticket,
    update_dataset_governance_task,
    update_field_acceptance_report,
    verify_site_backup_package,
)


class _DummyConfig:
    def __init__(self):
        self.data = {}
        self.saved = False

    def get(self, key, default=None):
        current = self.data
        for part in key.split("."):
            if not isinstance(current, dict) or part not in current:
                return default
            current = current[part]
        return current

    def set(self, key, value):
        current = self.data
        parts = key.split(".")
        for part in parts[:-1]:
            current = current.setdefault(part, {})
        current[parts[-1]] = value

    def set_model_path(self, model_path):
        self.set("prediction.model_path", model_path)

    def get_model_path(self, default=""):
        return self.get("prediction.model_path", default)

    def save(self):
        self.saved = True


class _StubAuditLogger:
    def query_alerts(self, start, end):
        return [
            {
                "id": 1,
                "rule_name": "人员闯入",
                "triggered_at": start + 10,
                "matched_count": 2,
                "matched_classes": '["person"]',
                "clip_path": "clips/a.mp4",
            }
        ]

    def query_detections(self, start, end):
        return [
            {
                "id": 2,
                "ts": start + 20,
                "frame_id": 8,
                "total_objects": 3,
                "class_summary": '{"person": 3}',
                "inference_ms": 15.5,
            }
        ]

    def query_protocol_ops(self, start, end, protocol=None):
        return [
            {
                "id": 3,
                "ts": start + 30,
                "protocol": protocol or "modbus",
                "operation": "write",
                "target": "127.0.0.1:502",
                "payload": "FC06",
                "success": 1,
            }
        ]


def _prepare_model(root: Path, name: str, payload: bytes = b"model") -> Path:
    weights_dir = root / "yolov8" / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    model_path = weights_dir / name
    model_path.write_bytes(payload)
    return model_path


def test_model_recommendation_can_apply_default(tmp_path):
    _prepare_model(tmp_path, "base.pt", b"base")
    _prepare_model(tmp_path, "factory_best.pt", b"best")
    record_model_validation_result(
        "yolov8/weights/base.pt",
        "data/other.yaml",
        {"mAP50": 0.70, "Precision": 0.70, "Recall": 0.68},
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 1, 9, 0, 0),
    )
    record_model_validation_result(
        "yolov8/weights/factory_best.pt",
        "data/factory.yaml",
        {"mAP50": 0.91, "mAP50-95": 0.66, "Precision": 0.88, "Recall": 0.86},
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 20, 9, 0, 0),
    )

    config = _DummyConfig()
    recommendation = recommend_model_for_dataset(
        "data/factory.yaml",
        "detect",
        config=config,
        project_root=tmp_path,
        now=datetime(2026, 4, 20, 12, 0, 0),
    )

    assert recommendation.record is not None
    assert recommendation.record.name == "factory_best.pt"
    assert "直接验证记录" in "，".join(recommendation.reasons)

    applied = apply_model_recommendation(config, recommendation)
    assert applied == "yolov8/weights/factory_best.pt"
    assert config.get("prediction.model_path") == "yolov8/weights/factory_best.pt"
    assert config.saved is True


def test_validation_report_bundle_exports_all_formats(tmp_path):
    _prepare_model(tmp_path, "factory_best.pt")
    record_model_validation_result(
        "yolov8/weights/factory_best.pt",
        "data/factory.yaml",
        {"mAP50": 0.91, "Precision": 0.88, "Recall": 0.86},
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 20, 9, 0, 0),
    )

    bundle = generate_validation_report_bundle(
        "yolov8/weights/factory_best.pt",
        "data/factory.yaml",
        {
            "mAP50": 0.92,
            "mAP50-95": 0.67,
            "Precision": 0.89,
            "Recall": 0.87,
            "class_metrics": {"person": {"mAP50": 0.95}, "helmet": {"mAP50": 0.72}},
        },
        output_dir=tmp_path / "reports",
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 20, 10, 0, 0),
    )

    assert (
        Path(bundle.markdown_path)
        .read_text(encoding="utf-8")
        .startswith("# 模型验证报告")
    )
    assert Path(bundle.html_path).is_file()
    assert Path(bundle.pdf_path).read_bytes().startswith(b"%PDF")
    assert Path(bundle.json_path).is_file()


def test_dataset_quality_leaderboard_records_and_sorts(tmp_path):
    img_a = tmp_path / "dataset_a" / "images"
    lbl_a = tmp_path / "dataset_a" / "labels"
    img_b = tmp_path / "dataset_b" / "images"
    lbl_b = tmp_path / "dataset_b" / "labels"
    for directory in (img_a, lbl_a, img_b, lbl_b):
        directory.mkdir(parents=True)

    record_dataset_quality_result(
        img_a,
        lbl_a,
        {
            "overall_score": 76,
            "total_images": 10,
            "errors": ["坏图"],
            "warnings": [],
            "recommendations": ["修复坏图"],
        },
        project_root=tmp_path,
    )
    record_dataset_quality_result(
        img_b,
        lbl_b,
        {
            "overall_score": 93,
            "total_images": 8,
            "class_distribution": {"0": 8, "1": 1},
        },
        project_root=tmp_path,
    )

    rankings = list_dataset_quality_rankings(project_root=tmp_path)
    assert rankings[0].score == 93
    assert rankings[0].long_tail_classes == ["1"]
    assert "数据集质量排行榜" in build_dataset_quality_leaderboard_text(rankings)


def test_production_review_and_delivery_package_and_active_pool(tmp_path):
    report = export_production_review_report(
        1000,
        2000,
        protocol="modbus",
        audit_logger=_StubAuditLogger(),
        output_dir=tmp_path / "review",
        project_root=tmp_path,
    )
    assert report.event_count == 3
    assert "生产运行记录与告警复盘" in Path(report.markdown_path).read_text(
        encoding="utf-8"
    )

    model_path = _prepare_model(tmp_path, "site_best.pt")
    (tmp_path / "config.yaml").write_text(
        "prediction:\n  model_path: yolov8/weights/site_best.pt\n", encoding="utf-8"
    )
    package = create_field_delivery_package(
        model_path, project_root=tmp_path, include_health=False
    )
    assert Path(package.manifest_path).is_file()
    assert Path(package.zip_path).is_file()
    assert (Path(package.package_dir) / "脚本" / "启动GUI.bat").is_file()

    image = tmp_path / "sample.jpg"
    label = tmp_path / "sample.txt"
    image.write_bytes(b"fake-image")
    label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    sample = record_active_learning_sample(
        image,
        reason="低置信度",
        source="单元测试",
        project_root=tmp_path,
    )
    assert Path(sample.stored_image).is_file()
    assert (
        list_active_learning_samples(project_root=tmp_path)[0].sample_id
        == sample.sample_id
    )
    assert export_active_learning_manifest(project_root=tmp_path).is_file()


def test_active_learning_pool_status_can_transition_and_filter(tmp_path):
    image = tmp_path / "pending.jpg"
    label = tmp_path / "pending.txt"
    image.write_bytes(b"fake-image")
    label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    sample = record_active_learning_sample(
        image,
        reason="低置信度",
        source="状态流转测试",
        project_root=tmp_path,
    )
    accepted = update_active_learning_sample_status(
        sample.sample_id,
        ACTIVE_LEARNING_STATUS_ACCEPTED,
        note="人工复核通过",
        project_root=tmp_path,
    )
    training = update_active_learning_sample_status(
        sample.sample_id,
        ACTIVE_LEARNING_STATUS_TRAINING,
        note="已送训练",
        project_root=tmp_path,
    )

    assert accepted.status == ACTIVE_LEARNING_STATUS_ACCEPTED
    assert training.status == ACTIVE_LEARNING_STATUS_TRAINING
    assert training.status_history[0]["status"] == ACTIVE_LEARNING_STATUS_TRAINING
    assert training.status_history[1]["status"] == ACTIVE_LEARNING_STATUS_ACCEPTED

    filtered = list_active_learning_samples(
        project_root=tmp_path,
        status=ACTIVE_LEARNING_STATUS_TRAINING,
    )
    assert [item.sample_id for item in filtered] == [sample.sample_id]

    summary = summarize_active_learning_status(
        list_active_learning_samples(project_root=tmp_path)
    )
    assert summary[ACTIVE_LEARNING_STATUS_TRAINING] == 1

    manifest = export_active_learning_manifest(
        project_root=tmp_path,
        status=ACTIVE_LEARNING_STATUS_TRAINING,
    )
    manifest_text = Path(manifest).read_text(encoding="utf-8")
    assert "已送训练：1" in manifest_text
    assert "状态：已送训练" in manifest_text


def test_model_gray_release_and_rollback_can_switch_default(tmp_path):
    _prepare_model(tmp_path, "base.pt", b"base")
    _prepare_model(tmp_path, "site_best.pt", b"best")

    config = _DummyConfig()
    config.set_model_path("yolov8/weights/base.pt")

    release = publish_model_gray_release(
        "yolov8/weights/site_best.pt",
        config=config,
        dataset_path="data/site.yaml",
        approved_by="运维主管",
        note="夜班产线灰度",
        project_root=tmp_path,
    )

    assert release.model_path == "yolov8/weights/site_best.pt"
    assert release.approved_by == "运维主管"
    assert release.release_signature
    assert config.get("prediction.model_path") == "yolov8/weights/site_best.pt"
    assert (
        summarize_model_release_status(project_root=tmp_path)["rollback_ready"] is True
    )
    assert (
        list_model_release_records(project_root=tmp_path)[0].model_path
        == "yolov8/weights/site_best.pt"
    )

    rolled_back = rollback_latest_gray_release(
        config=config, reason="验证回退", project_root=tmp_path
    )
    assert rolled_back.rolled_back is True
    assert rolled_back.rollback_reason == "验证回退"
    assert config.get("prediction.model_path") == "yolov8/weights/base.pt"


def test_dataset_version_snapshot_and_diff_can_be_recorded(tmp_path):
    img_dir = tmp_path / "dataset_a" / "images"
    lbl_dir = tmp_path / "dataset_a" / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    previous_record = record_dataset_quality_result(
        img_dir,
        lbl_dir,
        {
            "overall_score": 80,
            "total_images": 80,
            "bad_images": ["a.jpg"],
            "empty_labels": [1],
            "class_distribution": {"person": 80, "helmet": 2},
        },
        project_root=tmp_path,
    )
    current_record = record_dataset_quality_result(
        img_dir,
        lbl_dir,
        {
            "overall_score": 91,
            "total_images": 120,
            "bad_images": [],
            "empty_labels": [],
            "class_distribution": {"person": 100, "helmet": 20},
        },
        project_root=tmp_path,
    )

    previous = record_dataset_version_snapshot(previous_record, project_root=tmp_path)
    current = record_dataset_version_snapshot(current_record, project_root=tmp_path)

    snapshots = list_dataset_version_snapshots(
        dataset_key=current.dataset_key, project_root=tmp_path
    )
    assert len(snapshots) >= 2

    diff = build_dataset_version_diff(current, previous)
    diff_text = build_dataset_version_diff_text(diff)
    assert diff.sample_delta == current.sample_count - previous.sample_count
    assert "数据集版本快照对比" in diff_text
    assert "评分变化" in diff_text


def test_training_schedule_center_can_save_and_trigger_due_tasks(tmp_path):
    record = save_training_schedule(
        "train",
        "data/factory.yaml",
        model_path="yolov8/weights/factory.pt",
        hour=2,
        project_root=tmp_path,
        now=datetime(2026, 4, 21, 1, 0, 0),
    )
    schedules = list_training_schedule_records(project_root=tmp_path)
    assert schedules and schedules[0].schedule_id == record.schedule_id

    train_runs = []
    triggered = run_due_training_schedules(
        project_root=tmp_path,
        now=datetime(2026, 4, 22, 2, 0, 0),
        execute_train=lambda item: (
            train_runs.append(item.schedule_id) or "已提交训练任务 #9"
        ),
    )
    assert train_runs == [record.schedule_id]
    assert triggered[0].last_status == "已提交训练任务 #9"


def test_scheduled_validation_job_can_write_history_and_report(tmp_path):
    _prepare_model(tmp_path, "factory_best.pt", b"best")

    result = execute_scheduled_validation_job(
        "yolov8/weights/factory_best.pt",
        "data/factory.yaml",
        project_root=tmp_path,
        validate_runner=lambda model_path, dataset_path, imgsz: {
            "mAP50": 0.91,
            "mAP50-95": 0.67,
            "Precision": 0.88,
            "Recall": 0.86,
        },
    )

    assert result["model_path"] == "yolov8/weights/factory_best.pt"
    assert Path(result["bundle"].markdown_path).is_file()


def test_alert_ticket_camera_policy_and_upgrade_assistant_smoke(tmp_path):
    model_path = _prepare_model(tmp_path, "site_best.pt")
    package = create_field_delivery_package(
        model_path, project_root=tmp_path, include_health=False
    )

    ticket = create_alert_ticket(
        {
            "id": 1,
            "rule_name": "人员闯入",
            "matched_count": 2,
            "matched_classes": "person",
            "camera": "cam_a",
            "clip_path": "clips/a.mp4",
        },
        project_root=tmp_path,
    )
    updated_ticket = update_alert_ticket(
        ticket.ticket_id,
        status="已处理",
        note="已完成处置",
        project_root=tmp_path,
    )
    assert updated_ticket.status == "已处理"
    assert list_alert_tickets(project_root=tmp_path)[0].ticket_id == ticket.ticket_id

    policy = save_camera_inference_policy(
        "cam_a",
        "Gate A",
        source="rtsp://a",
        model_path="yolov8/weights/site_best.pt",
        confidence=0.35,
        roi="0,0,1280,720",
        alert_rule="未佩戴安全帽",
        project_root=tmp_path,
    )
    loaded = get_camera_inference_policy("cam_a", project_root=tmp_path)
    assert loaded is not None and loaded.model_path == policy.model_path
    assert "Gate A" in build_camera_policy_summary(policy)

    upgrade = run_field_upgrade_assistant(
        package_dir=package.package_dir,
        project_root=tmp_path,
        current_model_path="yolov8/weights/base.pt",
    )
    assert Path(upgrade.report_path).is_file()
    assert upgrade.package_model.endswith("site_best.pt")


def test_stability_backup_governance_guard_and_dashboard_smoke(tmp_path):
    (tmp_path / "config.yaml").write_text(
        "prediction:\n  model_path: yolov8/weights/site_best.pt\n",
        encoding="utf-8",
    )
    _prepare_model(tmp_path, "site_best.pt")

    stability = run_stability_inspection(
        project_root=tmp_path,
        app_started_at=time.time() - 3600,
        fps=12.5,
    )
    assert Path(stability.report_path).is_file()
    assert (
        list_stability_inspections(project_root=tmp_path)[0].report_path
        == stability.report_path
    )
    sample = record_stability_sample(
        project_root=tmp_path, app_started_at=time.time() - 1800, fps=13.5
    )
    assert sample.fps == 13.5
    assert (
        list_stability_samples(project_root=tmp_path)[0].sampled_at == sample.sampled_at
    )
    daily_report = generate_stability_period_report(
        project_root=tmp_path, period="daily"
    )
    weekly_report = generate_stability_period_report(
        project_root=tmp_path, period="weekly"
    )
    assert Path(daily_report.report_path).is_file()
    assert Path(weekly_report.report_path).is_file()
    assert list_stability_period_reports(project_root=tmp_path)[0].period in {
        "daily",
        "weekly",
    }

    img_dir = tmp_path / "dataset_c" / "images"
    lbl_dir = tmp_path / "dataset_c" / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    quality = record_dataset_quality_result(
        img_dir,
        lbl_dir,
        {
            "overall_score": 70,
            "total_images": 10,
            "bad_images": ["bad.jpg"],
            "empty_labels": [1],
            "out_of_bounds_labels": [2],
            "class_distribution": {"person": 10, "helmet": 1},
        },
        project_root=tmp_path,
    )
    governance_tasks = create_dataset_governance_tasks(quality, project_root=tmp_path)
    assert governance_tasks
    assert list_dataset_governance_tasks(
        project_root=tmp_path, dataset_key=quality.dataset_key
    )
    updated_governance = update_dataset_governance_task(
        governance_tasks[0].task_id,
        project_root=tmp_path,
        status="已完成",
    )
    assert updated_governance.status == "已完成"
    governance_summary = summarize_dataset_governance_tasks(
        project_root=tmp_path, dataset_key=quality.dataset_key
    )
    assert governance_summary["已完成"] == 1

    backup = create_site_backup_package(
        project_root=tmp_path, include_weights=False, note="单元测试备份"
    )
    assert Path(backup.zip_path).is_file()
    assert (
        list_site_backup_records(project_root=tmp_path)[0].backup_id == backup.backup_id
    )
    verification = verify_site_backup_package(backup.backup_dir, project_root=tmp_path)
    assert verification["ok"]
    preview = preview_site_backup_restore(backup.backup_dir, project_root=tmp_path)
    assert "config" in preview.available_modules
    restored = restore_site_backup_package(
        backup.backup_dir,
        project_root=tmp_path,
        restore_weights=False,
        restore_modules=["config"],
    )
    assert "config.yaml" in restored["restored"]
    assert restored["modules"] == ["config"]
    assert list_site_restore_events(project_root=tmp_path)

    guard = check_training_resource_guard(
        project_root=tmp_path, min_disk_gb=0, min_gpu_free_mb=0
    )
    assert guard.disk_free_gb >= 0
    assert isinstance(guard.suggestions, list)
    queued = enqueue_resource_guard_task(
        "scheduled_validate",
        {
            "model_path": "yolov8/weights/site_best.pt",
            "dataset_path": "data/factory.yaml",
        },
        project_root=tmp_path,
        issue="CUDA 显存不足",
    )
    assert queued.status == "等待资源"
    assert list_resource_queue_items(project_root=tmp_path, status="等待资源")
    retried = retry_ready_resource_queue(
        {"scheduled_validate": lambda item: f"已重试 {item.payload['dataset_path']}"},
        project_root=tmp_path,
        guard=ResourceGuardResult(checked_at="2026-04-21 12:00:00", allowed=True),
    )
    assert retried[0].status == "已完成"

    save_camera_inference_policy("cam_b", "Gate B", project_root=tmp_path)
    save_training_schedule(
        "validate",
        "data/factory.yaml",
        model_path="yolov8/weights/site_best.pt",
        hour=6,
        project_root=tmp_path,
    )
    publish_model_gray_release(
        "yolov8/weights/site_best.pt",
        config=_DummyConfig(),
        approved_by="测试审批",
        project_root=tmp_path,
    )
    record_model_validation_result(
        "yolov8/weights/site_best.pt",
        "data/factory.yaml",
        {"mAP50": 0.88, "Precision": 0.86, "Recall": 0.84},
        project_root=tmp_path,
    )
    generate_validation_report_bundle(
        "yolov8/weights/site_best.pt",
        "data/factory.yaml",
        {"mAP50": 0.88, "Precision": 0.86, "Recall": 0.84},
        project_root=tmp_path,
    )

    snapshot = build_production_dashboard_snapshot(project_root=tmp_path)
    assert snapshot.camera_total == 1
    assert snapshot.model_release_count == 1
    assert snapshot.latest_validation_model == "site_best.pt"
    assert snapshot.best_dataset_score == 70
    assert snapshot.latest_backup_dir == backup.backup_dir
    assert snapshot.validation_trend
    assert snapshot.stability_trend
    assert snapshot.release_timeline
    assert snapshot.resource_queue_waiting == 0
    audit = export_production_audit_report(project_root=tmp_path)
    assert Path(audit.markdown_path).is_file()
    assert audit.event_count >= 2


def test_gui_i18n_alert_replay_camera_health_and_acceptance_reports(tmp_path):
    gui_dir = tmp_path / "yolov8" / "gui" / "widgets"
    gui_dir.mkdir(parents=True)
    (gui_dir / "sample_page.py").write_text(
        'from PySide6.QtWidgets import QLabel\nQLabel("Start Export")\nQLabel("CUDA 状态")\n',
        encoding="utf-8",
    )
    (tmp_path / "yolov8" / "config").mkdir(parents=True)
    (tmp_path / "yolov8" / "config" / "alert_rules.json").write_text(
        json.dumps(
            [
                {
                    "id": "rule_helmet",
                    "name": "未戴安全帽报警",
                    "enabled": True,
                    "condition": {
                        "class_name": "no_helmet",
                        "min_count": 1,
                        "min_conf": 0.4,
                    },
                    "actions": ["log"],
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (tmp_path / "config.yaml").write_text(
        "prediction:\n  model_path: yolov8/weights/site_best.pt\n", encoding="utf-8"
    )
    _prepare_model(tmp_path, "site_best.pt")

    i18n_report = run_gui_localization_audit(project_root=tmp_path)
    assert Path(i18n_report.markdown_path).is_file()
    assert i18n_report.issue_count == 1
    assert "Start" in i18n_report.issues[0].english_terms

    replay = run_alert_rule_replay_simulation(
        project_root=tmp_path,
        frames=[
            {
                "timestamp": "2026-04-21 09:00:00",
                "camera_id": "cam_a",
                "rule_id": "rule_helmet",
                "detections": [{"class_name": "no_helmet", "conf": 0.8}],
                "expected_rules": ["rule_helmet"],
            },
            {
                "timestamp": "2026-04-21 09:10:00",
                "camera_id": "cam_a",
                "ticket_id": "ticket_1",
                "rule_id": "rule_helmet",
                "detections": [{"class_name": "no_helmet", "conf": 0.9}],
                "expected_alert": False,
            },
        ],
        start_at="2026-04-21 08:00:00",
        end_at="2026-04-21 09:30:00",
        camera_id="cam_a",
        rule_id="rule_helmet",
    )
    assert Path(replay.markdown_path).is_file()
    assert replay.hit_count == 2
    assert replay.possible_false_positive_count == 1
    assert "摄像头 cam_a" in Path(replay.markdown_path).read_text(encoding="utf-8")
    assert "摄像头 cam_a" in replay.filter_summary
    assert replay.selected_filters["camera_id"] == "cam_a"

    save_camera_inference_policy(
        "cam_a", "A门", source="rtsp://camera-a", confidence=0.25, project_root=tmp_path
    )
    health_records = evaluate_camera_health_and_degrade(
        project_root=tmp_path,
        stats_by_camera={"cam_a": {"fps": 2.0, "drop_count": 3}},
        apply_degrade=True,
    )
    assert health_records[0].score < 70
    assert "已" in health_records[0].degrade_action
    save_camera_inference_policy(
        "cam_b", "B门", source="rtsp://camera-b", confidence=0.25, project_root=tmp_path
    )
    stale_records = evaluate_camera_health_and_degrade(
        project_root=tmp_path,
        stats_by_camera={"cam_b": {"fps": 15.0, "last_seen": time.time() - 120}},
        apply_degrade=False,
        persist=False,
        stale_after_s=10.0,
    )
    stale = next(item for item in stale_records if item.camera_id == "cam_b")
    assert stale.online is False
    assert stale.score < 70
    assert stale.status == "信号中断"

    acceptance = export_field_acceptance_report(project_root=tmp_path)
    assert Path(acceptance.markdown_path).is_file()
    assert Path(acceptance.pdf_path).is_file()
    text = Path(acceptance.markdown_path).read_text(encoding="utf-8")
    assert "现场运行一页交付验收报告" in text
    assert acceptance.alert_rule_count == 1


def test_gui_fix_candidate_loading_normalizes_and_filters_confidence(tmp_path):
    index_path = ops_hub._gui_localization_fix_index_path(tmp_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    base = {
        "file_path": "yolov8/gui/widgets/sample_page.py",
        "line_no": 12,
        "source_text": "Start Export",
        "suggested_text": "开始导出",
        "english_terms": ["Start", "Export"],
        "applied": False,
        "selected": False,
    }
    rows = [
        base | {"candidate_id": "valid", "confidence": "0.75"},
        base | {"candidate_id": "invalid_text", "confidence": "invalid"},
        base | {"candidate_id": "invalid_bool", "confidence": True},
        base | {"candidate_id": "invalid_range", "confidence": 1.5},
        base | {"candidate_id": "invalid_non_finite", "confidence": float("inf")},
    ]
    index_path.write_text(
        json.dumps({"candidates": rows}, ensure_ascii=False),
        encoding="utf-8",
    )

    candidates = list_gui_localization_fix_candidates(project_root=tmp_path)

    assert [item.candidate_id for item in candidates] == ["valid"]
    assert candidates[0].confidence == 0.75
    assert isinstance(candidates[0].confidence, float)


def test_camera_history_acceptance_center_gui_fix_and_gate_checks(
    tmp_path, monkeypatch
):
    gui_dir = tmp_path / "yolov8" / "gui" / "widgets"
    gui_dir.mkdir(parents=True)
    sample_path = gui_dir / "sample_page.py"
    sample_path.write_text(
        'from PySide6.QtWidgets import QLabel\nQLabel("Start Export")\n',
        encoding="utf-8",
    )
    (tmp_path / "yolov8" / "config").mkdir(parents=True)
    (tmp_path / "yolov8" / "config" / "alert_rules.json").write_text(
        "[]", encoding="utf-8"
    )
    (tmp_path / "config.yaml").write_text(
        "prediction:\n  model_path: yolov8/weights/site_best.pt\n", encoding="utf-8"
    )
    _prepare_model(tmp_path, "site_best.pt")

    fix_candidates = build_gui_localization_fix_candidates(project_root=tmp_path)
    assert fix_candidates
    assert "开始导出" in fix_candidates[0].suggested_text
    stored_candidates = list_gui_localization_fix_candidates(project_root=tmp_path)
    assert stored_candidates and stored_candidates[0].applied is False
    applied_candidates = apply_gui_localization_fix_candidates(
        project_root=tmp_path,
        candidate_ids=[stored_candidates[0].candidate_id],
    )
    assert applied_candidates and applied_candidates[0].applied is True
    assert "开始导出" in sample_path.read_text(encoding="utf-8")

    save_camera_inference_policy(
        "cam_a", "A门", source="rtsp://camera-a", confidence=0.25, project_root=tmp_path
    )
    evaluate_camera_health_and_degrade(
        project_root=tmp_path,
        stats_by_camera={
            "cam_a": {"fps": 6.0, "drop_count": 2, "last_seen": time.time()}
        },
        apply_degrade=False,
        persist=True,
    )
    history_preview = build_camera_health_history_preview(project_root=tmp_path)
    daily_report = generate_camera_health_period_report(
        project_root=tmp_path, period="daily"
    )
    assert "摄像头健康历史中心" in history_preview
    assert Path(daily_report.markdown_path).is_file()
    assert list_camera_health_snapshots(project_root=tmp_path)
    assert list_camera_health_period_reports(project_root=tmp_path)

    acceptance = export_field_acceptance_report(project_root=tmp_path)
    assert Path(acceptance.html_path).is_file()
    assert Path(acceptance.pdf_path).is_file()
    reports = list_field_acceptance_reports(project_root=tmp_path)
    assert reports and reports[0].report_id == acceptance.report_id
    updated = update_field_acceptance_report(
        acceptance.report_id,
        project_root=tmp_path,
        signature_status="已签字",
        signed_by="现场负责人",
        note="现场验收通过",
    )
    preview_text = build_field_acceptance_report_preview(updated)
    assert "已签字" in preview_text
    assert "现场负责人" in preview_text
    archived = archive_field_acceptance_report(
        acceptance.report_id, project_root=tmp_path
    )
    assert archived.archived is True
    assert Path(archived.archive_dir).is_dir()

    generate_validation_report_bundle(
        "yolov8/weights/site_best.pt",
        "data/factory.yaml",
        {"mAP50": 0.90, "Precision": 0.88, "Recall": 0.87},
        project_root=tmp_path,
    )
    create_site_backup_package(project_root=tmp_path, note="门禁测试")
    monkeypatch.setattr(
        "yolov8.utils.health_check.collect_project_health",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        "yolov8.utils.health_check.summarize_results",
        lambda results: {"total": 0, "ok": 0, "warn": 0, "fail": 0},
    )
    gate = run_operation_gate_check(
        "model_publish",
        project_root=tmp_path,
        model_path="yolov8/weights/site_best.pt",
        dataset_path="data/factory.yaml",
    )
    assert gate.allowed is True
    assert Path(gate.report_path).is_file()

    blocked = run_operation_gate_check(
        "camera_enable",
        project_root=tmp_path,
        camera_id="cam_b",
        camera_label="B门",
        source="",
        model_path="yolov8/weights/missing.pt",
        enabled=True,
    )
    assert blocked.allowed is False
    assert any("视频源地址" in item for item in blocked.issues)
