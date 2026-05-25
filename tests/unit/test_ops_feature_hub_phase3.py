import json
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import yaml

from yolov8.utils.ops_feature_hub import (
    StabilitySampleRecord,
    assess_model_release_risk,
    build_ops_closed_loop_timeline,
    build_model_data_runtime_correlation_report,
    build_multi_site_ops_overview,
    build_multi_site_sync_previews,
    classify_log_anomalies,
    create_alert_ticket,
    create_encrypted_diagnostic_package,
    create_offline_diagnostic_package,
    create_professional_encrypted_diagnostic_package,
    create_sanitized_diagnostic_package,
    create_tickets_from_remote_advice,
    execute_model_rollback_approval,
    evaluate_model_release_observation_windows,
    export_multi_site_sync_report,
    extract_encrypted_diagnostic_package,
    generate_validation_report_bundle,
    generate_production_duty_daily_report,
    import_remote_assistance_advice,
    link_runtime_guard_alerts,
    list_alert_tickets,
    list_diagnostic_share_audit_records,
    list_field_inspection_tasks,
    list_log_anomaly_reports,
    list_model_rollback_approvals,
    list_model_release_observations,
    list_model_release_records,
    list_model_release_risk_assessments,
    list_multi_site_ops_overview,
    list_multi_site_sync_records,
    list_offline_diagnostic_packages,
    list_ops_correlation_reports,
    list_production_duty_daily_reports,
    list_protected_diagnostic_packages,
    list_remote_assistance_advices,
    list_runtime_guard_alert_events,
    publish_model_gray_release,
    record_dataset_quality_result,
    record_dataset_version_snapshot,
    record_stability_sample,
    enqueue_resource_guard_task,
    register_multi_site_project,
    run_due_model_release_observation_checks,
    run_field_inspection_template,
    run_stability_inspection,
    save_camera_inference_policy_batch,
    sync_multi_site_configuration,
    verify_encrypted_diagnostic_access,
)


class _DummyConfig:
    def __init__(self):
        self.data = {}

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

    def set_model_path(self, value):
        self.set("prediction.model_path", value)

    def save(self):
        return None


def _prepare_model(root: Path, name: str = "site_best.pt") -> Path:
    model_path = root / "yolov8" / "weights" / name
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_bytes(b"fake model")
    return model_path


def _write_site_config(root: Path, infer_model: str, train_model: str) -> None:
    (root / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "prediction": {"model_path": infer_model},
                "train": {"model": train_model},
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def _write_alert_rules(root: Path, rules: list[dict]) -> None:
    rule_path = root / "yolov8" / "config" / "alert_rules.json"
    rule_path.parent.mkdir(parents=True, exist_ok=True)
    rule_path.write_text(json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf-8")


def test_runtime_guard_alert_link_creates_notifications_and_tickets(tmp_path):
    samples = [
        StabilitySampleRecord(
            sampled_at="2026-04-21 10:00:00",
            memory_mb=512.0,
            cpu_percent=20.0,
            fps=12.0,
            thread_count=12,
            error_count=0,
        ),
        StabilitySampleRecord(
            sampled_at="2026-04-21 10:05:00",
            memory_mb=1280.0,
            cpu_percent=35.0,
            fps=3.5,
            thread_count=120,
            error_count=2,
        ),
    ]
    messages = []

    events = link_runtime_guard_alerts(
        project_root=tmp_path,
        samples=samples,
        memory_growth_mb=500,
        max_threads=80,
        min_fps=5,
        notification_sender=messages.append,
    )

    assert {item.category for item in events} == {"内存持续增长", "线程过多", "FPS 过低"}
    assert len(messages) == 3
    assert len(list_alert_tickets(project_root=tmp_path)) == 3
    assert list_runtime_guard_alert_events(project_root=tmp_path)[0].ticket_id
    assert link_runtime_guard_alerts(
        project_root=tmp_path,
        samples=samples,
        memory_growth_mb=500,
        max_threads=80,
        min_fps=5,
        notification_sender=messages.append,
    ) == []


def test_model_data_runtime_correlation_report_can_be_generated(tmp_path):
    _prepare_model(tmp_path)
    img_dir = tmp_path / "dataset" / "images"
    lbl_dir = tmp_path / "dataset" / "labels"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    quality = record_dataset_quality_result(
        img_dir,
        lbl_dir,
        {
            "overall_score": 86,
            "total_images": 100,
            "class_distribution": {"person": 90, "helmet": 10},
            "recommendations": ["继续补齐安全帽长尾样本"],
        },
        project_root=tmp_path,
    )
    record_dataset_version_snapshot(quality, project_root=tmp_path)
    record_stability_sample(
        project_root=tmp_path,
        app_started_at=time.time() - 3600,
        fps=8.0,
        sampled_at=datetime.now() - timedelta(minutes=30),
    )
    release = publish_model_gray_release(
        "yolov8/weights/site_best.pt",
        config=_DummyConfig(),
        dataset_path=str(img_dir),
        approved_by="测试审批",
        project_root=tmp_path,
    )
    record_stability_sample(
        project_root=tmp_path,
        app_started_at=time.time() - 3600,
        fps=16.0,
        sampled_at=datetime.now() + timedelta(minutes=30),
    )

    report = build_model_data_runtime_correlation_report(project_root=tmp_path, release_id=release.release_id)

    assert report.model_path == "yolov8/weights/site_best.pt"
    assert report.after_fps >= report.before_fps
    assert "上线后" in report.verdict
    assert Path(report.markdown_path).is_file()
    assert list_ops_correlation_reports(project_root=tmp_path)[0].report_id == report.report_id


def test_field_template_log_classifier_and_offline_package(tmp_path):
    _prepare_model(tmp_path)
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    (log_dir / "gui.log").write_text(
        "\n".join(
            [
                "ERROR camera rtsp timeout",
                "CUDA out of memory while loading model",
                "Permission denied when writing backup",
                "config yaml path missing",
            ]
        ),
        encoding="utf-8",
    )

    inspection = run_field_inspection_template("delivery", project_root=tmp_path)
    log_report = classify_log_anomalies(project_root=tmp_path)
    package = create_offline_diagnostic_package(project_root=tmp_path, include_logs=True)

    assert Path(inspection.report_path).is_file()
    assert list_field_inspection_tasks(project_root=tmp_path)[0].task_id == inspection.task_id
    assert log_report.categories["摄像头"]["count"] >= 1
    assert log_report.categories["资源"]["count"] >= 1
    assert Path(log_report.markdown_path).is_file()
    assert log_report.report_id in {item.report_id for item in list_log_anomaly_reports(project_root=tmp_path)}
    assert Path(package.zip_path).is_file()
    assert "model_library/model_library_state.json" in package.included_files
    manifest = json.loads(Path(package.manifest_path).read_text(encoding="utf-8"))
    assert manifest["package_errors"] == []
    assert (Path(package.package_dir) / "ops_index" / "log_anomaly_reports.json").is_file()
    assert list_offline_diagnostic_packages(project_root=tmp_path)[0].package_id == package.package_id


def test_sanitized_diagnostic_package_redacts_sensitive_text(tmp_path):
    _prepare_model(tmp_path)
    (tmp_path / "config.yaml").write_text(
        "\n".join(
            [
                "notification:",
                "  wxwork:",
                "    webhook_url: https://hooks.example.com/robot/send?key=secret",
                "  smtp:",
                "    username: operator@example.com",
                "    password: super-secret",
                "local_path: D:/factory/private/config.yaml",
            ]
        ),
        encoding="utf-8",
    )

    package = create_sanitized_diagnostic_package(
        project_root=tmp_path,
        note=f"联系 operator@example.com，现场路径 {tmp_path / 'config.yaml'}",
        share_note="Webhook https://hooks.example.com/robot/send?key=share-secret",
    )
    config_text = (Path(package.package_dir) / "config" / "config.yaml").read_text(encoding="utf-8")
    summary_text = Path(package.summary_path).read_text(encoding="utf-8")
    manifest = json.loads(Path(package.manifest_path).read_text(encoding="utf-8"))
    manifest_text = json.dumps(manifest, ensure_ascii=False)

    assert package.redaction_enabled is True
    assert package.redaction_count > 0
    assert "hooks.example.com" not in config_text
    assert "operator@example.com" not in config_text
    assert "super-secret" not in config_text
    assert "hooks.example.com" not in summary_text
    assert "operator@example.com" not in summary_text
    assert str(tmp_path) not in summary_text
    assert "hooks.example.com" not in manifest_text
    assert "operator@example.com" not in manifest_text
    assert str(tmp_path) not in manifest_text
    assert manifest["project_root"] == "<项目根目录>"


def test_encrypted_diagnostic_package_access_code_roundtrip(tmp_path):
    _prepare_model(tmp_path)

    package = create_encrypted_diagnostic_package(
        project_root=tmp_path,
        access_code="ABCD-2345-EFGH",
        include_logs=False,
    )
    extracted = extract_encrypted_diagnostic_package(
        package.protected_path,
        "ABCD-2345-EFGH",
        output_dir=tmp_path / "decrypted",
    )
    stored = list_protected_diagnostic_packages(project_root=tmp_path)

    assert Path(package.protected_path).is_file()
    assert package.access_code == "ABCD-2345-EFGH"
    assert verify_encrypted_diagnostic_access(package.protected_path, "ABCD-2345-EFGH") is True
    assert verify_encrypted_diagnostic_access(package.protected_path, "WRONG-CODE") is False
    assert zipfile.is_zipfile(extracted["output_path"])
    assert stored[0].package_id == package.package_id
    assert stored[0].access_code == ""


def test_professional_encrypted_diagnostic_package_roundtrip(tmp_path):
    _prepare_model(tmp_path)

    package = create_professional_encrypted_diagnostic_package(
        project_root=tmp_path,
        access_code="ABCD-2345-EFGH",
        include_logs=False,
    )
    extracted = extract_encrypted_diagnostic_package(
        package.protected_path,
        "ABCD-2345-EFGH",
        output_dir=tmp_path / "decrypted_7z",
    )
    stored = list_protected_diagnostic_packages(project_root=tmp_path)
    audits = list_diagnostic_share_audit_records(project_root=tmp_path)

    assert Path(package.protected_path).suffix.lower() == ".7z"
    assert package.packaging_format == "7z AES-256"
    assert package.checksum_sha256
    assert verify_encrypted_diagnostic_access(package.protected_path, "ABCD-2345-EFGH") is True
    assert verify_encrypted_diagnostic_access(package.protected_path, "WRONG-CODE") is False
    assert zipfile.is_zipfile(extracted["output_path"])
    assert stored[0].package_id == package.package_id
    assert stored[0].access_code == ""
    assert audits[0].package_id == package.package_id
    assert audits[0].checksum_sha256 == package.checksum_sha256


def test_multi_site_registry_drives_overview_and_preview_does_not_persist(tmp_path):
    site_a = tmp_path / "site_a"
    site_b = tmp_path / "site_b"
    site_a.mkdir()
    site_b.mkdir()

    register_multi_site_project("一号站点", site_a, project_root=tmp_path)
    register_multi_site_project("二号站点", site_b, project_root=tmp_path)

    preview = build_multi_site_ops_overview(project_root=tmp_path, persist=False)
    assert {item.site_name for item in preview} == {"一号站点", "二号站点"}
    assert list_multi_site_ops_overview(project_root=tmp_path) == []

    persisted = build_multi_site_ops_overview(project_root=tmp_path)
    stored = list_multi_site_ops_overview(project_root=tmp_path)

    assert len(persisted) == 2
    assert len(stored) == 2


def test_multi_site_sync_preview_and_apply(tmp_path):
    source_root = tmp_path / "source_site"
    target_root = tmp_path / "target_site"
    source_root.mkdir()
    target_root.mkdir()

    _prepare_model(source_root, "source_best.pt")
    _prepare_model(target_root, "target_best.pt")
    _write_site_config(source_root, "yolov8/weights/source_best.pt", "yolov8/weights/source_best.pt")
    _write_site_config(target_root, "yolov8/weights/target_best.pt", "yolov8/weights/target_best.pt")
    save_camera_inference_policy_batch(
        [
            {
                "camera_id": "cam_a",
                "camera_label": "A门",
                "source": "rtsp://source",
                "model_path": "yolov8/weights/source_best.pt",
                "confidence": 0.35,
                "alert_rule": "helmet",
            }
        ],
        enabled=True,
        project_root=source_root,
    )
    save_camera_inference_policy_batch(
        [
            {
                "camera_id": "cam_a",
                "camera_label": "A门",
                "source": "rtsp://target",
                "model_path": "yolov8/weights/target_best.pt",
                "confidence": 0.55,
                "alert_rule": "vest",
            }
        ],
        enabled=True,
        project_root=target_root,
    )
    _write_alert_rules(
        source_root,
        [{"id": "helmet", "name": "安全帽联动", "enabled": True}],
    )
    _write_alert_rules(
        target_root,
        [{"id": "vest", "name": "反光衣联动", "enabled": True}],
    )

    register_multi_site_project("目标站点", target_root, project_root=source_root)

    previews = build_multi_site_sync_previews(project_root=source_root)
    records = sync_multi_site_configuration(project_root=source_root, note="单元测试同步")
    stored_records = list_multi_site_sync_records(project_root=source_root)
    target_config = yaml.safe_load((target_root / "config.yaml").read_text(encoding="utf-8"))
    target_rules = json.loads((target_root / "yolov8" / "config" / "alert_rules.json").read_text(encoding="utf-8"))
    target_policies = json.loads(
        (target_root / "runs" / "ops_center" / "camera_inference_policies.json").read_text(encoding="utf-8")
    )

    assert previews and previews[0].site_name == "目标站点"
    assert previews[0].model_diff is True
    assert previews[0].camera_policy_diff_count >= 1
    assert previews[0].alert_rule_diff_count >= 1
    assert records and records[0].target_site_name == "目标站点"
    assert stored_records[0].sync_id == records[0].sync_id
    assert target_config["prediction"]["model_path"] == "yolov8/weights/source_best.pt"
    assert target_rules[0]["id"] == "helmet"
    assert target_policies["policies"][0]["confidence"] == 0.35


def test_multi_site_sync_report_export_supports_health_filter(tmp_path):
    source_root = tmp_path / "source_site"
    healthy_root = tmp_path / "healthy_site"
    risky_root = tmp_path / "risky_site"
    source_root.mkdir()
    healthy_root.mkdir()
    risky_root.mkdir()

    _prepare_model(source_root, "source_best.pt")
    _prepare_model(healthy_root, "healthy_best.pt")
    _write_site_config(source_root, "yolov8/weights/source_best.pt", "yolov8/weights/source_best.pt")
    _write_site_config(healthy_root, "yolov8/weights/healthy_best.pt", "yolov8/weights/healthy_best.pt")

    register_multi_site_project("健康站点", healthy_root, project_root=source_root)
    register_multi_site_project("风险站点", risky_root, project_root=source_root)
    for index in range(4):
        create_alert_ticket(
            {
                "id": f"alert_{index}",
                "rule_name": "高风险告警",
                "matched_classes": "helmet",
                "matched_count": 2,
            },
            project_root=risky_root,
        )
    run_stability_inspection(
        project_root=risky_root,
        app_started_at=time.time() - 3600,
        fps=0.0,
    )
    for index in range(3):
        enqueue_resource_guard_task(
            "validate",
            {"dataset": f"dataset_{index}"},
            project_root=risky_root,
            issue="CUDA 资源紧张",
        )

    high_risk_bundle = export_multi_site_sync_report(
        project_root=source_root,
        health_filter="有风险站点",
    )
    all_bundle = export_multi_site_sync_report(
        project_root=source_root,
        health_filter="全部站点",
    )

    assert Path(high_risk_bundle.markdown_path).is_file()
    assert Path(high_risk_bundle.csv_path).is_file()
    assert Path(high_risk_bundle.json_path).is_file()
    assert high_risk_bundle.target_count == 1
    assert all_bundle.target_count >= 2
    markdown = Path(high_risk_bundle.markdown_path).read_text(encoding="utf-8")
    assert "风险站点" in markdown
    assert "健康站点" not in markdown


def test_release_observation_high_risk_auto_links_ticket_and_notification(tmp_path):
    _prepare_model(tmp_path)
    before = datetime.now() - timedelta(minutes=20)
    config = _DummyConfig()
    config.set_model_path("yolov8/weights/previous.pt")
    release = publish_model_gray_release(
        "yolov8/weights/site_best.pt",
        config=config,
        approved_by="测试审批",
        project_root=tmp_path,
    )
    record_stability_sample(project_root=tmp_path, app_started_at=time.time() - 7200, fps=18.0, sampled_at=before)
    record_stability_sample(
        project_root=tmp_path,
        app_started_at=time.time() - 7200,
        fps=5.0,
        sampled_at=datetime.now() + timedelta(minutes=10),
    )
    messages = []

    observations = evaluate_model_release_observation_windows(
        project_root=tmp_path,
        release_id=release.release_id,
        now=datetime.now() + timedelta(hours=3),
        notification_sender=messages.append,
    )
    stored = list_model_release_observations(project_root=tmp_path, release_id=release.release_id)

    assert observations
    assert any("建议回滚" in item.verdict for item in observations)
    assert any(item.ticket_id for item in observations if "建议回滚" in item.verdict)
    assert any(item.notification_sent for item in observations if "建议回滚" in item.verdict)
    assert messages
    assert list_alert_tickets(project_root=tmp_path)
    assert any(item.ticket_id for item in stored if "建议回滚" in item.verdict)
    approvals = list_model_rollback_approvals(project_root=tmp_path, status="待审批")
    assert approvals
    assert approvals[0].rollback_target_model == "yolov8/weights/previous.pt"


def test_model_rollback_approval_can_execute_and_mark_release(tmp_path):
    _prepare_model(tmp_path)
    _prepare_model(tmp_path, "previous.pt")
    before = datetime.now() - timedelta(minutes=20)
    config = _DummyConfig()
    config.set_model_path("yolov8/weights/previous.pt")
    release = publish_model_gray_release(
        "yolov8/weights/site_best.pt",
        config=config,
        approved_by="测试审批",
        project_root=tmp_path,
    )
    record_stability_sample(project_root=tmp_path, app_started_at=time.time() - 7200, fps=18.0, sampled_at=before)
    record_stability_sample(
        project_root=tmp_path,
        app_started_at=time.time() - 7200,
        fps=4.0,
        sampled_at=datetime.now() + timedelta(minutes=10),
    )

    evaluate_model_release_observation_windows(
        project_root=tmp_path,
        release_id=release.release_id,
        now=datetime.now() + timedelta(hours=3),
    )
    approvals = list_model_rollback_approvals(project_root=tmp_path, status="待审批")
    executed = execute_model_rollback_approval(
        project_root=tmp_path,
        approval_id=approvals[0].approval_id,
        config=config,
        operator="测试审批流",
        note="确认回滚到上一个稳定版本",
    )
    releases = list_model_release_records(project_root=tmp_path)

    assert executed.status == "已执行"
    assert executed.approved_by == "测试审批流"
    assert executed.execution_note == "确认回滚到上一个稳定版本"
    assert config.get("prediction.model_path") == "yolov8/weights/previous.pt"
    assert releases[0].rolled_back is True
    assert releases[0].rollback_operator == "测试审批流"


def test_timeline_observation_remote_advice_and_duty_report(tmp_path):
    _prepare_model(tmp_path)
    before = datetime.now() - timedelta(minutes=40)
    release = publish_model_gray_release(
        "yolov8/weights/site_best.pt",
        config=_DummyConfig(),
        approved_by="测试审批",
        project_root=tmp_path,
    )
    record_stability_sample(project_root=tmp_path, app_started_at=time.time() - 7200, fps=10.0, sampled_at=before)
    record_stability_sample(project_root=tmp_path, app_started_at=time.time() - 7200, fps=18.0, sampled_at=datetime.now() + timedelta(minutes=40))

    observations = evaluate_model_release_observation_windows(
        project_root=tmp_path,
        release_id=release.release_id,
        now=datetime.now() + timedelta(hours=3),
    )
    assert observations
    assert list_model_release_observations(project_root=tmp_path, release_id=release.release_id)
    scheduled = run_due_model_release_observation_checks(
        project_root=tmp_path,
        now=datetime.now() + timedelta(hours=4),
        min_interval_minutes=30,
    )
    skipped = run_due_model_release_observation_checks(
        project_root=tmp_path,
        now=datetime.now() + timedelta(hours=4, minutes=5),
        min_interval_minutes=30,
    )

    advice_zip = tmp_path / "remote_advice.zip"
    with zipfile.ZipFile(advice_zip, "w") as zf:
        zf.writestr(
            "fix_suggestions.json",
            json.dumps({"suggestions": ["建议清理旧日志", "建议回滚到稳定模型"]}, ensure_ascii=False),
        )
    advice = import_remote_assistance_advice(advice_zip, project_root=tmp_path)
    tickets = create_tickets_from_remote_advice(project_root=tmp_path, advice_id=advice.advice_id)
    risk = assess_model_release_risk(project_root=tmp_path, release_id=release.release_id)
    sites = build_multi_site_ops_overview(
        {"一号站点": tmp_path, "不可用站点": tmp_path / "missing_site"},
        project_root=tmp_path,
    )
    duty = generate_production_duty_daily_report(project_root=tmp_path)
    timeline = build_ops_closed_loop_timeline(project_root=tmp_path)

    assert scheduled
    assert skipped == []
    assert advice.suggestion_count == 2
    latest_advice = list_remote_assistance_advices(project_root=tmp_path)[0]
    assert latest_advice.advice_id == advice.advice_id
    assert latest_advice.status == "已转工单"
    assert len(latest_advice.ticket_ids) == 2
    assert len(tickets) == 2
    assert len(list_alert_tickets(project_root=tmp_path)) >= 2
    assert risk.risk_level in {"低", "中", "高"}
    assert Path(risk.report_path).is_file()
    assert list_model_release_risk_assessments(project_root=tmp_path)[0].assessment_id == risk.assessment_id
    assert len(sites) == 2
    assert list_multi_site_ops_overview(project_root=tmp_path)
    assert Path(duty.markdown_path).is_file()
    assert list_production_duty_daily_reports(project_root=tmp_path)[0].report_id == duty.report_id
    assert {"模型发布", "上线观察", "远程协助", "发布风险", "多站点总览", "值班日报"}.issubset({item.event_type for item in timeline})


def test_assess_model_release_risk_uses_task_aware_primary_metric(tmp_path):
    _prepare_model(tmp_path, name="cls_best.pt")
    bundle = generate_validation_report_bundle(
        "yolov8/weights/cls_best.pt",
        "data/classify",
        {
            "task_type": "classify",
            "family": "yolov8",
            "version": "YOLOv8",
            "Top1": 0.91,
            "Top5": 0.98,
            "Accuracy": 0.91,
            "primary_metric_label": "Top1",
            "display_metrics": [("Top1", 0.91), ("Top5", 0.98)],
        },
        project_root=tmp_path,
    )
    release = publish_model_gray_release(
        "yolov8/weights/cls_best.pt",
        config=_DummyConfig(),
        dataset_path="data/classify",
        approved_by="测试审批",
        project_root=tmp_path,
    )

    risk = assess_model_release_risk(project_root=tmp_path, release_id=release.release_id)

    assert Path(bundle.markdown_path).is_file()
    assert risk.validation_primary_metric_label == "Top1"
    assert risk.validation_primary_metric_value == 0.91
    assert risk.task_type == "classify"
    report_text = Path(risk.report_path).read_text(encoding="utf-8")
    assert "Top1" in report_text
    assert "- mAP50：" not in report_text
