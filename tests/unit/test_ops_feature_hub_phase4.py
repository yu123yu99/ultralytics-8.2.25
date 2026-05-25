import json
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import yaml

from yolov8.utils.ops_feature_hub import (
    approve_model_rollback_approval,
    create_alert_ticket,
    create_tickets_from_remote_advice,
    execute_multi_site_batch_task,
    export_model_rollback_audit_report,
    generate_multi_site_health_trend_report,
    import_remote_assistance_advice,
    list_model_release_records,
    list_model_rollback_approvals,
    list_multi_site_batch_tasks,
    list_multi_site_registry_groups,
    record_multi_site_health_snapshot,
    record_stability_sample,
    publish_model_gray_release,
    register_multi_site_project,
    reject_model_rollback_approval,
    evaluate_model_release_observation_windows,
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


def _write_site_config(root: Path, infer_model: str, train_model: str, dataset_path: str = "datasets/mock.yaml") -> None:
    (root / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "prediction": {"model_path": infer_model},
                "training": {"model_path": train_model},
                "data": {"dataset_path": dataset_path},
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def _create_high_risk_release(root: Path):
    _prepare_model(root)
    _prepare_model(root, "previous.pt")
    config = _DummyConfig()
    config.set_model_path("yolov8/weights/previous.pt")
    release = publish_model_gray_release(
        "yolov8/weights/site_best.pt",
        config=config,
        approved_by="测试审批",
        project_root=root,
    )
    before = datetime.now() - timedelta(minutes=20)
    record_stability_sample(project_root=root, app_started_at=time.time() - 7200, fps=18.0, sampled_at=before)
    record_stability_sample(
        project_root=root,
        app_started_at=time.time() - 7200,
        fps=4.0,
        sampled_at=datetime.now() + timedelta(minutes=10),
    )
    evaluate_model_release_observation_windows(
        project_root=root,
        release_id=release.release_id,
        now=datetime.now() + timedelta(hours=3),
    )
    approvals = list_model_rollback_approvals(project_root=root, status="待审批")
    return config, release, approvals[0]


def test_multi_site_batch_task_center_runs_group_validation(tmp_path):
    site_a = tmp_path / "site_a"
    site_b = tmp_path / "site_b"
    site_a.mkdir()
    site_b.mkdir()
    _prepare_model(site_a)
    _prepare_model(site_b)
    _write_site_config(site_a, "yolov8/weights/site_best.pt", "yolov8/weights/site_best.pt")
    _write_site_config(site_b, "yolov8/weights/site_best.pt", "yolov8/weights/site_best.pt")

    register_multi_site_project("一号站点", site_a, project_root=tmp_path, group_name="华东")
    register_multi_site_project("二号站点", site_b, project_root=tmp_path, group_name="华南")

    record = execute_multi_site_batch_task(
        "validate",
        project_root=tmp_path,
        site_group="华东",
        validate_runner=lambda model, dataset, imgsz: {"mAP50": 0.82, "Recall": 0.79, "Precision": 0.88},
    )

    assert record.total_sites == 1
    assert record.success_count == 1
    assert Path(record.report_path).is_file()
    assert record.items[0].site_name == "一号站点"
    assert list_multi_site_registry_groups(project_root=tmp_path) == ["华东", "华南"]
    assert list_multi_site_batch_tasks(project_root=tmp_path)[0].task_id == record.task_id


def test_multi_site_health_trend_report_tracks_snapshot_history(tmp_path):
    site_a = tmp_path / "site_a"
    site_b = tmp_path / "site_b"
    site_a.mkdir()
    site_b.mkdir()
    register_multi_site_project("一号站点", site_a, project_root=tmp_path, group_name="华东")
    register_multi_site_project("二号站点", site_b, project_root=tmp_path, group_name="华南")

    create_alert_ticket({"id": "alert_a", "rule_name": "高风险告警", "matched_classes": "helmet", "matched_count": 2}, project_root=site_a)
    record_multi_site_health_snapshot(project_root=tmp_path, recorded_at=datetime.now() - timedelta(days=1))
    create_alert_ticket({"id": "alert_b", "rule_name": "高风险告警", "matched_classes": "helmet", "matched_count": 2}, project_root=site_a)
    record_multi_site_health_snapshot(project_root=tmp_path, recorded_at=datetime.now())

    bundle = generate_multi_site_health_trend_report(project_root=tmp_path, site_group="华东", period_days=7)

    assert Path(bundle.markdown_path).is_file()
    assert bundle.point_count >= 2
    assert {item.group_name for item in bundle.points} == {"华东"}
    assert all(item.site_name == "一号站点" for item in bundle.points)


def test_dual_rollback_approval_requires_two_confirmations(tmp_path):
    config, release, approval = _create_high_risk_release(tmp_path)

    first = approve_model_rollback_approval(
        project_root=tmp_path,
        approval_id=approval.approval_id,
        config=config,
        operator="审批人甲",
        note="同意进入二审",
    )
    assert first.status == "待二审"
    assert config.get("prediction.model_path") == "yolov8/weights/site_best.pt"

    second = approve_model_rollback_approval(
        project_root=tmp_path,
        approval_id=approval.approval_id,
        config=config,
        operator="审批人乙",
        note="二审通过，执行回滚",
    )
    releases = list_model_release_records(project_root=tmp_path)

    assert second.status == "已执行"
    assert second.current_approvers == ["审批人甲", "审批人乙"]
    assert config.get("prediction.model_path") == "yolov8/weights/previous.pt"
    assert releases[0].release_id == release.release_id
    assert releases[0].rolled_back is True


def test_rollback_approval_can_reject_and_export_audit(tmp_path):
    _config, _release, approval = _create_high_risk_release(tmp_path)

    rejected = reject_model_rollback_approval(
        project_root=tmp_path,
        approval_id=approval.approval_id,
        operator="审批人丙",
        reason="现场恢复正常，暂不回滚",
    )
    audit = export_model_rollback_audit_report(project_root=tmp_path, approval_id=approval.approval_id)
    markdown = Path(audit.markdown_path).read_text(encoding="utf-8")

    assert rejected.status == "已驳回"
    assert rejected.rejection_reason == "现场恢复正常，暂不回滚"
    assert Path(audit.markdown_path).is_file()
    assert approval.approval_id in markdown


def test_remote_advice_mapping_sets_template_assignee_and_sla(tmp_path):
    advice_zip = tmp_path / "remote_advice.zip"
    with zipfile.ZipFile(advice_zip, "w") as zf:
        zf.writestr(
            "fix_suggestions.json",
            json.dumps({"suggestions": ["建议清理异常日志", "建议检查模型回滚条件"]}, ensure_ascii=False),
        )

    record = import_remote_assistance_advice(
        advice_zip,
        project_root=tmp_path,
        assignee="值班长",
        sla_hours=12,
    )
    tickets = create_tickets_from_remote_advice(project_root=tmp_path, advice_id=record.advice_id)

    assert record.ticket_template_name == "远程诊断处置模板"
    assert record.suggested_assignee == "值班长"
    assert record.sla_hours == 12
    assert tickets
    assert tickets[0].assignee == "值班长"
    assert "SLA：12 小时" in tickets[0].note
