import json
import time
from datetime import datetime
from pathlib import Path

from yolov8.utils.model_artifacts import record_model_validation_result
from yolov8.utils.ops_feature_hub import (
    build_camera_health_history_view,
    build_gui_localization_fix_candidates,
    evaluate_camera_health_and_degrade,
    export_camera_health_history_view,
    export_field_acceptance_report,
    export_field_acceptance_report_bundle,
    generate_validation_report_bundle,
    get_camera_inference_policy,
    list_active_learning_samples,
    list_alert_replay_simulation_reports,
    list_camera_health_camera_options,
    list_new_gui_localization_files,
    push_alert_replay_false_positive_samples,
    query_field_acceptance_reports,
    run_alert_rule_replay_simulation,
    run_gui_localization_audit,
    run_operation_gate_check,
    save_alert_replay_report_ticket,
    save_camera_inference_policy,
    save_camera_inference_policy_batch,
    update_field_acceptance_report,
    create_site_backup_package,
)


def _prepare_model(root: Path, name: str, payload: bytes = b"model") -> Path:
    weights_dir = root / "yolov8" / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    model_path = weights_dir / name
    model_path.write_bytes(payload)
    return model_path


def test_gui_localization_new_files_only_scan_and_candidates(tmp_path):
    gui_dir = tmp_path / "yolov8" / "gui" / "widgets"
    gui_dir.mkdir(parents=True)
    (gui_dir / "existing_page.py").write_text(
        'TITLE = "已有页面"\nBUTTON = "开始导出"\n',
        encoding="utf-8",
    )

    first_report = run_gui_localization_audit(project_root=tmp_path)
    assert first_report.total_files == 1

    (gui_dir / "new_page.py").write_text(
        'TITLE = "Model Export / Deployment"\nBUTTON = "Start Export"\n',
        encoding="utf-8",
    )

    new_files = list_new_gui_localization_files(project_root=tmp_path)
    assert new_files == ["yolov8/gui/widgets/new_page.py"]

    candidates = build_gui_localization_fix_candidates(project_root=tmp_path, new_files_only=True)
    assert candidates
    assert candidates[0].file_path == "yolov8/gui/widgets/new_page.py"
    assert candidates[0].selected is False

    report = run_gui_localization_audit(project_root=tmp_path, file_paths=new_files)
    assert report.total_files == 1
    assert report.issue_count >= 1
    assert {item.file_path for item in report.issues} == {"yolov8/gui/widgets/new_page.py"}


def test_camera_health_history_view_and_export(tmp_path):
    save_camera_inference_policy(
        "cam_a",
        "A门",
        source="rtsp://cam-a",
        model_path="yolov8/weights/site_best.pt",
        confidence=0.35,
        project_root=tmp_path,
    )
    evaluate_camera_health_and_degrade(
        project_root=tmp_path,
        stats_by_camera={"cam_a": {"fps": 12.0, "drop_count": 1, "last_seen": time.time()}},
        persist=True,
    )
    evaluate_camera_health_and_degrade(
        project_root=tmp_path,
        stats_by_camera={"cam_a": {"fps": 9.0, "drop_count": 2, "last_seen": time.time()}},
        persist=True,
    )

    camera_options = list_camera_health_camera_options(project_root=tmp_path)
    assert camera_options == [("cam_a", "A门")]

    view = build_camera_health_history_view(project_root=tmp_path, period="daily", camera_id="cam_a")
    assert view["camera_id"] == "cam_a"
    assert view["bucket_rows"]
    assert view["latest_records"]
    assert "cam_a" in view["summary"]

    exported = export_camera_health_history_view(project_root=tmp_path, period="daily", camera_id="cam_a")
    assert Path(exported["markdown_path"]).is_file()
    assert Path(exported["csv_path"]).is_file()
    assert Path(exported["json_path"]).is_file()
    assert "摄像头健康历史中心导出" in Path(exported["markdown_path"]).read_text(encoding="utf-8")


def test_acceptance_bundle_query_and_replay_followups(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "yolov8.gui.widgets.project_health_page_checks.collect_project_health",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        "yolov8.gui.widgets.project_health_page_helpers.summarize_results",
        lambda results: {"total": 0, "ok": 0, "warn": 0, "fail": 0},
    )

    report_a = export_field_acceptance_report(project_root=tmp_path)
    time.sleep(1)
    report_b = export_field_acceptance_report(project_root=tmp_path)
    updated_b = update_field_acceptance_report(
        report_b.report_id,
        project_root=tmp_path,
        signature_status="已签字",
        signed_by="现场负责人",
        note="现场交付完成",
    )

    queried = query_field_acceptance_reports(
        project_root=tmp_path,
        keyword="现场负责人",
        signature_status="已签字",
        archived=False,
    )
    assert [item.report_id for item in queried] == [updated_b.report_id]

    bundle = export_field_acceptance_report_bundle(
        [report_a.report_id, report_b.report_id],
        project_root=tmp_path,
    )
    assert Path(bundle.bundle_dir).is_dir()
    assert Path(bundle.manifest_path).is_file()
    assert Path(bundle.zip_path).is_file()
    assert bundle.report_count == 2

    image_path = tmp_path / "frames" / "cam_a_0001.jpg"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"fake-image")
    replay = run_alert_rule_replay_simulation(
        project_root=tmp_path,
        camera_id="cam_a",
        frames=[
            {
                "index": 1,
                "camera_id": "cam_a",
                "image_path": str(image_path),
                "detections": [{"cls": "helmet", "conf": 0.82}],
                "hits": ["未佩戴安全帽"],
                "possible_false_positive": True,
                "expected_alert": False,
                "ticket_id": "ticket_1",
            }
        ],
    )
    reports = list_alert_replay_simulation_reports(project_root=tmp_path)
    assert reports and reports[0].report_id == replay.report_id

    ticket = save_alert_replay_report_ticket(
        replay.report_id,
        project_root=tmp_path,
        assignee="安全员",
        note="需要复盘",
    )
    assert Path(ticket.review_report_path) == Path(replay.markdown_path)
    assert ticket.assignee == "安全员"

    replay_payload = json.loads(Path(replay.json_path).read_text(encoding="utf-8"))
    replay_payload["frames"][0]["possible_false_positive"] = True
    replay_payload["frames"][0]["image_path"] = str(image_path)
    Path(replay.json_path).write_text(json.dumps(replay_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    samples = push_alert_replay_false_positive_samples(replay.report_id, project_root=tmp_path)
    assert samples
    stored_samples = list_active_learning_samples(project_root=tmp_path)
    assert stored_samples and stored_samples[0].source.startswith("告警回放:")


def test_phase2_gate_checks_and_batch_camera_policy_updates(monkeypatch, tmp_path):
    model_path = _prepare_model(tmp_path, "site_best.pt")
    save_camera_inference_policy("cam_a", "A门", source="rtsp://cam-a", project_root=tmp_path)
    save_camera_inference_policy("cam_b", "B门", source="rtsp://cam-b", project_root=tmp_path)
    monkeypatch.setattr(
        "yolov8.gui.widgets.project_health_page_checks.collect_project_health",
        lambda project_root=None: [],
    )
    monkeypatch.setattr(
        "yolov8.gui.widgets.project_health_page_helpers.summarize_results",
        lambda results: {"total": 0, "ok": 0, "warn": 0, "fail": 0},
    )

    blocked_switch = run_operation_gate_check(
        "model_default_switch",
        project_root=tmp_path,
        model_path="yolov8/weights/site_best.pt",
        default_scope="推理",
    )
    assert blocked_switch.allowed is False
    assert any("验证报告" in item for item in blocked_switch.issues)

    generate_validation_report_bundle(
        "yolov8/weights/site_best.pt",
        "data/factory.yaml",
        {"mAP50": 0.91, "Precision": 0.89, "Recall": 0.88},
        project_root=tmp_path,
        checked_at=datetime(2026, 4, 21, 12, 0, 0),
    )
    allowed_switch = run_operation_gate_check(
        "model_default_switch",
        project_root=tmp_path,
        model_path="yolov8/weights/site_best.pt",
        default_scope="推理",
    )
    assert allowed_switch.allowed is True

    blocked_delete = run_operation_gate_check(
        "model_delete",
        project_root=tmp_path,
        model_path="yolov8/weights/site_best.pt",
    )
    assert blocked_delete.allowed is False
    assert any("备份" in item for item in blocked_delete.issues)

    create_site_backup_package(project_root=tmp_path, note="phase2 gate")
    allowed_delete = run_operation_gate_check(
        "model_delete",
        project_root=tmp_path,
        model_path="yolov8/weights/site_best.pt",
    )
    assert allowed_delete.allowed is True

    batch_enable = run_operation_gate_check(
        "camera_batch_enable",
        project_root=tmp_path,
        camera_items=[
            {"camera_id": "cam_a", "camera_label": "A门", "source": "rtsp://cam-a", "model_path": "", "alert_rule": ""},
            {"camera_id": "cam_b", "camera_label": "B门", "source": "", "model_path": "", "alert_rule": ""},
        ],
    )
    assert batch_enable.allowed is False
    assert any("视频源地址" in item for item in batch_enable.issues)

    batch_disable = run_operation_gate_check(
        "camera_batch_disable",
        project_root=tmp_path,
        camera_items=[
            {"camera_id": "cam_a", "camera_label": "A门", "source": "rtsp://cam-a"},
            {"camera_id": "cam_b", "camera_label": "B门", "source": "rtsp://cam-b"},
        ],
    )
    assert batch_disable.allowed is True

    updated = save_camera_inference_policy_batch(
        [
            {"camera_id": "cam_a", "camera_label": "A门", "source": "rtsp://cam-a"},
            {"camera_id": "cam_b", "camera_label": "B门", "source": "rtsp://cam-b"},
        ],
        enabled=False,
        project_root=tmp_path,
    )
    assert len(updated) == 2
    assert all(item.enabled is False for item in updated)
    assert get_camera_inference_policy("cam_a", project_root=tmp_path).enabled is False
    assert model_path.is_file()
