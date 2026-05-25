import os
import time
from datetime import datetime, timedelta
from pathlib import Path

from yolov8.utils.ops_feature_hub import (
    analyze_ops_ledger_index_health,
    apply_ops_search_template,
    build_ops_governance_trend_snapshot,
    create_alert_ticket,
    create_ops_config_change_approval_from_impact,
    execute_ops_center_cold_restore,
    generate_ops_config_approval_sla_reminders,
    list_ops_config_approval_sla_reminders,
    list_ops_governance_inspection_runs,
    list_ops_inbox_messages,
    list_ops_ledger_index_health_advices,
    list_ops_search_templates,
    preview_ops_center_cold_restore,
    repair_ops_ledger_index_health,
    run_ops_center_monthly_compression,
    run_ops_governance_inspection_once,
    run_ops_ledger_incremental_sync,
    save_camera_inference_policy,
    save_ops_governance_inspection_schedule,
    save_ops_search_template,
    search_ops_center_ledger,
)


def test_governance_inspection_health_template_sla_and_trend(tmp_path):
    create_alert_ticket(
        {
            "id": "phase14_alert_001",
            "rule_name": "安全帽检测",
            "camera_id": "cam_phase14",
            "matched_classes": "安全帽",
            "matched_count": 2,
        },
        project_root=tmp_path,
        note="治理巡检测试",
    )
    run_ops_ledger_incremental_sync(project_root=tmp_path, reason="phase14 基线", force=True)
    assert search_ops_center_ledger("安全帽", project_root=tmp_path, slow_query_threshold_ms=0)

    template = save_ops_search_template(
        "高风险安全帽工单",
        project_root=tmp_path,
        query="安全帽",
        filters={"modules": ["告警工单"], "risk_level": "高"},
        group_name="高风险工单",
        site_group="华东一区",
        scenario="高风险摘要",
        shared=True,
        tags=["安全帽", "高风险"],
    )
    assert list_ops_search_templates(project_root=tmp_path, group_name="高风险工单", shared_only=True)[0].template_id == template.template_id
    used, results = apply_ops_search_template(template.template_id, project_root=tmp_path)
    assert used.use_count == 1
    assert results

    advice = analyze_ops_ledger_index_health(project_root=tmp_path)
    assert advice.summary
    assert list_ops_ledger_index_health_advices(project_root=tmp_path)
    repair = repair_ops_ledger_index_health(project_root=tmp_path, note="单元测试")
    assert Path(repair.markdown_path).is_file()

    save_camera_inference_policy(
        "cam_phase14",
        "SLA 摄像头",
        model_path=tmp_path / "missing.pt",
        enabled=True,
        project_root=tmp_path,
    )
    approval = create_ops_config_change_approval_from_impact(
        project_root=tmp_path,
        change_type="camera_policy",
        target="cam_phase14",
    )
    reminders = generate_ops_config_approval_sla_reminders(project_root=tmp_path, now=datetime.now() + timedelta(days=3))
    assert reminders and reminders[0].approval_id == approval.approval_id
    assert list_ops_config_approval_sla_reminders(project_root=tmp_path)

    save_ops_governance_inspection_schedule(project_root=tmp_path, enabled=True, interval_hours=24)
    inspection = run_ops_governance_inspection_once(project_root=tmp_path, deliver_to_inbox=True, reason="单元测试巡检")
    assert inspection.report_id
    assert list_ops_governance_inspection_runs(project_root=tmp_path)
    inbox = list_ops_inbox_messages(project_root=tmp_path, source_type="治理巡检", auto_sync=True)
    assert any(item.source_id == inspection.run_id for item in inbox)

    trend = build_ops_governance_trend_snapshot(project_root=tmp_path, days=7)
    assert len(trend.points) == 7
    assert Path(trend.markdown_path).is_file()


def test_cold_data_restore_preview_and_execute(tmp_path):
    old_dir = tmp_path / "runs" / "ops_center" / "history"
    old_dir.mkdir(parents=True, exist_ok=True)
    old_file = old_dir / "phase14_old_event.json"
    old_file.write_text('{"events":[{"title":"冷数据恢复测试","created_at":"2026-01-01 00:00:00"}]}', encoding="utf-8")
    old_ts = time.time() - 86400 * 60
    os.utime(old_file, (old_ts, old_ts))

    compression = run_ops_center_monthly_compression(project_root=tmp_path, retention_days=1)
    assert compression.archived_file_count >= 1

    preview = preview_ops_center_cold_restore(project_root=tmp_path, keyword="phase14_old_event", limit=5)
    assert preview.item_count >= 1
    restored = execute_ops_center_cold_restore(project_root=tmp_path, preview_id=preview.preview_id)
    assert restored.restored_file_count >= 1
    assert Path(restored.restore_dir).is_dir()
