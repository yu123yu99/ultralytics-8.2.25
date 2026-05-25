import os
import time
from pathlib import Path

from yolov8.utils.ops_feature_hub import (
    apply_ops_search_template,
    create_alert_ticket,
    create_ops_config_change_approval_from_impact,
    export_ops_config_change_approvals,
    export_ops_governance_report,
    list_ops_ledger_slow_queries,
    list_ops_ledger_sync_metrics,
    preview_ops_quick_fix_action,
    query_ops_center_cold_archive,
    query_ops_config_change_approvals,
    run_ops_center_monthly_compression,
    run_ops_ledger_incremental_sync,
    save_camera_inference_policy,
    save_ops_search_template,
    search_ops_center_ledger,
)


def test_sqlite_observability_slow_query_and_search_templates(tmp_path):
    create_alert_ticket(
        {
            "id": "alert_phase13_001",
            "rule_name": "安全帽检测",
            "camera_id": "cam_template",
            "matched_classes": "安全帽",
            "matched_count": 2,
        },
        project_root=tmp_path,
        note="搜索模板测试",
    )
    snapshot = run_ops_ledger_incremental_sync(project_root=tmp_path, reason="可观测测试", force=True)
    assert snapshot.record_count >= 1
    assert list_ops_ledger_sync_metrics(project_root=tmp_path)

    results = search_ops_center_ledger("安全帽", project_root=tmp_path, slow_query_threshold_ms=0)
    assert results
    assert list_ops_ledger_slow_queries(project_root=tmp_path)

    template = save_ops_search_template(
        "近 7 天高风险工单",
        project_root=tmp_path,
        query="安全帽",
        filters={"modules": ["告警工单"], "status": "待处理", "risk_level": "高"},
    )
    used, templated_results = apply_ops_search_template(template.template_id, project_root=tmp_path)
    assert used.use_count == 1
    assert templated_results


def test_approval_query_export_preview_governance_report_and_compression(tmp_path):
    save_camera_inference_policy(
        "cam_phase13",
        "审批详情摄像头",
        model_path=tmp_path / "missing.pt",
        enabled=True,
        project_root=tmp_path,
    )
    approval = create_ops_config_change_approval_from_impact(
        project_root=tmp_path,
        change_type="camera_policy",
        target="cam_phase13",
    )
    records = query_ops_config_change_approvals(project_root=tmp_path, query="cam_phase13", status="待审批")
    assert records and records[0].approval_id == approval.approval_id

    exported = export_ops_config_change_approvals(project_root=tmp_path, query="cam_phase13")
    assert Path(exported["csv_path"]).is_file()
    assert Path(exported["markdown_path"]).is_file()

    preview = preview_ops_quick_fix_action("create_ticket", project_root=tmp_path)
    assert preview.impacted_items
    assert Path(preview.markdown_path).is_file()

    report = export_ops_governance_report(project_root=tmp_path)
    assert Path(report.markdown_path).is_file()
    assert Path(report.html_path).is_file()
    assert Path(report.pdf_path).is_file()

    old_dir = tmp_path / "runs" / "ops_center" / "history"
    old_dir.mkdir(parents=True, exist_ok=True)
    old_file = old_dir / "old_event.json"
    old_file.write_text('{"events":[{"title":"冷数据事件","created_at":"2026-01-01 00:00:00"}]}', encoding="utf-8")
    old_ts = time.time() - 86400 * 60
    os.utime(old_file, (old_ts, old_ts))

    compression = run_ops_center_monthly_compression(project_root=tmp_path, retention_days=1)
    assert compression.archived_file_count >= 1
    assert Path(compression.cold_query_index_path).is_file()
    cold_rows = query_ops_center_cold_archive(project_root=tmp_path, keyword="old_event")
    assert cold_rows
