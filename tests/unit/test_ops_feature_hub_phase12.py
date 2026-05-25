from pathlib import Path

from yolov8.utils.ops_feature_hub import (
    approve_ops_config_change_approval,
    build_ops_governance_dashboard_snapshot,
    create_alert_ticket,
    create_ops_config_change_approval_from_impact,
    execute_ops_quick_fix_action,
    export_ops_center_search_results,
    get_ops_ledger_auto_sync_state,
    list_ops_config_change_approvals,
    list_ops_quick_fix_actions,
    reject_ops_config_change_approval,
    run_due_ops_ledger_auto_sync,
    run_ops_ledger_incremental_sync,
    save_camera_inference_policy,
    search_ops_center_ledger,
    set_ops_ledger_auto_sync_state,
)


def test_ops_ledger_incremental_sync_filters_and_export(tmp_path):
    create_alert_ticket(
        {
            "id": "alert_phase12_001",
            "rule_name": "安全帽检测",
            "camera_id": "cam_phase12",
            "matched_classes": "安全帽",
            "matched_count": 2,
        },
        project_root=tmp_path,
        note="用于增量同步测试",
    )
    state = get_ops_ledger_auto_sync_state(project_root=tmp_path)
    assert "台账写入" in state.pending_reason

    snapshot = run_ops_ledger_incremental_sync(project_root=tmp_path, reason="单元测试", force=True)
    assert snapshot.record_count >= 1
    assert Path(snapshot.db_path).is_file()

    create_alert_ticket(
        {
            "id": "alert_phase12_002",
            "rule_name": "区域入侵",
            "camera_id": "cam_phase12",
            "matched_classes": "人员",
            "matched_count": 3,
        },
        project_root=tmp_path,
        note="用于高级筛选测试",
    )
    due_state = run_due_ops_ledger_auto_sync(project_root=tmp_path, reason="测试定时任务")
    assert "同步" in due_state.last_status

    results = search_ops_center_ledger(
        "区域入侵",
        project_root=tmp_path,
        modules=["告警工单"],
        status="待处理",
        camera="cam_phase12",
        risk_level="高",
    )
    assert results
    assert results[0].module == "告警工单"

    export = export_ops_center_search_results("区域入侵", project_root=tmp_path, results=results, camera="cam_phase12")
    assert export.result_count == len(results)
    assert Path(export.csv_path).is_file()
    assert Path(export.markdown_path).is_file()


def test_config_change_approval_preview_execute_and_reject(tmp_path):
    save_camera_inference_policy(
        "cam_approval",
        "审批测试摄像头",
        model_path=tmp_path / "missing.pt",
        enabled=True,
        project_root=tmp_path,
    )
    approval = create_ops_config_change_approval_from_impact(
        project_root=tmp_path,
        change_type="camera_policy",
        target="cam_approval",
        note="单元测试审批",
    )
    assert approval.status == "待审批"
    executed = approve_ops_config_change_approval(
        approval.approval_id,
        project_root=tmp_path,
        operator="测试",
        execute=True,
    )
    assert executed.status == "已执行并复盘"
    assert executed.execution_summary

    rejected = create_ops_config_change_approval_from_impact(
        project_root=tmp_path,
        change_type="sync_policy",
        target="全部站点",
    )
    rejected = reject_ops_config_change_approval(rejected.approval_id, project_root=tmp_path, operator="测试", reason="风险过高")
    assert rejected.status == "已驳回"
    assert list_ops_config_change_approvals(project_root=tmp_path)


def test_quick_fix_action_library_and_dashboard(tmp_path):
    set_ops_ledger_auto_sync_state(project_root=tmp_path, enabled=True, interval_minutes=1)
    save_camera_inference_policy(
        "cam_fix",
        "修复测试摄像头",
        model_path=tmp_path / "not_exists.pt",
        enabled=True,
        project_root=tmp_path,
    )
    actions = list_ops_quick_fix_actions(project_root=tmp_path)
    assert any(item.action_key == "create_ticket" for item in actions)

    action = next(item for item in actions if item.action_key == "create_ticket")
    record = execute_ops_quick_fix_action(
        "create_ticket",
        project_root=tmp_path,
        issue_id=action.issue_id,
        note="单元测试创建工单",
    )
    assert record.status == "已执行"
    assert "工单" in record.summary

    backup_action = next((item for item in actions if item.action_key == "create_backup"), None)
    if backup_action is not None:
        backup = execute_ops_quick_fix_action(
            "create_backup",
            project_root=tmp_path,
            issue_id=backup_action.issue_id,
            confirmed=True,
            note="单元测试备份",
        )
        assert backup.status == "已执行"

    dashboard = build_ops_governance_dashboard_snapshot(project_root=tmp_path)
    assert dashboard.pending_issue_count >= 1
    assert dashboard.cards
